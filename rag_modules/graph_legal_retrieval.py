#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律知识图谱RAG检索模块
作者: Anthony
日期: 2025-12-29
功能: 基于图结构的法律知识多跳推理检索
"""

import json
import logging
import re
from collections import defaultdict
from typing import List, Dict, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from langchain_core.documents import Document
from neo4j import GraphDatabase

logger = logging.getLogger(__name__)


class LegalQueryType(Enum):
    """法律查询类型枚举"""
    PROVISION_LOOKUP = "provision_lookup"      # 法条查询：某法某条的内容
    CASE_LOOKUP = "case_lookup"                # 案例查询：某类案例
    PROVISION_TO_CASES = "provision_to_cases"  # 法条到案例：引用某法条的案例
    CASE_TO_PROVISIONS = "case_to_provisions"  # 案例到法条：案例引用的法条
    SIMILAR_CASES = "similar_cases"            # 相似案例：基于案由/关键词
    LEGAL_REASONING = "legal_reasoning"        # 法律推理：多跳关系查询
    SUBGRAPH = "subgraph"                      # 子图查询：完整知识网络


@dataclass
class LegalGraphQuery:
    """法律图查询结构"""
    query_type: LegalQueryType
    source_entities: List[str] = field(default_factory=list)
    target_entities: List[str] = field(default_factory=list)
    law_name: Optional[str] = None
    article_numbers: List[int] = field(default_factory=list)
    case_cause: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    max_depth: int = 2
    max_nodes: int = 50


@dataclass
class LegalGraphPath:
    """法律图路径结构"""
    nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    path_length: int
    relevance_score: float
    reasoning_chain: str


@dataclass
class LegalKnowledgeSubgraph:
    """法律知识子图结构"""
    central_nodes: List[Dict[str, Any]]
    connected_nodes: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]
    provisions: List[Dict[str, Any]]
    cases: List[Dict[str, Any]]
    reasoning_chains: List[str]


class GraphLegalRetrievalModule:
    """
    法律知识图谱RAG检索模块

    核心特点：
    1. 法律查询意图理解：识别法条查询、案例查询、推理查询等
    2. 多跳图遍历：法条→案例→相似案例的深度关系探索
    3. 法律推理链：构建完整的法律推理路径
    4. 权威性评估：基于法律效力层级的结果排序
    """

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "legal-rag-2025",
        llm_client: Any = None,
        llm_model: str = "qwen-plus"
    ) -> None:
        """
        初始化图检索模块

        Args:
            neo4j_uri: Neo4j连接URI
            neo4j_user: Neo4j用户名
            neo4j_password: Neo4j密码
            llm_client: LLM客户端
            llm_model: LLM模型名称
        """
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.llm_client = llm_client
        self.llm_model = llm_model

        self.driver = None

        # 缓存
        self.entity_cache: Dict[str, Dict] = {}
        self.relation_cache: Dict[str, int] = {}

    def initialize(self) -> bool:
        """初始化图RAG检索系统"""
        logger.info("初始化法律图RAG检索系统...")

        try:
            self.driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password)
            )

            # 测试连接
            with self.driver.session() as session:
                session.run("RETURN 1")

            logger.info("Neo4j连接成功")

            # 构建索引
            self._build_graph_index()

            return True

        except Exception as e:
            logger.error(f"Neo4j连接失败: {e}")
            return False

    def close(self) -> None:
        """关闭连接"""
        if self.driver:
            self.driver.close()

    def _build_graph_index(self) -> None:
        """构建图结构索引"""
        logger.info("构建法律图结构索引...")

        try:
            with self.driver.session() as session:
                # 构建法律节点索引
                law_query = """
                MATCH (l:Law)
                RETURN l.law_id as law_id, l.name as name
                """
                result = session.run(law_query)
                for record in result:
                    self.entity_cache[record["law_id"]] = {
                        "type": "Law",
                        "name": record["name"]
                    }

                # 构建关系类型索引
                relation_query = """
                MATCH ()-[r]->()
                RETURN type(r) as rel_type, count(r) as frequency
                ORDER BY frequency DESC
                """
                result = session.run(relation_query)
                for record in result:
                    self.relation_cache[record["rel_type"]] = record["frequency"]

                logger.info(
                    f"索引构建完成: {len(self.entity_cache)}个实体, "
                    f"{len(self.relation_cache)}个关系类型"
                )

        except Exception as e:
            logger.error(f"构建图索引失败: {e}")

    # =========================================================================
    # 查询意图理解
    # =========================================================================

    def understand_legal_query(self, query: str) -> LegalGraphQuery:
        """
        理解法律查询的图结构意图

        Args:
            query: 自然语言查询

        Returns:
            LegalGraphQuery: 结构化的图查询
        """
        # 先用规则快速匹配
        rule_result = self._rule_based_query_parsing(query)
        if rule_result:
            return rule_result

        # 使用LLM理解复杂查询
        if self.llm_client:
            return self._llm_query_parsing(query)

        # 降级为通用查询
        return LegalGraphQuery(
            query_type=LegalQueryType.SUBGRAPH,
            keywords=query.split()[:5],
            max_depth=2
        )

    def _rule_based_query_parsing(self, query: str) -> Optional[LegalGraphQuery]:
        """基于规则的查询解析"""
        # 法条查询模式（优先级最高）
        # 匹配: "民法典第188条"、"第188条"、"188条"、"第188条规定"
        provision_patterns = [
            r'(民法典|刑法|合同法|侵权责任法).*?第(\d+)条',  # 民法典第188条
            r'第(\d+)条',  # 第188条
            r'(\d+)条',    # 188条
        ]

        for pattern in provision_patterns:
            match = re.search(pattern, query)
            if match:
                groups = match.groups()
                # 判断是哪个模式匹配的
                if len(groups) == 2:
                    law_name = groups[0]
                    article_num = int(groups[1])
                else:
                    law_name = "民法典"  # 默认民法典
                    article_num = int(groups[0])

                logger.info(f"法条查询匹配: {law_name}第{article_num}条")
                return LegalGraphQuery(
                    query_type=LegalQueryType.PROVISION_LOOKUP,
                    law_name=f"中华人民共和国{law_name}" if not law_name.startswith("中华人民共和国") else law_name,
                    article_numbers=[article_num]
                )

        # 案由查询模式
        cause_keywords = ["纠纷", "案", "诉讼", "责任"]
        for kw in cause_keywords:
            if kw in query:
                # 提取案由
                cause_pattern = r'(\w{2,10}(?:纠纷|案|责任))'
                cause_match = re.search(cause_pattern, query)
                if cause_match:
                    return LegalGraphQuery(
                        query_type=LegalQueryType.CASE_LOOKUP,
                        case_cause=cause_match.group(1)
                    )

        # 相似案例查询
        if "相似" in query or "类似" in query or "同类" in query:
            return LegalGraphQuery(
                query_type=LegalQueryType.SIMILAR_CASES,
                keywords=query.split()[:5]
            )

        return None

    def _llm_query_parsing(self, query: str) -> LegalGraphQuery:
        """使用LLM解析复杂查询"""
        prompt = f"""
        作为法律知识图谱专家，请分析以下法律查询的意图：

        查询：{query}

        请识别查询类型：
        - provision_lookup: 查询特定法条内容
        - case_lookup: 查询特定类型案例
        - provision_to_cases: 查找引用某法条的案例
        - case_to_provisions: 查找案例引用的法条
        - similar_cases: 查找相似案例
        - legal_reasoning: 需要多跳推理的复杂查询
        - subgraph: 获取完整知识网络

        返回JSON格式：
        {{
            "query_type": "legal_reasoning",
            "law_name": "中华人民共和国民法典",
            "article_numbers": [1032, 1033],
            "case_cause": "隐私权纠纷",
            "keywords": ["隐私权", "个人信息"],
            "max_depth": 2,
            "reasoning": "用户想了解隐私权相关的法条和案例"
        }}
        """

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=800
            )

            content = response.choices[0].message.content.strip()
            # 提取JSON
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                result = json.loads(json_match.group())
            else:
                result = {}

            return LegalGraphQuery(
                query_type=LegalQueryType(result.get("query_type", "subgraph")),
                law_name=result.get("law_name"),
                article_numbers=result.get("article_numbers", []),
                case_cause=result.get("case_cause"),
                keywords=result.get("keywords", []),
                max_depth=result.get("max_depth", 2)
            )

        except Exception as e:
            logger.error(f"LLM查询解析失败: {e}")
            return LegalGraphQuery(
                query_type=LegalQueryType.SUBGRAPH,
                keywords=query.split()[:5]
            )

    # =========================================================================
    # 图检索核心方法
    # =========================================================================

    def graph_rag_search(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Document]:
        """
        图RAG主检索入口

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            检索到的文档列表
        """
        logger.info(f"图RAG检索: {query}")

        # 1. 理解查询意图
        graph_query = self.understand_legal_query(query)
        logger.info(f"查询类型: {graph_query.query_type.value}")

        # 2. 根据查询类型执行检索
        documents = []

        if graph_query.query_type == LegalQueryType.PROVISION_LOOKUP:
            documents = self._search_provisions(graph_query)

        elif graph_query.query_type == LegalQueryType.CASE_LOOKUP:
            documents = self._search_cases_by_cause(graph_query)

        elif graph_query.query_type == LegalQueryType.PROVISION_TO_CASES:
            documents = self._search_cases_by_provision(graph_query)

        elif graph_query.query_type == LegalQueryType.CASE_TO_PROVISIONS:
            documents = self._search_provisions_by_case(graph_query)

        elif graph_query.query_type == LegalQueryType.SIMILAR_CASES:
            documents = self._search_similar_cases(graph_query)

        elif graph_query.query_type == LegalQueryType.LEGAL_REASONING:
            documents = self._legal_reasoning_search(graph_query)

        else:  # SUBGRAPH
            documents = self._subgraph_search(graph_query)

        return documents[:top_k]

    def _search_provisions(self, graph_query: LegalGraphQuery) -> List[Document]:
        """查询法条 - 使用Neo4j精确匹配"""
        documents = []

        with self.driver.session() as session:
            for article_num in graph_query.article_numbers:
                # 修复：使用正确的关系名 IN_CHAPTER 和 IN_BOOK
                cypher = """
                MATCH (p:Provision {article_number: $article_num})
                OPTIONAL MATCH (p)-[:IN_CHAPTER]->(c:Chapter)-[:IN_BOOK]->(b:Book)
                RETURN p.article_number as article_number,
                       p.content as content,
                       p.full_citation as full_citation,
                       b.name as book_name,
                       c.name as chapter_name,
                       p.law_name as law_name
                """

                result = session.run(cypher, article_num=article_num)
                for record in result:
                    content = (
                        f"《民法典》第{record['article_number']}条\n"
                        f"所属: {record['book_name'] or ''} - {record['chapter_name'] or ''}\n\n"
                        f"{record['content']}"
                    )
                    documents.append(Document(
                        page_content=content,
                        metadata={
                            "doc_type": "provision",
                            "article_number": record['article_number'],
                            "book": record['book_name'],
                            "chapter": record['chapter_name'],
                            "law_name": record['law_name'],
                            "full_citation": record['full_citation']
                        }
                    ))

        return documents

    def _search_cases_by_cause(self, graph_query: LegalGraphQuery) -> List[Document]:
        """按案由查询案例"""
        documents = []

        with self.driver.session() as session:
            cypher = """
            MATCH (c:Case)-[:BELONGS_TO_CAUSE]->(cause:CaseCause)
            WHERE cause.name CONTAINS $cause_name OR c.case_cause CONTAINS $cause_name
            OPTIONAL MATCH (c)-[:CITES_PROVISION]->(p:Provision)
            RETURN c.entry_no as entry_no,
                   c.title as title,
                   c.case_cause as case_cause,
                   c.judgment_summary as summary,
                   c.case_facts as facts,
                   collect(DISTINCT p.article_number) as cited_articles
            LIMIT 20
            """

            result = session.run(cypher, cause_name=graph_query.case_cause or "")
            for record in result:
                content = self._format_case_document(record)
                documents.append(Document(
                    page_content=content,
                    metadata={
                        "doc_type": "case",
                        "entry_no": record['entry_no'],
                        "case_cause": record['case_cause'],
                        "cited_articles": record['cited_articles']
                    }
                ))

        return documents

    def _search_cases_by_provision(
        self,
        graph_query: LegalGraphQuery
    ) -> List[Document]:
        """查找引用特定法条的案例（一跳查询）"""
        documents = []

        with self.driver.session() as session:
            for article_num in graph_query.article_numbers:
                cypher = """
                MATCH (c:Case)-[:CITES_PROVISION]->(p:Provision {article_number: $article_num})
                RETURN c.entry_no as entry_no,
                       c.title as title,
                       c.case_cause as case_cause,
                       c.judgment_summary as summary,
                       c.case_facts as facts,
                       p.content as provision_content
                LIMIT 10
                """

                result = session.run(cypher, article_num=article_num)
                for record in result:
                    content = (
                        f"【引用法条】民法典第{article_num}条: {record['provision_content'][:100]}...\n\n"
                        f"{self._format_case_document(record)}"
                    )
                    documents.append(Document(
                        page_content=content,
                        metadata={
                            "doc_type": "case_with_provision",
                            "entry_no": record['entry_no'],
                            "cited_article": article_num
                        }
                    ))

        return documents

    def _search_provisions_by_case(
        self,
        graph_query: LegalGraphQuery
    ) -> List[Document]:
        """查找案例引用的法条"""
        documents = []

        with self.driver.session() as session:
            cypher = """
            MATCH (c:Case)-[:CITES_PROVISION]->(p:Provision)
            WHERE c.title CONTAINS $keyword OR c.entry_no CONTAINS $keyword
            OPTIONAL MATCH (p)-[:BELONGS_TO]->(ch:Chapter)-[:BELONGS_TO]->(b:Book)
            RETURN c.entry_no as case_entry,
                   c.title as case_title,
                   p.article_number as article_number,
                   p.content as content,
                   b.name as book_name
            ORDER BY p.article_number
            """

            keyword = graph_query.keywords[0] if graph_query.keywords else ""
            result = session.run(cypher, keyword=keyword)

            for record in result:
                content = (
                    f"【案例】{record['case_title']}\n"
                    f"【引用法条】民法典第{record['article_number']}条 "
                    f"({record['book_name'] or ''})\n\n"
                    f"{record['content']}"
                )
                documents.append(Document(
                    page_content=content,
                    metadata={
                        "doc_type": "provision_from_case",
                        "case_entry": record['case_entry'],
                        "article_number": record['article_number']
                    }
                ))

        return documents

    def _search_similar_cases(self, graph_query: LegalGraphQuery) -> List[Document]:
        """
        查找相似案例（二跳查询）

        路径：案例 → 共同法条 → 其他引用该法条的案例
        """
        documents = []

        with self.driver.session() as session:
            # 先找到基准案例
            if graph_query.keywords:
                cypher = """
                // 找到包含关键词的案例
                MATCH (c1:Case)
                WHERE c1.title CONTAINS $keyword 
                   OR c1.case_cause CONTAINS $keyword
                   OR c1.judgment_summary CONTAINS $keyword

                // 二跳：通过共同引用的法条找相似案例
                MATCH (c1)-[:CITES_PROVISION]->(p:Provision)<-[:CITES_PROVISION]-(c2:Case)
                WHERE c1 <> c2

                // 计算相似度（共同引用的法条数量）
                WITH c2, collect(DISTINCT p.article_number) as common_provisions,
                     count(DISTINCT p) as similarity_score

                RETURN c2.entry_no as entry_no,
                       c2.title as title,
                       c2.case_cause as case_cause,
                       c2.judgment_summary as summary,
                       c2.case_facts as facts,
                       common_provisions,
                       similarity_score
                ORDER BY similarity_score DESC
                LIMIT 10
                """

                keyword = graph_query.keywords[0]
                result = session.run(cypher, keyword=keyword)

                for record in result:
                    content = (
                        f"【相似案例】相似度: {record['similarity_score']} "
                        f"(共同引用法条: {record['common_provisions']})\n\n"
                        f"{self._format_case_document(record)}"
                    )
                    documents.append(Document(
                        page_content=content,
                        metadata={
                            "doc_type": "similar_case",
                            "entry_no": record['entry_no'],
                            "similarity_score": record['similarity_score'],
                            "common_provisions": record['common_provisions']
                        }
                    ))

        return documents

    def _legal_reasoning_search(
        self,
        graph_query: LegalGraphQuery
    ) -> List[Document]:
        """
        法律推理搜索（多跳查询）

        支持的推理路径：
        1. 法条 → 案例 → 相似案例 (3跳)
        2. 案由 → 案例 → 法条 → 法条解释 (3跳)
        3. 关键词 → 案例 → 法条 → 其他案例 (3跳)
        """
        documents = []

        with self.driver.session() as session:
            # 三跳推理：关键词 → 案例 → 法条 → 相关案例
            if graph_query.keywords:
                cypher = """
                // 第一跳：通过关键词找到案例
                MATCH (c1:Case)-[:HAS_KEYWORD]->(k:Keyword)
                WHERE k.name IN $keywords

                // 第二跳：案例引用的法条
                MATCH (c1)-[:CITES_PROVISION]->(p:Provision)

                // 第三跳：其他引用相同法条的案例
                OPTIONAL MATCH (p)<-[:CITES_PROVISION]-(c2:Case)
                WHERE c1 <> c2

                // 获取法条所属的分编
                OPTIONAL MATCH (p)-[:BELONGS_TO]->(ch:Chapter)-[:BELONGS_TO]->(b:Book)

                WITH c1, p, b, collect(DISTINCT c2.title)[0..3] as related_cases

                RETURN c1.entry_no as entry_no,
                       c1.title as title,
                       c1.case_cause as case_cause,
                       c1.judgment_summary as summary,
                       p.article_number as article_number,
                       p.content as provision_content,
                       b.name as book_name,
                       related_cases
                LIMIT 10
                """

                result = session.run(cypher, keywords=graph_query.keywords)

                for record in result:
                    reasoning_chain = (
                        f"推理链: 关键词 → {record['title'][:20]}... → "
                        f"民法典第{record['article_number']}条 → "
                        f"相关案例({len(record['related_cases'])}个)"
                    )

                    content = (
                        f"【法律推理】\n{reasoning_chain}\n\n"
                        f"【核心法条】民法典第{record['article_number']}条 "
                        f"({record['book_name'] or ''})\n"
                        f"{record['provision_content'][:200]}...\n\n"
                        f"【典型案例】{record['title']}\n"
                        f"案由: {record['case_cause']}\n"
                        f"裁判要旨: {record['summary'] or '无'}\n\n"
                        f"【相关案例】{', '.join(record['related_cases']) if record['related_cases'] else '无'}"
                    )

                    documents.append(Document(
                        page_content=content,
                        metadata={
                            "doc_type": "legal_reasoning",
                            "entry_no": record['entry_no'],
                            "article_number": record['article_number'],
                            "reasoning_chain": reasoning_chain
                        }
                    ))

        return documents

    def _subgraph_search(self, graph_query: LegalGraphQuery) -> List[Document]:
        """子图查询：获取完整知识网络"""
        documents = []

        with self.driver.session() as session:
            # 基于关键词的子图提取
            if graph_query.keywords:
                keyword = graph_query.keywords[0]

                cypher = """
                // 找到相关案例
                MATCH (c:Case)
                WHERE c.title CONTAINS $keyword 
                   OR c.case_cause CONTAINS $keyword
                   OR c.judgment_summary CONTAINS $keyword

                // 获取关联的法条
                OPTIONAL MATCH (c)-[:CITES_PROVISION]->(p:Provision)
                OPTIONAL MATCH (p)-[:BELONGS_TO]->(ch:Chapter)-[:BELONGS_TO]->(b:Book)

                // 获取关联的案由
                OPTIONAL MATCH (c)-[:BELONGS_TO_CAUSE]->(cause:CaseCause)

                RETURN c.entry_no as entry_no,
                       c.title as title,
                       c.case_cause as case_cause,
                       c.judgment_summary as summary,
                       collect(DISTINCT {
                           article: p.article_number, 
                           book: b.name,
                           content: substring(p.content, 0, 100)
                       }) as provisions,
                       cause.name as cause_category
                LIMIT 10
                """

                result = session.run(cypher, keyword=keyword)

                for record in result:
                    provisions_text = "\n".join([
                        f"  - 第{p['article']}条 ({p['book'] or ''}): {p['content']}..."
                        for p in record['provisions'] if p['article']
                    ])

                    content = (
                        f"【知识子图】\n"
                        f"案例: {record['title']}\n"
                        f"案由: {record['case_cause']} ({record['cause_category'] or ''})\n\n"
                        f"裁判要旨: {record['summary'] or '无'}\n\n"
                        f"引用法条:\n{provisions_text or '无'}"
                    )

                    documents.append(Document(
                        page_content=content,
                        metadata={
                            "doc_type": "subgraph",
                            "entry_no": record['entry_no'],
                            "provision_count": len([p for p in record['provisions'] if p['article']])
                        }
                    ))

        return documents

    def _format_case_document(self, record: Dict[str, Any]) -> str:
        """格式化案例文档"""
        sections = []
        sections.append(f"【案例】{record.get('title', '')}")
        sections.append(f"案号: {record.get('entry_no', '')}")
        sections.append(f"案由: {record.get('case_cause', '')}")

        if record.get('summary'):
            sections.append(f"\n裁判要旨:\n{record['summary']}")

        if record.get('facts'):
            facts = record['facts']
            if len(facts) > 500:
                facts = facts[:500] + "..."
            sections.append(f"\n基本案情:\n{facts}")

        return '\n'.join(sections)

    # =========================================================================
    # 多跳推理路径
    # =========================================================================

    def find_reasoning_paths(
        self,
        start_node_id: str,
        end_node_type: str,
        max_depth: int = 3
    ) -> List[LegalGraphPath]:
        """
        查找推理路径

        Args:
            start_node_id: 起始节点ID
            end_node_type: 目标节点类型
            max_depth: 最大深度

        Returns:
            推理路径列表
        """
        paths = []

        with self.driver.session() as session:
            cypher = f"""
            MATCH path = (start)-[*1..{max_depth}]->(end:{end_node_type})
            WHERE start.entry_no = $start_id OR start.article_number = $start_id
            RETURN path, length(path) as path_length
            ORDER BY path_length
            LIMIT 10
            """

            result = session.run(cypher, start_id=start_node_id)

            for record in result:
                path = record["path"]
                nodes = [dict(node) for node in path.nodes]
                relationships = [
                    {"type": rel.type, "properties": dict(rel)}
                    for rel in path.relationships
                ]

                # 构建推理链描述
                chain_parts = []
                for i, node in enumerate(nodes):
                    if "title" in node:
                        chain_parts.append(f"案例:{node['title'][:20]}")
                    elif "article_number" in node:
                        chain_parts.append(f"法条:{node['article_number']}")
                    elif "name" in node:
                        chain_parts.append(node['name'])

                paths.append(LegalGraphPath(
                    nodes=nodes,
                    relationships=relationships,
                    path_length=record["path_length"],
                    relevance_score=1.0 / (1 + record["path_length"]),
                    reasoning_chain=" → ".join(chain_parts)
                ))

        return paths


def main() -> None:
    """测试入口"""
    # 初始化模块
    retrieval = GraphLegalRetrievalModule(
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="legal-rag-2025"
    )

    if not retrieval.initialize():
        print("初始化失败")
        return

    # 测试查询
    test_queries = [
        "民法典第1032条",
        "监护权纠纷案例",
        "隐私权相关的法条和案例"
    ]

    for query in test_queries:
        print(f"\n{'='*60}")
        print(f"查询: {query}")
        print('='*60)

        documents = retrieval.graph_rag_search(query, top_k=3)
        for i, doc in enumerate(documents, 1):
            print(f"\n--- 结果 {i} ---")
            print(doc.page_content[:300])
            print(f"元数据: {doc.metadata}")

    retrieval.close()


if __name__ == "__main__":
    main()
