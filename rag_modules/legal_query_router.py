#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律查询智能路由器
作者: Anthony
日期: 2025-12-29
功能: 根据查询特点自动选择最适合的检索策略
"""

import json
import logging
import re
from typing import List, Dict, Tuple, Any, Optional
from dataclasses import dataclass
from enum import Enum

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class LegalSearchStrategy(Enum):
    """法律搜索策略枚举"""
    VECTOR_ONLY = "vector_only"              # 纯向量检索
    GRAPH_ONLY = "graph_only"                # 纯图检索
    HYBRID = "hybrid"                        # 混合检索
    PROVISION_FIRST = "provision_first"      # 法条优先
    CASE_FIRST = "case_first"                # 案例优先


class LegalQueryCategory(Enum):
    """法律查询类别"""
    PROVISION_QUERY = "provision_query"      # 法条查询
    CASE_QUERY = "case_query"                # 案例查询
    LEGAL_ADVICE = "legal_advice"            # 法律咨询
    COMPARATIVE = "comparative"              # 比较分析
    REASONING = "reasoning"                  # 法律推理


@dataclass
class LegalQueryAnalysis:
    """法律查询分析结果"""
    query_category: LegalQueryCategory       # 查询类别
    query_complexity: float                  # 查询复杂度 (0-1)
    relationship_intensity: float            # 关系密集度 (0-1)
    reasoning_required: bool                 # 是否需要推理
    entity_count: int                        # 实体数量
    recommended_strategy: LegalSearchStrategy  # 推荐策略
    provision_weight: float                  # 法条权重
    case_weight: float                       # 案例权重
    confidence: float                        # 推荐置信度
    reasoning: str                           # 推荐理由


class LegalQueryRouter:
    """
    法律查询智能路由器

    核心能力：
    1. 法律查询分类：识别法条查询、案例查询、法律咨询等
    2. 复杂度评估：判断是否需要多跳推理
    3. 策略选择：路由到向量检索、图检索或混合检索
    4. 结果融合：智能合并多源检索结果
    """

    def __init__(
        self,
        vector_retrieval: Any,               # 向量检索模块
        graph_retrieval: Any,                # 图检索模块
        llm_client: Any = None,
        llm_model: str = "qwen-plus"
    ) -> None:
        """
        初始化路由器

        Args:
            vector_retrieval: 向量检索模块
            graph_retrieval: 图检索模块
            llm_client: LLM客户端
            llm_model: LLM模型名称
        """
        self.vector_retrieval = vector_retrieval
        self.graph_retrieval = graph_retrieval
        self.llm_client = llm_client
        self.llm_model = llm_model

        # 路由统计
        self.route_stats = {
            "vector_only": 0,
            "graph_only": 0,
            "hybrid": 0,
            "provision_first": 0,
            "case_first": 0,
            "total_queries": 0
        }

        # 法律领域关键词
        self.provision_keywords = [
            "第", "条", "款", "项", "规定", "法条", "法律规定",
            "民法典", "刑法", "合同法", "侵权责任法", "婚姻法"
        ]
        self.case_keywords = [
            "案例", "案件", "判决", "裁定", "纠纷", "诉讼",
            "原告", "被告", "法院", "判决书", "裁判"
        ]
        self.reasoning_keywords = [
            "为什么", "如何", "怎么", "分析", "比较", "区别",
            "联系", "关系", "适用", "认定", "构成要件"
        ]

    def analyze_query(self, query: str) -> LegalQueryAnalysis:
        """
        深度分析法律查询特征

        Args:
            query: 查询文本

        Returns:
            查询分析结果
        """
        logger.info(f"分析法律查询: {query}")

        # 先用规则快速分析
        rule_analysis = self._rule_based_analysis(query)

        # 如果规则分析置信度足够高，直接返回
        if rule_analysis.confidence >= 0.8:
            return rule_analysis

        # 使用LLM进行深度分析
        if self.llm_client:
            try:
                return self._llm_based_analysis(query, rule_analysis)
            except Exception as e:
                logger.error(f"LLM分析失败: {e}")

        return rule_analysis

    def _rule_based_analysis(self, query: str) -> LegalQueryAnalysis:
        """基于规则的快速分析"""
        # 计算各类关键词匹配度
        provision_score = sum(1 for kw in self.provision_keywords if kw in query)
        case_score = sum(1 for kw in self.case_keywords if kw in query)
        reasoning_score = sum(1 for kw in self.reasoning_keywords if kw in query)

        # 法条号模式匹配
        provision_pattern = r'第?\d+条'
        has_provision_ref = bool(re.search(provision_pattern, query))
        if has_provision_ref:
            provision_score += 3

        # 确定查询类别
        if provision_score > case_score and provision_score > reasoning_score:
            category = LegalQueryCategory.PROVISION_QUERY
        elif case_score > provision_score and case_score > reasoning_score:
            category = LegalQueryCategory.CASE_QUERY
        elif reasoning_score > 0:
            category = LegalQueryCategory.REASONING
        else:
            category = LegalQueryCategory.LEGAL_ADVICE

        # 计算复杂度
        query_len = len(query)
        complexity = min(1.0, (query_len / 100) * 0.3 + (reasoning_score / 3) * 0.7)

        # 计算关系密集度
        relation_intensity = min(
            1.0,
            (case_score + reasoning_score) / 5
        )

        # 确定策略
        if has_provision_ref and provision_score > case_score * 2:
            strategy = LegalSearchStrategy.PROVISION_FIRST
            provision_weight = 0.8
            case_weight = 0.2
        elif case_score > provision_score * 2:
            strategy = LegalSearchStrategy.CASE_FIRST
            provision_weight = 0.3
            case_weight = 0.7
        elif reasoning_score > 0 or complexity > 0.5:
            strategy = LegalSearchStrategy.HYBRID
            provision_weight = 0.5
            case_weight = 0.5
        else:
            strategy = LegalSearchStrategy.VECTOR_ONLY
            provision_weight = 0.5
            case_weight = 0.5

        # 计算置信度
        total_score = provision_score + case_score + reasoning_score
        confidence = min(0.9, 0.5 + total_score * 0.1)

        return LegalQueryAnalysis(
            query_category=category,
            query_complexity=complexity,
            relationship_intensity=relation_intensity,
            reasoning_required=reasoning_score > 0 or complexity > 0.5,
            entity_count=len(query.split()),
            recommended_strategy=strategy,
            provision_weight=provision_weight,
            case_weight=case_weight,
            confidence=confidence,
            reasoning=f"规则分析: 法条分{provision_score}, 案例分{case_score}, 推理分{reasoning_score}"
        )

    def _llm_based_analysis(
        self,
        query: str,
        rule_analysis: LegalQueryAnalysis
    ) -> LegalQueryAnalysis:
        """使用LLM进行深度分析"""
        prompt = f"""
        作为法律RAG系统的查询分析专家，请分析以下法律查询：

        查询：{query}

        规则分析结果（仅供参考）：
        - 查询类别: {rule_analysis.query_category.value}
        - 复杂度: {rule_analysis.query_complexity:.2f}
        - 推荐策略: {rule_analysis.recommended_strategy.value}

        请从以下维度深度分析：

        1. 查询类别：
           - provision_query: 查询特定法条内容
           - case_query: 查询案例
           - legal_advice: 法律咨询/问题解答
           - comparative: 比较分析（法条间、案例间）
           - reasoning: 需要法律推理

        2. 查询复杂度 (0-1)：
           - 0.0-0.3: 简单查询（如：民法典第1032条）
           - 0.4-0.7: 中等复杂度（如：监护权纠纷案例）
           - 0.8-1.0: 高复杂度（如：隐私权与个人信息保护的关系）

        3. 检索策略：
           - vector_only: 简单语义匹配
           - graph_only: 需要图结构关系
           - hybrid: 混合检索
           - provision_first: 法条优先（先查法条再查案例）
           - case_first: 案例优先（先查案例再查法条）

        4. 权重分配：
           - provision_weight: 法条在结果中的权重
           - case_weight: 案例在结果中的权重

        返回JSON格式：
        {{
            "query_category": "legal_advice",
            "query_complexity": 0.6,
            "relationship_intensity": 0.7,
            "reasoning_required": true,
            "entity_count": 3,
            "recommended_strategy": "hybrid",
            "provision_weight": 0.4,
            "case_weight": 0.6,
            "confidence": 0.85,
            "reasoning": "该查询涉及法律概念理解和案例参考"
        }}
        """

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
            return rule_analysis

        return LegalQueryAnalysis(
            query_category=LegalQueryCategory(
                result.get("query_category", rule_analysis.query_category.value)
            ),
            query_complexity=result.get("query_complexity", rule_analysis.query_complexity),
            relationship_intensity=result.get(
                "relationship_intensity",
                rule_analysis.relationship_intensity
            ),
            reasoning_required=result.get("reasoning_required", rule_analysis.reasoning_required),
            entity_count=result.get("entity_count", rule_analysis.entity_count),
            recommended_strategy=LegalSearchStrategy(
                result.get("recommended_strategy", rule_analysis.recommended_strategy.value)
            ),
            provision_weight=result.get("provision_weight", rule_analysis.provision_weight),
            case_weight=result.get("case_weight", rule_analysis.case_weight),
            confidence=result.get("confidence", rule_analysis.confidence),
            reasoning=result.get("reasoning", rule_analysis.reasoning)
        )

    def route_query(
        self,
        query: str,
        top_k: int = 10
    ) -> Tuple[List[Document], LegalQueryAnalysis]:
        """
        智能路由查询到最适合的检索引擎

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            (检索结果, 查询分析)
        """
        logger.info(f"开始智能路由: {query}")

        # 1. 分析查询
        analysis = self.analyze_query(query)
        logger.info(
            f"查询分析: {analysis.query_category.value}, "
            f"策略: {analysis.recommended_strategy.value}, "
            f"置信度: {analysis.confidence:.2f}"
        )

        # 2. 更新统计
        self._update_stats(analysis.recommended_strategy)

        # 3. 执行检索
        documents = []

        try:
            if analysis.recommended_strategy == LegalSearchStrategy.VECTOR_ONLY:
                documents = self._vector_search(query, top_k)

            elif analysis.recommended_strategy == LegalSearchStrategy.GRAPH_ONLY:
                documents = self._graph_search(query, top_k)

            elif analysis.recommended_strategy == LegalSearchStrategy.HYBRID:
                documents = self._hybrid_search(query, top_k, analysis)

            elif analysis.recommended_strategy == LegalSearchStrategy.PROVISION_FIRST:
                documents = self._provision_first_search(query, top_k, analysis)

            elif analysis.recommended_strategy == LegalSearchStrategy.CASE_FIRST:
                documents = self._case_first_search(query, top_k, analysis)

            # 4. 结果后处理
            documents = self._post_process(documents, analysis)

            logger.info(f"路由完成，返回 {len(documents)} 个结果")

        except Exception as e:
            logger.error(f"检索失败: {e}")
            # 降级策略
            documents = self._fallback_search(query, top_k)

        return documents, analysis

    def _vector_search(self, query: str, top_k: int) -> List[Document]:
        """纯向量检索"""
        logger.info("执行向量检索")
        results = self.vector_retrieval.search(query, top_k=top_k)
        return self._results_to_documents(results)

    def _graph_search(self, query: str, top_k: int) -> List[Document]:
        """纯图检索"""
        logger.info("执行图检索")
        return self.graph_retrieval.graph_rag_search(query, top_k=top_k)

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
        analysis: LegalQueryAnalysis
    ) -> List[Document]:
        """混合检索"""
        logger.info("执行混合检索")

        # 并行执行向量和图检索
        vector_results = self.vector_retrieval.search(query, top_k=top_k)
        graph_results = self.graph_retrieval.graph_rag_search(query, top_k=top_k)

        # 融合结果
        return self._merge_results(
            self._results_to_documents(vector_results),
            graph_results,
            vector_weight=0.5,
            graph_weight=0.5,
            top_k=top_k
        )

    def _provision_first_search(
        self,
        query: str,
        top_k: int,
        analysis: LegalQueryAnalysis
    ) -> List[Document]:
        """法条优先检索"""
        logger.info("执行法条优先检索")

        # 先检索法条
        provision_k = int(top_k * analysis.provision_weight)
        case_k = top_k - provision_k

        provision_results = self.vector_retrieval.search_provisions(
            query,
            top_k=max(provision_k, 3)
        )
        case_results = self.vector_retrieval.search_cases(
            query,
            top_k=max(case_k, 2)
        )

        documents = self._results_to_documents(provision_results)
        documents.extend(self._results_to_documents(case_results))

        return documents[:top_k]

    def _case_first_search(
        self,
        query: str,
        top_k: int,
        analysis: LegalQueryAnalysis
    ) -> List[Document]:
        """案例优先检索"""
        logger.info("执行案例优先检索")

        # 先检索案例
        case_k = int(top_k * analysis.case_weight)
        provision_k = top_k - case_k

        case_results = self.vector_retrieval.search_cases(
            query,
            top_k=max(case_k, 3)
        )
        provision_results = self.vector_retrieval.search_provisions(
            query,
            top_k=max(provision_k, 2)
        )

        documents = self._results_to_documents(case_results)
        documents.extend(self._results_to_documents(provision_results))

        return documents[:top_k]

    def _fallback_search(self, query: str, top_k: int) -> List[Document]:
        """降级检索"""
        logger.warning("执行降级检索")
        try:
            results = self.vector_retrieval.search(query, top_k=top_k)
            return self._results_to_documents(results)
        except Exception as e:
            logger.error(f"降级检索也失败: {e}")
            return []

    def _results_to_documents(self, results: List[Dict]) -> List[Document]:
        """将检索结果转换为Document对象"""
        documents = []
        for r in results:
            documents.append(Document(
                page_content=r.get("text", ""),
                metadata={
                    "doc_type": r.get("doc_type", ""),
                    "node_id": r.get("node_id", ""),
                    "title": r.get("title", ""),
                    "score": r.get("score", 0.0),
                    "category": r.get("category", ""),
                    "case_cause": r.get("case_cause", ""),
                    "law_name": r.get("law_name", ""),
                    "article_number": r.get("article_number", 0),
                }
            ))
        return documents

    def _merge_results(
        self,
        vector_docs: List[Document],
        graph_docs: List[Document],
        vector_weight: float,
        graph_weight: float,
        top_k: int
    ) -> List[Document]:
        """融合向量和图检索结果"""
        # 使用node_id去重并计算综合分数
        merged = {}

        for i, doc in enumerate(vector_docs):
            key = doc.metadata.get("node_id", f"v_{i}")
            score = (1 - i / len(vector_docs)) * vector_weight
            if key in merged:
                merged[key]["score"] += score
            else:
                merged[key] = {"doc": doc, "score": score}

        for i, doc in enumerate(graph_docs):
            key = doc.metadata.get("node_id", f"g_{i}")
            score = (1 - i / len(graph_docs)) * graph_weight
            if key in merged:
                merged[key]["score"] += score
            else:
                merged[key] = {"doc": doc, "score": score}

        # 按分数排序
        sorted_items = sorted(merged.values(), key=lambda x: x["score"], reverse=True)

        return [item["doc"] for item in sorted_items[:top_k]]

    def _post_process(
        self,
        documents: List[Document],
        analysis: LegalQueryAnalysis
    ) -> List[Document]:
        """结果后处理"""
        # 按文档类型重新排序
        if analysis.query_category == LegalQueryCategory.PROVISION_QUERY:
            # 法条查询：法条排前面
            documents.sort(
                key=lambda d: (
                    0 if d.metadata.get("doc_type") == "provision" else 1,
                    -d.metadata.get("score", 0)
                )
            )
        elif analysis.query_category == LegalQueryCategory.CASE_QUERY:
            # 案例查询：案例排前面
            documents.sort(
                key=lambda d: (
                    0 if d.metadata.get("doc_type") == "case" else 1,
                    -d.metadata.get("score", 0)
                )
            )

        return documents

    def _update_stats(self, strategy: LegalSearchStrategy) -> None:
        """更新路由统计"""
        self.route_stats[strategy.value] = self.route_stats.get(strategy.value, 0) + 1
        self.route_stats["total_queries"] += 1

    def get_stats(self) -> Dict[str, Any]:
        """获取路由统计"""
        total = self.route_stats["total_queries"]
        if total == 0:
            return self.route_stats

        stats = dict(self.route_stats)
        stats["strategy_distribution"] = {
            k: f"{v/total*100:.1f}%"
            for k, v in self.route_stats.items()
            if k != "total_queries" and v > 0
        }
        return stats


def main() -> None:
    """测试入口"""
    # 模拟测试（无实际连接）
    print("法律查询路由器测试")

    # 创建模拟的路由器（不传入实际模块）
    class MockRetrieval:
        """模拟检索模块"""

        def search(self, query: str, top_k: int = 10) -> List[Dict]:
            """模拟检索"""
            return [{"text": f"模拟结果: {query}", "doc_type": "mock", "score": 0.9}]

        def search_provisions(self, query: str, top_k: int = 5) -> List[Dict]:
            """模拟法条检索"""
            return self.search(query, top_k)

        def search_cases(self, query: str, top_k: int = 5) -> List[Dict]:
            """模拟案例检索"""
            return self.search(query, top_k)

        def graph_rag_search(self, query: str, top_k: int = 10) -> List[Document]:
            """模拟图检索"""
            return [Document(page_content=f"图检索结果: {query}", metadata={})]

    mock = MockRetrieval()
    router = LegalQueryRouter(
        vector_retrieval=mock,
        graph_retrieval=mock
    )

    # 测试查询分析
    test_queries = [
        "民法典第1032条的内容是什么？",
        "监护权纠纷的典型案例有哪些？",
        "隐私权和个人信息保护有什么关系？",
        "如何认定合同无效？"
    ]

    for query in test_queries:
        print(f"\n{'='*50}")
        print(f"查询: {query}")
        analysis = router.analyze_query(query)
        print(f"类别: {analysis.query_category.value}")
        print(f"复杂度: {analysis.query_complexity:.2f}")
        print(f"策略: {analysis.recommended_strategy.value}")
        print(f"法条权重: {analysis.provision_weight:.1f}")
        print(f"案例权重: {analysis.case_weight:.1f}")
        print(f"置信度: {analysis.confidence:.2f}")
        print(f"分析: {analysis.reasoning}")


if __name__ == "__main__":
    main()
