#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Neo4j图数据库导入模块
作者: Anthony
日期: 2025-12-29
功能: 将处理后的法律数据导入Neo4j构建知识图谱
"""

import json
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass

from neo4j import GraphDatabase

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Neo4jLegalGraphBuilder:
    """Neo4j法律知识图谱构建器"""
    
    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "legal-rag-2025",
        database: str = "neo4j"
    ) -> None:
        """
        初始化图谱构建器
        
        Args:
            uri: Neo4j连接URI
            user: 用户名
            password: 密码
            database: 数据库名称
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self.driver = None
        
        # 统计信息
        self.stats = {
            "nodes": {},
            "relationships": {}
        }
    
    def connect(self) -> bool:
        """建立Neo4j连接"""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password)
            )
            # 测试连接
            with self.driver.session(database=self.database) as session:
                result = session.run("RETURN 1 as test")
                result.single()
            logger.info(f"已连接到Neo4j: {self.uri}")
            return True
        except Exception as e:
            logger.error(f"连接Neo4j失败: {e}")
            return False
    
    def close(self) -> None:
        """关闭连接"""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j连接已关闭")
    
    def clear_database(self) -> None:
        """清空数据库（谨慎使用）"""
        with self.driver.session(database=self.database) as session:
            session.run("MATCH (n) DETACH DELETE n")
            logger.warning("数据库已清空")
    
    def create_constraints_and_indexes(self) -> None:
        """创建约束和索引"""
        constraints = [
            "CREATE CONSTRAINT case_id IF NOT EXISTS FOR (c:Case) REQUIRE c.node_id IS UNIQUE",
            "CREATE CONSTRAINT provision_id IF NOT EXISTS FOR (p:Provision) REQUIRE p.node_id IS UNIQUE",
            "CREATE CONSTRAINT law_id IF NOT EXISTS FOR (l:Law) REQUIRE l.node_id IS UNIQUE",
            "CREATE CONSTRAINT court_id IF NOT EXISTS FOR (ct:Court) REQUIRE ct.node_id IS UNIQUE",
            "CREATE CONSTRAINT cause_id IF NOT EXISTS FOR (cc:CaseCause) REQUIRE cc.node_id IS UNIQUE",
            "CREATE CONSTRAINT keyword_id IF NOT EXISTS FOR (k:Keyword) REQUIRE k.node_id IS UNIQUE",
            "CREATE CONSTRAINT book_id IF NOT EXISTS FOR (b:Book) REQUIRE b.node_id IS UNIQUE",
            "CREATE CONSTRAINT chapter_id IF NOT EXISTS FOR (ch:Chapter) REQUIRE ch.node_id IS UNIQUE",
        ]
        
        indexes = [
            "CREATE INDEX case_title IF NOT EXISTS FOR (c:Case) ON (c.title)",
            "CREATE INDEX provision_article IF NOT EXISTS FOR (p:Provision) ON (p.article_number)",
            "CREATE INDEX court_name IF NOT EXISTS FOR (ct:Court) ON (ct.name)",
            "CREATE INDEX cause_name IF NOT EXISTS FOR (cc:CaseCause) ON (cc.name)",
            "CREATE INDEX keyword_name IF NOT EXISTS FOR (k:Keyword) ON (k.name)",
        ]
        
        with self.driver.session(database=self.database) as session:
            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    logger.debug(f"约束可能已存在: {e}")
            
            for index in indexes:
                try:
                    session.run(index)
                except Exception as e:
                    logger.debug(f"索引可能已存在: {e}")
        
        logger.info("约束和索引创建完成")
    
    # =========================================================================
    # 导入法律节点
    # =========================================================================
    
    def import_law_node(self) -> None:
        """导入法律文件节点（民法典）"""
        law_data = {
            "node_id": "law_civil_code",
            "name": "民法典",
            "full_name": "中华人民共和国民法典",
            "effective_date": "2021-01-01",
            "total_articles": 1260
        }
        
        with self.driver.session(database=self.database) as session:
            session.run("""
                MERGE (l:Law {node_id: $node_id})
                SET l.name = $name,
                    l.full_name = $full_name,
                    l.effective_date = $effective_date,
                    l.total_articles = $total_articles
            """, **law_data)
        
        self.stats["nodes"]["Law"] = 1
        logger.info("已导入法律节点: 民法典")
    
    # =========================================================================
    # 导入法条节点
    # =========================================================================
    
    def import_provisions(self, provisions_path: str) -> None:
        """
        导入法条节点
        
        Args:
            provisions_path: 法条JSON文件路径
        """
        with open(provisions_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        articles = data.get('articles', [])
        logger.info(f"开始导入 {len(articles)} 条法条...")
        
        # 收集分编和章节信息
        books: Set[str] = set()
        chapters: Set[Tuple[str, str]] = set()  # (book, chapter)
        
        with self.driver.session(database=self.database) as session:
            for article in articles:
                # 构建节点ID
                node_id = f"civil_code_{article['number']}"
                
                # 构建完整引用
                full_citation = f"《中华人民共和国民法典》第{article['number']}条"
                
                # 清理分编和章节名称
                book = article.get('book', '').strip()
                chapter = article.get('chapter', '').strip()
                section = article.get('section', '').strip()
                
                if book:
                    books.add(book)
                if book and chapter:
                    chapters.add((book, chapter))
                
                # 创建法条节点
                session.run("""
                    MERGE (p:Provision {node_id: $node_id})
                    SET p.law_name = '中华人民共和国民法典',
                        p.article_number = $article_number,
                        p.content = $content,
                        p.book = $book,
                        p.chapter = $chapter,
                        p.section = $section,
                        p.full_citation = $full_citation
                """, 
                    node_id=node_id,
                    article_number=article['number'],
                    content=article['content'],
                    book=book,
                    chapter=chapter,
                    section=section,
                    full_citation=full_citation
                )
                
                # 创建法条->法律关系
                session.run("""
                    MATCH (p:Provision {node_id: $prov_id})
                    MATCH (l:Law {node_id: 'law_civil_code'})
                    MERGE (p)-[:BELONGS_TO_LAW]->(l)
                """, prov_id=node_id)
        
        # 创建分编节点
        with self.driver.session(database=self.database) as session:
            for book in books:
                book_id = f"book_{hash(book) % 10000}"
                session.run("""
                    MERGE (b:Book {node_id: $node_id})
                    SET b.name = $name
                """, node_id=book_id, name=book)
                
                # 分编->法律关系
                session.run("""
                    MATCH (b:Book {node_id: $book_id})
                    MATCH (l:Law {node_id: 'law_civil_code'})
                    MERGE (l)-[:CONTAINS]->(b)
                """, book_id=book_id)
        
        # 创建章节节点并关联
        with self.driver.session(database=self.database) as session:
            for book, chapter in chapters:
                chapter_id = f"chapter_{hash(book + chapter) % 100000}"
                book_id = f"book_{hash(book) % 10000}"
                
                session.run("""
                    MERGE (ch:Chapter {node_id: $node_id})
                    SET ch.name = $name,
                        ch.book = $book
                """, node_id=chapter_id, name=chapter, book=book)
                
                # 章节->分编关系
                session.run("""
                    MATCH (ch:Chapter {node_id: $chapter_id})
                    MATCH (b:Book {node_id: $book_id})
                    MERGE (b)-[:CONTAINS]->(ch)
                """, chapter_id=chapter_id, book_id=book_id)
        
        # 法条->分编/章节关系
        with self.driver.session(database=self.database) as session:
            for article in articles:
                node_id = f"civil_code_{article['number']}"
                book = article.get('book', '').strip()
                chapter = article.get('chapter', '').strip()
                
                if book:
                    book_id = f"book_{hash(book) % 10000}"
                    session.run("""
                        MATCH (p:Provision {node_id: $prov_id})
                        MATCH (b:Book {node_id: $book_id})
                        MERGE (p)-[:IN_BOOK]->(b)
                    """, prov_id=node_id, book_id=book_id)
                
                if book and chapter:
                    chapter_id = f"chapter_{hash(book + chapter) % 100000}"
                    session.run("""
                        MATCH (p:Provision {node_id: $prov_id})
                        MATCH (ch:Chapter {node_id: $chapter_id})
                        MERGE (p)-[:IN_CHAPTER]->(ch)
                    """, prov_id=node_id, chapter_id=chapter_id)
        
        self.stats["nodes"]["Provision"] = len(articles)
        self.stats["nodes"]["Book"] = len(books)
        self.stats["nodes"]["Chapter"] = len(chapters)
        logger.info(f"已导入 {len(articles)} 条法条, {len(books)} 个分编, {len(chapters)} 个章节")
    
    # =========================================================================
    # 导入案例节点
    # =========================================================================
    
    def import_cases(self, cases_path: str) -> None:
        """
        导入案例节点
        
        Args:
            cases_path: 案例JSON文件路径
        """
        with open(cases_path, 'r', encoding='utf-8') as f:
            cases = json.load(f)
        
        logger.info(f"开始导入 {len(cases)} 个案例...")
        
        # 收集法院、案由、关键词
        courts: Dict[str, Dict] = {}
        causes: Set[Tuple[str, str]] = set()  # (category, cause)
        keywords: Set[str] = set()
        
        with self.driver.session(database=self.database) as session:
            for case in cases:
                # 使用entry_no作为唯一标识
                node_id = case.get('entry_no', '') or case.get('case_id', '')
                if not node_id:
                    continue
                
                # 清理node_id中的特殊字符
                node_id = re.sub(r'[^a-zA-Z0-9\-_]', '_', node_id)
                
                # 收集法院信息
                court_name = case.get('court_name', '').strip()
                if court_name:
                    courts[court_name] = {
                        'name': court_name,
                        'province': case.get('court_province', ''),
                        'level': case.get('court_level', '')
                    }
                
                # 收集案由信息
                category = case.get('case_category', '').strip()
                cause = case.get('case_cause', '').strip()
                if category and cause:
                    causes.add((category, cause))
                
                # 收集关键词
                for kw in case.get('keywords', []):
                    if kw and len(kw) >= 2:
                        keywords.add(kw)
                
                # 创建案例节点
                session.run("""
                    MERGE (c:Case {node_id: $node_id})
                    SET c.title = $title,
                        c.case_no = $case_no,
                        c.entry_no = $entry_no,
                        c.case_type = $case_type,
                        c.case_category = $case_category,
                        c.case_cause = $case_cause,
                        c.judgment_date = $judgment_date,
                        c.trial_procedure = $trial_procedure,
                        c.summary = $summary,
                        c.facts = $facts,
                        c.reasoning = $reasoning,
                        c.result = $result,
                        c.keywords = $keywords
                """,
                    node_id=node_id,
                    title=case.get('title', ''),
                    case_no=case.get('case_no', ''),
                    entry_no=case.get('entry_no', ''),
                    case_type=case.get('case_type', ''),
                    case_category=category,
                    case_cause=cause,
                    judgment_date=case.get('judgment_date', ''),
                    trial_procedure=case.get('trial_procedure', ''),
                    summary=case.get('judgment_summary', '')[:1000] if case.get('judgment_summary') else '',
                    facts=case.get('case_facts', '')[:2000] if case.get('case_facts') else '',
                    reasoning=case.get('judgment_reasoning', '')[:2000] if case.get('judgment_reasoning') else '',
                    result=case.get('judgment_result', '')[:1000] if case.get('judgment_result') else '',
                    keywords=case.get('keywords', [])
                )
        
        # 创建法院节点
        with self.driver.session(database=self.database) as session:
            for court_name, court_info in courts.items():
                court_id = f"court_{hash(court_name) % 100000}"
                session.run("""
                    MERGE (ct:Court {node_id: $node_id})
                    SET ct.name = $name,
                        ct.province = $province,
                        ct.level = $level
                """,
                    node_id=court_id,
                    name=court_info['name'],
                    province=court_info['province'],
                    level=court_info['level']
                )
        
        # 创建案由节点
        with self.driver.session(database=self.database) as session:
            for category, cause in causes:
                cause_id = f"cause_{hash(category + cause) % 100000}"
                session.run("""
                    MERGE (cc:CaseCause {node_id: $node_id})
                    SET cc.name = $name,
                        cc.category = $category
                """,
                    node_id=cause_id,
                    name=cause,
                    category=category
                )
        
        # 创建关键词节点
        with self.driver.session(database=self.database) as session:
            for kw in keywords:
                kw_id = f"keyword_{hash(kw) % 100000}"
                session.run("""
                    MERGE (k:Keyword {node_id: $node_id})
                    SET k.name = $name
                """,
                    node_id=kw_id,
                    name=kw
                )
        
        self.stats["nodes"]["Case"] = len(cases)
        self.stats["nodes"]["Court"] = len(courts)
        self.stats["nodes"]["CaseCause"] = len(causes)
        self.stats["nodes"]["Keyword"] = len(keywords)
        logger.info(f"已导入 {len(cases)} 个案例, {len(courts)} 个法院, {len(causes)} 个案由, {len(keywords)} 个关键词")
    
    # =========================================================================
    # 创建案例关系
    # =========================================================================
    
    def create_case_relationships(self, cases_path: str) -> None:
        """
        创建案例相关的关系
        
        Args:
            cases_path: 案例JSON文件路径
        """
        with open(cases_path, 'r', encoding='utf-8') as f:
            cases = json.load(f)
        
        logger.info("创建案例关系...")
        
        rel_counts = {
            "CITES_PROVISION": 0,
            "HEARD_BY": 0,
            "BELONGS_TO_CAUSE": 0,
            "HAS_KEYWORD": 0
        }
        
        with self.driver.session(database=self.database) as session:
            for case in cases:
                node_id = case.get('entry_no', '') or case.get('case_id', '')
                if not node_id:
                    continue
                node_id = re.sub(r'[^a-zA-Z0-9\-_]', '_', node_id)
                
                # 案例 -> 法条 关系
                for prov in case.get('legal_provisions', []):
                    law_name = prov.get('law_name', '')
                    article = prov.get('article', '')
                    
                    # 只处理民法典的法条
                    if '民法典' in law_name and article:
                        # 尝试将中文数字转为阿拉伯数字
                        article_num = self._cn_to_arabic(article)
                        if article_num:
                            prov_id = f"civil_code_{article_num}"
                            result = session.run("""
                                MATCH (c:Case {node_id: $case_id})
                                MATCH (p:Provision {node_id: $prov_id})
                                MERGE (c)-[:CITES_PROVISION]->(p)
                                RETURN count(*) as cnt
                            """, case_id=node_id, prov_id=prov_id)
                            if result.single()['cnt'] > 0:
                                rel_counts["CITES_PROVISION"] += 1
                
                # 案例 -> 法院 关系
                court_name = case.get('court_name', '').strip()
                if court_name:
                    court_id = f"court_{hash(court_name) % 100000}"
                    result = session.run("""
                        MATCH (c:Case {node_id: $case_id})
                        MATCH (ct:Court {node_id: $court_id})
                        MERGE (c)-[:HEARD_BY {procedure: $procedure}]->(ct)
                        RETURN count(*) as cnt
                    """, 
                        case_id=node_id, 
                        court_id=court_id,
                        procedure=case.get('trial_procedure', '')
                    )
                    if result.single()['cnt'] > 0:
                        rel_counts["HEARD_BY"] += 1
                
                # 案例 -> 案由 关系
                category = case.get('case_category', '').strip()
                cause = case.get('case_cause', '').strip()
                if category and cause:
                    cause_id = f"cause_{hash(category + cause) % 100000}"
                    result = session.run("""
                        MATCH (c:Case {node_id: $case_id})
                        MATCH (cc:CaseCause {node_id: $cause_id})
                        MERGE (c)-[:BELONGS_TO_CAUSE]->(cc)
                        RETURN count(*) as cnt
                    """, case_id=node_id, cause_id=cause_id)
                    if result.single()['cnt'] > 0:
                        rel_counts["BELONGS_TO_CAUSE"] += 1
                
                # 案例 -> 关键词 关系
                for kw in case.get('keywords', []):
                    if kw and len(kw) >= 2:
                        kw_id = f"keyword_{hash(kw) % 100000}"
                        result = session.run("""
                            MATCH (c:Case {node_id: $case_id})
                            MATCH (k:Keyword {node_id: $kw_id})
                            MERGE (c)-[:HAS_KEYWORD]->(k)
                            RETURN count(*) as cnt
                        """, case_id=node_id, kw_id=kw_id)
                        if result.single()['cnt'] > 0:
                            rel_counts["HAS_KEYWORD"] += 1
        
        self.stats["relationships"] = rel_counts
        logger.info(f"关系创建完成: {rel_counts}")
    
    def _cn_to_arabic(self, cn_num: str) -> Optional[int]:
        """中文数字转阿拉伯数字"""
        # 如果已经是阿拉伯数字
        if cn_num.isdigit():
            return int(cn_num)
        
        cn_map = {
            '零': 0, '一': 1, '二': 2, '三': 3, '四': 4,
            '五': 5, '六': 6, '七': 7, '八': 8, '九': 9,
            '十': 10, '百': 100, '千': 1000
        }
        
        result = 0
        temp = 0
        
        for char in cn_num:
            if char in cn_map:
                num = cn_map[char]
                if num == 10:
                    if temp == 0:
                        temp = 1
                    result += temp * 10
                    temp = 0
                elif num == 100:
                    result += temp * 100
                    temp = 0
                elif num == 1000:
                    result += temp * 1000
                    temp = 0
                else:
                    temp = num
        
        result += temp
        return result if result > 0 else None
    
    # =========================================================================
    # 创建相似案例关系（基于共同法条引用）
    # =========================================================================
    
    def create_similar_case_relationships(self, min_common_provisions: int = 2) -> None:
        """
        创建相似案例关系（基于共同引用的法条）
        
        Args:
            min_common_provisions: 最少共同法条数
        """
        logger.info("创建相似案例关系...")
        
        with self.driver.session(database=self.database) as session:
            # 找到引用相同法条的案例对
            result = session.run("""
                MATCH (c1:Case)-[:CITES_PROVISION]->(p:Provision)<-[:CITES_PROVISION]-(c2:Case)
                WHERE c1.node_id < c2.node_id
                WITH c1, c2, count(p) as common_count, collect(p.article_number) as common_articles
                WHERE common_count >= $min_common
                MERGE (c1)-[r:SIMILAR_TO]->(c2)
                SET r.common_provisions = common_count,
                    r.common_articles = common_articles
                RETURN count(*) as created
            """, min_common=min_common_provisions)
            
            created = result.single()['created']
            logger.info(f"已创建 {created} 个相似案例关系")
            self.stats["relationships"]["SIMILAR_TO"] = created
    
    # =========================================================================
    # 统计和验证
    # =========================================================================
    
    def get_graph_stats(self) -> Dict[str, Any]:
        """获取图谱统计信息"""
        stats = {"nodes": {}, "relationships": {}}
        
        with self.driver.session(database=self.database) as session:
            # 节点统计
            result = session.run("""
                MATCH (n)
                RETURN labels(n)[0] as label, count(n) as count
                ORDER BY count DESC
            """)
            for record in result:
                stats["nodes"][record["label"]] = record["count"]
            
            # 关系统计
            result = session.run("""
                MATCH ()-[r]->()
                RETURN type(r) as type, count(r) as count
                ORDER BY count DESC
            """)
            for record in result:
                stats["relationships"][record["type"]] = record["count"]
        
        return stats
    
    def verify_multi_hop_paths(self) -> None:
        """验证多跳路径是否可用"""
        logger.info("验证多跳推理路径...")
        
        test_queries = {
            "1跳-法条案例": """
                MATCH (p:Provision {article_number: 34})<-[:CITES_PROVISION]-(c:Case)
                RETURN count(c) as count
            """,
            "2跳-相似案例": """
                MATCH (c1:Case)-[:CITES_PROVISION]->(p:Provision)<-[:CITES_PROVISION]-(c2:Case)
                WHERE c1 <> c2
                RETURN count(DISTINCT c2) as count
                LIMIT 1
            """,
            "2跳-法条共现": """
                MATCH (p1:Provision)<-[:CITES_PROVISION]-(c:Case)-[:CITES_PROVISION]->(p2:Provision)
                WHERE p1 <> p2
                RETURN count(*) as count
                LIMIT 1
            """,
            "3跳-关键词推理": """
                MATCH (k:Keyword)<-[:HAS_KEYWORD]-(c:Case)-[:CITES_PROVISION]->(p:Provision)-[:BELONGS_TO_LAW]->(l:Law)
                RETURN count(*) as count
                LIMIT 1
            """
        }
        
        with self.driver.session(database=self.database) as session:
            for name, query in test_queries.items():
                try:
                    result = session.run(query)
                    count = result.single()['count']
                    status = "✅" if count > 0 else "⚠️"
                    logger.info(f"  {status} {name}: {count} 条路径")
                except Exception as e:
                    logger.error(f"  ❌ {name}: {e}")


def main() -> None:
    """主函数"""
    # 配置路径
    base_dir = Path("/Users/anthony/Desktop/my/Cook_RAG/legal-rag-project")
    provisions_path = base_dir / "data/laws/民法典_法条.json"
    cases_path = base_dir / "data/processed/processed_cases.json"
    
    # 创建图谱构建器
    builder = Neo4jLegalGraphBuilder(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="legal-rag-2025"
    )
    
    try:
        # 连接数据库
        if not builder.connect():
            print("无法连接Neo4j，请确保：")
            print("1. Neo4j已启动")
            print("2. 密码正确（默认: legal-rag-2025）")
            return
        
        # 清空数据库（可选）
        print("\n是否清空现有数据？(y/N): ", end="")
        choice = input().strip().lower()
        if choice == 'y':
            builder.clear_database()
        
        # 创建约束和索引
        print("\n[1/6] 创建约束和索引...")
        builder.create_constraints_and_indexes()
        
        # 导入法律节点
        print("[2/6] 导入法律节点...")
        builder.import_law_node()
        
        # 导入法条
        print("[3/6] 导入法条节点...")
        builder.import_provisions(str(provisions_path))
        
        # 导入案例
        print("[4/6] 导入案例节点...")
        builder.import_cases(str(cases_path))
        
        # 创建案例关系
        print("[5/6] 创建案例关系...")
        builder.create_case_relationships(str(cases_path))
        
        # 创建相似案例关系
        print("[6/6] 创建相似案例关系...")
        builder.create_similar_case_relationships(min_common_provisions=1)
        
        # 获取统计信息
        print("\n" + "=" * 60)
        print("图谱构建完成！")
        print("=" * 60)
        
        stats = builder.get_graph_stats()
        print("\n节点统计:")
        for label, count in stats["nodes"].items():
            print(f"  {label}: {count}")
        
        print("\n关系统计:")
        for rel_type, count in stats["relationships"].items():
            print(f"  {rel_type}: {count}")
        
        # 验证多跳路径
        print("\n多跳路径验证:")
        builder.verify_multi_hop_paths()
        
    finally:
        builder.close()


if __name__ == "__main__":
    main()
