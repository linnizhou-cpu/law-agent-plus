#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律知识图谱本体设计
作者: Anthony
日期: 2025-12-29
功能: 定义法律RAG系统的知识图谱本体结构
"""

# =============================================================================
# 法律知识图谱本体设计方案
# =============================================================================
#
# 设计目标：
# 1. 支持法条检索和案例推荐
# 2. 支持多跳推理（案例→法条→相似案例）
# 3. 支持复杂关系查询（哪些案例引用了同一法条）
#
# =============================================================================

from enum import Enum
from dataclasses import dataclass
from typing import List, Dict, Any, Optional


# =============================================================================
# 一、节点类型定义 (Node Types)
# =============================================================================

class NodeType(Enum):
    """知识图谱节点类型"""
    
    # 核心节点
    CASE = "Case"                      # 案例（对应Cook中的Recipe）
    PROVISION = "Provision"            # 法条（对应Cook中的Ingredient）
    LAW = "Law"                        # 法律文件（民法典、刑法等）
    
    # 分类节点
    CASE_CAUSE = "CaseCause"           # 案由（对应Cook中的Category）
    CASE_TYPE = "CaseType"             # 案例类型（指导性/参考案例）
    
    # 主体节点
    COURT = "Court"                    # 法院（对应Cook中的Tool）
    PROVINCE = "Province"              # 省份/地区
    
    # 辅助节点
    KEYWORD = "Keyword"                # 关键词（用于主题检索）
    BOOK = "Book"                      # 法律分编（总则/物权/合同等）
    CHAPTER = "Chapter"                # 法律章节


# =============================================================================
# 二、关系类型定义 (Relationship Types)
# =============================================================================

class RelationType(Enum):
    """知识图谱关系类型"""
    
    # -------------------------------------------------------------------------
    # 案例相关关系
    # -------------------------------------------------------------------------
    
    # 案例 -> 法条 (核心关系，支持多跳)
    CITES_PROVISION = "CITES_PROVISION"        # 案例引用法条
    
    # 案例 -> 分类
    BELONGS_TO_CAUSE = "BELONGS_TO_CAUSE"      # 案例属于某案由
    HAS_TYPE = "HAS_TYPE"                      # 案例属于某类型
    
    # 案例 -> 法院
    HEARD_BY = "HEARD_BY"                      # 案例由某法院审理
    
    # 案例 -> 关键词
    HAS_KEYWORD = "HAS_KEYWORD"                # 案例包含关键词
    
    # 案例 -> 案例 (推理生成)
    SIMILAR_TO = "SIMILAR_TO"                  # 相似案例（可通过共同法条推断）
    APPEALS_TO = "APPEALS_TO"                  # 上诉关系
    
    # -------------------------------------------------------------------------
    # 法条相关关系
    # -------------------------------------------------------------------------
    
    # 法条 -> 法律
    BELONGS_TO_LAW = "BELONGS_TO_LAW"          # 法条属于某法律
    
    # 法条 -> 分编/章节
    IN_BOOK = "IN_BOOK"                        # 法条在某分编
    IN_CHAPTER = "IN_CHAPTER"                  # 法条在某章节
    
    # 法条 -> 法条
    RELATED_TO = "RELATED_TO"                  # 相关法条
    SUPERSEDES = "SUPERSEDES"                  # 法条替代（新法废旧法）
    
    # -------------------------------------------------------------------------
    # 层级关系
    # -------------------------------------------------------------------------
    
    # 法院层级
    LOCATED_IN = "LOCATED_IN"                  # 法院位于某省份
    SUPERIOR_TO = "SUPERIOR_TO"                # 上级法院
    
    # 案由层级
    PARENT_CAUSE = "PARENT_CAUSE"              # 上级案由（民事->合同纠纷->租赁合同纠纷）
    
    # 法律结构层级
    CONTAINS = "CONTAINS"                      # 法律包含分编/章节


# =============================================================================
# 三、节点属性定义 (Node Properties)
# =============================================================================

@dataclass
class CaseNode:
    """案例节点属性"""
    node_id: str                    # 唯一标识
    title: str                      # 案例标题
    case_no: str                    # 案号
    entry_no: str                   # 入库编号
    case_type: str                  # 案例类型
    case_category: str              # 案由分类（民事/刑事/行政）
    case_cause: str                 # 具体案由
    judgment_date: str              # 裁判日期
    trial_procedure: str            # 审理程序
    
    # 内容字段（用于向量检索）
    summary: str                    # 裁判要旨
    facts: str                      # 基本案情
    reasoning: str                  # 裁判理由
    result: str                     # 裁判结果
    
    # 元数据
    keywords: List[str]             # 关键词列表
    source_file: str                # 来源文件


@dataclass
class ProvisionNode:
    """法条节点属性"""
    node_id: str                    # 唯一标识 (如: civil_code_34)
    law_name: str                   # 法律名称
    article_number: int             # 条款号
    content: str                    # 条款内容
    book: str                       # 所属分编
    chapter: str                    # 所属章节
    section: str                    # 所属节（可选）
    
    # 便于检索的冗余字段
    full_citation: str              # 完整引用（如"《民法典》第34条"）


@dataclass
class LawNode:
    """法律文件节点属性"""
    node_id: str                    # 唯一标识
    name: str                       # 法律名称
    full_name: str                  # 完整名称
    effective_date: str             # 生效日期
    total_articles: int             # 条款总数


@dataclass
class CourtNode:
    """法院节点属性"""
    node_id: str                    # 唯一标识
    name: str                       # 法院名称
    province: str                   # 所在省份
    level: str                      # 法院级别（基层/中级/高级/最高）


@dataclass
class CaseCauseNode:
    """案由节点属性"""
    node_id: str                    # 唯一标识
    name: str                       # 案由名称
    category: str                   # 所属大类（民事/刑事/行政）
    parent_cause: Optional[str]     # 上级案由


@dataclass
class KeywordNode:
    """关键词节点属性"""
    node_id: str                    # 唯一标识
    name: str                       # 关键词
    frequency: int = 0              # 出现频次


# =============================================================================
# 四、多跳推理路径定义 (Multi-hop Reasoning Paths)
# =============================================================================

REASONING_PATHS = {
    # -------------------------------------------------------------------------
    # 法条相关推理
    # -------------------------------------------------------------------------
    
    "find_cases_by_provision": {
        "description": "查找引用某法条的所有案例",
        "path": "(Provision)<-[:CITES_PROVISION]-(Case)",
        "example": "哪些案例引用了民法典第34条？",
        "hops": 1
    },
    
    "find_related_provisions": {
        "description": "通过案例找相关法条",
        "path": "(Provision)<-[:CITES_PROVISION]-(Case)-[:CITES_PROVISION]->(OtherProvision)",
        "example": "和第34条经常一起引用的法条有哪些？",
        "hops": 2
    },
    
    # -------------------------------------------------------------------------
    # 案例相关推理
    # -------------------------------------------------------------------------
    
    "find_similar_cases": {
        "description": "通过共同引用的法条找相似案例",
        "path": "(Case)-[:CITES_PROVISION]->(Provision)<-[:CITES_PROVISION]-(SimilarCase)",
        "example": "找与本案引用相同法条的类似案例",
        "hops": 2
    },
    
    "find_cases_by_cause": {
        "description": "查找同一案由的案例",
        "path": "(Case)-[:BELONGS_TO_CAUSE]->(CaseCause)<-[:BELONGS_TO_CAUSE]-(SimilarCase)",
        "example": "所有继承纠纷案例",
        "hops": 2
    },
    
    "find_cases_by_court": {
        "description": "查找同一法院审理的案例",
        "path": "(Case)-[:HEARD_BY]->(Court)<-[:HEARD_BY]-(OtherCase)",
        "example": "北京高院审理的所有案例",
        "hops": 2
    },
    
    # -------------------------------------------------------------------------
    # 复杂推理
    # -------------------------------------------------------------------------
    
    "legal_reasoning_chain": {
        "description": "法律推理链：问题→法条→案例→判决",
        "path": "(Keyword)<-[:HAS_KEYWORD]-(Case)-[:CITES_PROVISION]->(Provision)-[:BELONGS_TO_LAW]->(Law)",
        "example": "遗嘱效力问题的法律依据和判例",
        "hops": 3
    },
    
    "cross_province_comparison": {
        "description": "跨地区判例比较",
        "path": "(Case)-[:HEARD_BY]->(Court)-[:LOCATED_IN]->(Province)",
        "example": "不同省份对同一问题的判决倾向",
        "hops": 2
    },
    
    "provision_evolution": {
        "description": "法条演变追踪",
        "path": "(Provision)-[:SUPERSEDES]->(OldProvision)",
        "example": "追踪某条款的历史沿革",
        "hops": 1
    }
}


# =============================================================================
# 五、查询类型定义 (Query Types for Router)
# =============================================================================

class QueryType(Enum):
    """查询类型（用于智能路由）"""
    
    # 直接查询
    PROVISION_LOOKUP = "provision_lookup"       # 法条查询："民法典第34条说什么"
    CASE_LOOKUP = "case_lookup"                 # 案例查询："张某诉李某案"
    
    # 关系查询
    PROVISION_CASES = "provision_cases"         # 法条→案例："哪些案例引用了..."
    CASE_PROVISIONS = "case_provisions"         # 案例→法条："这个案例依据哪些法条"
    
    # 推理查询（需要多跳）
    SIMILAR_CASES = "similar_cases"             # 类案推荐
    LEGAL_ADVICE = "legal_advice"               # 法律建议（综合推理）
    CAUSE_ANALYSIS = "cause_analysis"           # 案由分析
    
    # 统计查询
    COURT_STATS = "court_stats"                 # 法院统计
    PROVISION_STATS = "provision_stats"         # 法条引用统计


# =============================================================================
# 六、图谱统计信息（预期）
# =============================================================================

EXPECTED_GRAPH_STATS = {
    "nodes": {
        "Case": 51,                 # 来自processed_cases.json
        "Provision": 1260,          # 来自民法典_法条.json
        "Law": 1,                   # 目前只有民法典
        "Court": 45,                # 来自graph_data.json
        "CaseCause": 36,            # 来自graph_data.json
        "Keyword": 200,             # 预估，从案例关键词提取
        "Book": 8,                  # 民法典7编+附则
        "Chapter": 50,              # 预估
    },
    "relationships": {
        "CITES_PROVISION": 176,     # 案例引用法条
        "BELONGS_TO_CAUSE": 51,     # 案例→案由
        "HEARD_BY": 51,             # 案例→法院
        "BELONGS_TO_LAW": 1260,     # 法条→法律
        "IN_BOOK": 1260,            # 法条→分编
        "HAS_KEYWORD": 300,         # 预估
    }
}


# =============================================================================
# 七、Neo4j Cypher 约束和索引
# =============================================================================

NEO4J_CONSTRAINTS = """
// 创建唯一性约束
CREATE CONSTRAINT case_id IF NOT EXISTS FOR (c:Case) REQUIRE c.node_id IS UNIQUE;
CREATE CONSTRAINT provision_id IF NOT EXISTS FOR (p:Provision) REQUIRE p.node_id IS UNIQUE;
CREATE CONSTRAINT law_id IF NOT EXISTS FOR (l:Law) REQUIRE l.node_id IS UNIQUE;
CREATE CONSTRAINT court_id IF NOT EXISTS FOR (ct:Court) REQUIRE ct.node_id IS UNIQUE;
CREATE CONSTRAINT cause_id IF NOT EXISTS FOR (cc:CaseCause) REQUIRE cc.node_id IS UNIQUE;
CREATE CONSTRAINT keyword_id IF NOT EXISTS FOR (k:Keyword) REQUIRE k.node_id IS UNIQUE;

// 创建索引加速查询
CREATE INDEX case_title IF NOT EXISTS FOR (c:Case) ON (c.title);
CREATE INDEX case_no IF NOT EXISTS FOR (c:Case) ON (c.case_no);
CREATE INDEX provision_article IF NOT EXISTS FOR (p:Provision) ON (p.article_number);
CREATE INDEX provision_law IF NOT EXISTS FOR (p:Provision) ON (p.law_name);
CREATE INDEX court_name IF NOT EXISTS FOR (ct:Court) ON (ct.name);
CREATE INDEX cause_name IF NOT EXISTS FOR (cc:CaseCause) ON (cc.name);
CREATE INDEX keyword_name IF NOT EXISTS FOR (k:Keyword) ON (k.name);

// 全文索引（用于文本搜索）
CREATE FULLTEXT INDEX case_content IF NOT EXISTS FOR (c:Case) ON EACH [c.summary, c.facts, c.reasoning];
CREATE FULLTEXT INDEX provision_content IF NOT EXISTS FOR (p:Provision) ON EACH [p.content];
"""


# =============================================================================
# 八、示例Cypher查询（多跳推理）
# =============================================================================

EXAMPLE_CYPHER_QUERIES = {
    # 1跳：法条 -> 案例
    "cases_citing_provision": """
        MATCH (p:Provision {article_number: 34})<-[:CITES_PROVISION]-(c:Case)
        WHERE p.law_name = '中华人民共和国民法典'
        RETURN c.title, c.summary
        LIMIT 10
    """,
    
    # 2跳：案例 -> 法条 -> 相似案例
    "similar_cases_by_provisions": """
        MATCH (c1:Case {node_id: $case_id})-[:CITES_PROVISION]->(p:Provision)<-[:CITES_PROVISION]-(c2:Case)
        WHERE c1 <> c2
        WITH c2, count(p) as common_provisions
        ORDER BY common_provisions DESC
        RETURN c2.title, c2.summary, common_provisions
        LIMIT 5
    """,
    
    # 2跳：关键词 -> 案例 -> 法条
    "provisions_by_keyword": """
        MATCH (k:Keyword {name: '监护权'})<-[:HAS_KEYWORD]-(c:Case)-[:CITES_PROVISION]->(p:Provision)
        RETURN p.law_name, p.article_number, p.content, count(c) as cite_count
        ORDER BY cite_count DESC
    """,
    
    # 3跳：法条关联分析
    "provision_co_occurrence": """
        MATCH (p1:Provision {article_number: 34})<-[:CITES_PROVISION]-(c:Case)-[:CITES_PROVISION]->(p2:Provision)
        WHERE p1 <> p2 AND p1.law_name = p2.law_name
        RETURN p2.article_number, p2.content, count(c) as co_occurrence
        ORDER BY co_occurrence DESC
        LIMIT 10
    """,
    
    # 复杂推理：案由+法条+法院
    "comprehensive_analysis": """
        MATCH (c:Case)-[:BELONGS_TO_CAUSE]->(cause:CaseCause {name: '继承纠纷'})
        MATCH (c)-[:CITES_PROVISION]->(p:Provision)
        MATCH (c)-[:HEARD_BY]->(court:Court)
        RETURN cause.name, p.article_number, court.name, count(c) as case_count
        ORDER BY case_count DESC
    """
}


if __name__ == "__main__":
    print("=" * 60)
    print("法律知识图谱本体设计")
    print("=" * 60)
    
    print("\n节点类型:")
    for node_type in NodeType:
        print(f"  - {node_type.value}")
    
    print("\n关系类型:")
    for rel_type in RelationType:
        print(f"  - {rel_type.value}")
    
    print("\n多跳推理路径:")
    for path_name, path_info in REASONING_PATHS.items():
        print(f"  - {path_name}: {path_info['description']} ({path_info['hops']}跳)")
    
    print("\n预期图谱规模:")
    total_nodes = sum(EXPECTED_GRAPH_STATS["nodes"].values())
    total_rels = sum(EXPECTED_GRAPH_STATS["relationships"].values())
    print(f"  节点总数: {total_nodes}")
    print(f"  关系总数: {total_rels}")
