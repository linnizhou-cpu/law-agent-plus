#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG系统配置文件
作者: Anthony
日期: 2025-12-29
功能: 定义法律RAG系统的全局配置
"""

from dataclasses import dataclass
from typing import Dict, Any


@dataclass
class LegalRAGConfig:
    """法律RAG系统配置类"""

    # =========================================================================
    # Neo4j数据库配置（独立实例，与Cook RAG隔离）
    # =========================================================================
    neo4j_uri: str = "bolt://localhost:7688"  # 使用独立端口
    neo4j_user: str = "neo4j"
    neo4j_password: str = "legal-rag-2025"
    neo4j_database: str = "neo4j"

    # =========================================================================
    # Milvus向量数据库配置
    # =========================================================================
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_collection_name: str = "legal_knowledge"
    milvus_dimension: int = 512  # BGE-small-zh-v1.5的向量维度

    # =========================================================================
    # 模型配置
    # =========================================================================
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    llm_model: str = "qwen-plus"
    llm_base_url: str = ""  # 留空使用默认

    # =========================================================================
    # 检索配置
    # =========================================================================
    # 向量检索
    vector_top_k: int = 10
    
    # 图检索
    graph_max_depth: int = 3  # 最大多跳深度
    graph_max_nodes: int = 50  # 单次查询最大返回节点数
    
    # 混合检索权重
    vector_weight: float = 0.5
    graph_weight: float = 0.5

    # =========================================================================
    # 生成配置
    # =========================================================================
    temperature: float = 0.1
    max_tokens: int = 2048

    # =========================================================================
    # 文档处理配置
    # =========================================================================
    chunk_size: int = 500
    chunk_overlap: int = 50

    # =========================================================================
    # 数据路径配置
    # =========================================================================
    data_dir: str = "data"
    processed_cases_path: str = "data/processed/processed_cases.json"
    graph_data_path: str = "data/processed/graph_data.json"
    provisions_path: str = "data/laws/民法典_法条.json"
    case_docs_dir: str = "data/processed/markdown_docs"
    law_docs_dir: str = "data/laws/民法典_分编"

    def __post_init__(self) -> None:
        """初始化后处理"""
        # 验证权重
        if not (0 <= self.vector_weight <= 1):
            raise ValueError("vector_weight 必须在 0-1 之间")
        if not (0 <= self.graph_weight <= 1):
            raise ValueError("graph_weight 必须在 0-1 之间")

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'LegalRAGConfig':
        """从字典创建配置对象"""
        return cls(**{k: v for k, v in config_dict.items() if hasattr(cls, k)})

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            # Neo4j
            'neo4j_uri': self.neo4j_uri,
            'neo4j_user': self.neo4j_user,
            'neo4j_password': self.neo4j_password,
            'neo4j_database': self.neo4j_database,
            # Milvus
            'milvus_host': self.milvus_host,
            'milvus_port': self.milvus_port,
            'milvus_collection_name': self.milvus_collection_name,
            'milvus_dimension': self.milvus_dimension,
            # 模型
            'embedding_model': self.embedding_model,
            'llm_model': self.llm_model,
            # 检索
            'vector_top_k': self.vector_top_k,
            'graph_max_depth': self.graph_max_depth,
            'graph_max_nodes': self.graph_max_nodes,
            'vector_weight': self.vector_weight,
            'graph_weight': self.graph_weight,
            # 生成
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            # 文档处理
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
        }


# 默认配置实例
DEFAULT_CONFIG = LegalRAGConfig()


# =========================================================================
# 查询路由配置
# =========================================================================

QUERY_ROUTING_CONFIG = {
    # 查询类型关键词映射
    "type_keywords": {
        "provision_lookup": ["法条", "条款", "规定", "第几条", "民法典"],
        "case_lookup": ["案例", "案件", "判决", "裁定"],
        "provision_cases": ["引用", "适用", "依据"],
        "similar_cases": ["类似", "相似", "同类", "参考"],
        "legal_advice": ["怎么办", "如何", "能不能", "是否"],
    },
    
    # 各查询类型的检索策略
    "retrieval_strategy": {
        "provision_lookup": {"use_vector": True, "use_graph": False, "hops": 0},
        "case_lookup": {"use_vector": True, "use_graph": False, "hops": 0},
        "provision_cases": {"use_vector": False, "use_graph": True, "hops": 1},
        "similar_cases": {"use_vector": True, "use_graph": True, "hops": 2},
        "legal_advice": {"use_vector": True, "use_graph": True, "hops": 3},
    }
}


# =========================================================================
# 提示词模板配置
# =========================================================================

PROMPT_TEMPLATES = {
    "query_router": """
作为法律AI助手，分析用户查询的意图：

查询：{query}

请判断查询类型：
1. provision_lookup - 查询具体法条内容
2. case_lookup - 查询具体案例
3. provision_cases - 查询引用某法条的案例
4. similar_cases - 查找类似案例
5. legal_advice - 寻求法律建议

同时提取：
- 涉及的法条（如有）
- 涉及的案由/关键词
- 需要的推理深度

返回JSON格式：
{{
    "query_type": "类型",
    "provisions": ["法条列表"],
    "keywords": ["关键词列表"],
    "reasoning_depth": 1-3
}}
""",

    "graph_query_planner": """
作为图数据库专家，为以下查询规划图遍历策略：

用户问题：{query}
已识别实体：{entities}
可用关系类型：CITES_PROVISION, BELONGS_TO_CAUSE, HEARD_BY, HAS_KEYWORD, SIMILAR_TO

请规划：
1. 起始节点类型和查询条件
2. 遍历路径（关系类型序列）
3. 终止条件
4. 结果过滤和排序

返回JSON格式：
{{
    "start_node": {{"type": "Case/Provision", "conditions": {{}}}},
    "traversal_path": ["关系1", "关系2"],
    "max_depth": 2,
    "filters": {{}},
    "order_by": "relevance"
}}
""",

    "legal_response": """
你是专业的法律AI助手。基于以下检索到的信息回答用户问题。

用户问题：{query}

相关法条：
{provisions}

相关案例：
{cases}

请提供：
1. 直接回答用户问题
2. 引用相关法条（标明条款号）
3. 参考相关判例（标明案例名称）
4. 给出法律建议（如适用）

注意：回答需严谨、专业，明确区分法律规定和个人建议。
"""
}


if __name__ == "__main__":
    config = DEFAULT_CONFIG
    print("法律RAG系统配置")
    print("=" * 50)
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
