#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG模块包
作者: Anthony
日期: 2025-12-29
功能: 提供法律知识检索和问答生成的核心模块
"""

from .milvus_legal_index import MilvusLegalIndexModule
from .graph_legal_retrieval import (
    GraphLegalRetrievalModule,
    LegalQueryType,
    LegalGraphQuery,
    LegalGraphPath,
    LegalKnowledgeSubgraph
)
from .legal_query_router import (
    LegalQueryRouter,
    LegalSearchStrategy,
    LegalQueryCategory,
    LegalQueryAnalysis
)
from .legal_generation import LegalGenerationModule

__all__ = [
    # 向量索引
    "MilvusLegalIndexModule",
    # 图检索
    "GraphLegalRetrievalModule",
    "LegalQueryType",
    "LegalGraphQuery",
    "LegalGraphPath",
    "LegalKnowledgeSubgraph",
    # 查询路由
    "LegalQueryRouter",
    "LegalSearchStrategy",
    "LegalQueryCategory",
    "LegalQueryAnalysis",
    # 生成模块
    'LegalGenerationModule'
]
