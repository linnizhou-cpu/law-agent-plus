#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律检索工具

将现有的 MilvusLegalIndexModule 和 GraphLegalRetrievalModule 封装为 LangChain Tools。
这些工具供 RetrievalAgent 调用，实现向量检索、图检索和混合检索功能。

作者: Anthony
日期: 2025-03
"""

from typing import List, Dict, Any, Optional, Type
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool
from langchain_core.documents import Document

# 导入现有模块
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_modules import MilvusLegalIndexModule, GraphLegalRetrievalModule


# =============================================================================
# 输入模型定义
# =============================================================================

class VectorSearchInput(BaseModel):
    """向量检索输入参数"""
    query: str = Field(description="用户的法律查询")
    top_k: int = Field(default=10, description="返回结果数量")


class GraphSearchInput(BaseModel):
    """图检索输入参数"""
    query: str = Field(description="用户的法律查询")
    top_k: int = Field(default=10, description="返回结果数量")
    max_depth: int = Field(default=3, description="最大多跳深度")


class HybridSearchInput(BaseModel):
    """混合检索输入参数"""
    query: str = Field(description="用户的法律查询")
    top_k: int = Field(default=10, description="返回结果数量")
    vector_weight: float = Field(default=0.5, description="向量检索权重")
    graph_weight: float = Field(default=0.5, description="图检索权重")


class ProvisionSearchInput(BaseModel):
    """法条检索输入参数"""
    query: str = Field(description="法律查询或法条关键词")
    top_k: int = Field(default=5, description="返回法条数量")


class CaseSearchInput(BaseModel):
    """案例检索输入参数"""
    query: str = Field(description="案情描述或案例关键词")
    top_k: int = Field(default=5, description="返回案例数量")


# =============================================================================
# 工具实现
# =============================================================================

class VectorSearchTool(BaseTool):
    """
    向量检索工具

    使用Milvus进行向量相似度搜索，适用于语义匹配查询。
    底层调用 MilvusLegalIndexModule 的 search 方法。
    """
    name: str = "vector_search"
    description: str = "使用向量相似度搜索法律文档，适用于语义匹配查询。返回最相关的法律条文或案例文档。"
    args_schema: Type[BaseModel] = VectorSearchInput

    # 依赖注入现有模块
    index_module: MilvusLegalIndexModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        执行向量检索

        Args:
            query: 用户查询
            top_k: 返回结果数量

        Returns:
            检索结果列表，每个元素包含 text, doc_type, score, metadata
        """
        try:
            results = self.index_module.search(query, top_k=top_k)
            return [
                {
                    "text": r.get("text", ""),
                    "doc_type": r.get("doc_type", ""),
                    "score": r.get("score", 0.0),
                    "node_id": r.get("node_id", ""),
                    "metadata": {
                        "article_number": r.get("article_number"),
                        "case_cause": r.get("case_cause"),
                        "title": r.get("title"),
                        "book": r.get("book"),
                    }
                }
                for r in results
            ]
        except Exception as e:
            return [{"error": str(e), "text": "", "doc_type": "", "score": 0.0}]


class GraphSearchTool(BaseTool):
    """
    图检索工具

    使用Neo4j知识图谱进行多跳推理检索，适用于关系查询和法律推理。
    底层调用 GraphLegalRetrievalModule 的 graph_rag_search 方法。
    """
    name: str = "graph_search"
    description: str = "使用知识图谱进行多跳推理检索，适用于需要关系查询和法律推理的场景。可以找到法条与案例之间的关联。"
    args_schema: Type[BaseModel] = GraphSearchInput

    graph_module: GraphLegalRetrievalModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, query: str, top_k: int = 10, max_depth: int = 3) -> List[Dict[str, Any]]:
        """
        执行图检索

        Args:
            query: 用户查询
            top_k: 返回结果数量
            max_depth: 最大多跳深度

        Returns:
            检索结果列表
        """
        try:
            documents: List[Document] = self.graph_module.graph_rag_search(query, top_k=top_k)
            return [
                {
                    "text": doc.page_content,
                    "doc_type": doc.metadata.get("doc_type", ""),
                    "score": doc.metadata.get("score", 0.0),
                    "node_id": doc.metadata.get("node_id", ""),
                    "metadata": dict(doc.metadata)
                }
                for doc in documents
            ]
        except Exception as e:
            return [{"error": str(e), "text": "", "doc_type": "", "score": 0.0}]


class HybridSearchTool(BaseTool):
    """
    混合检索工具

    同时使用向量检索和图检索，智能融合结果。
    适用于需要综合语义匹配和关系推理的复杂查询。
    """
    name: str = "hybrid_search"
    description: str = "同时使用向量检索和图检索，智能融合两种检索方式的结果。适用于复杂的法律查询场景。"
    args_schema: Type[BaseModel] = HybridSearchInput

    index_module: MilvusLegalIndexModule = Field(exclude=True)
    graph_module: GraphLegalRetrievalModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(
        self,
        query: str,
        top_k: int = 10,
        vector_weight: float = 0.5,
        graph_weight: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        执行混合检索

        Args:
            query: 用户查询
            top_k: 返回结果数量
            vector_weight: 向量检索权重
            graph_weight: 图检索权重

        Returns:
            融合后的检索结果列表
        """
        try:
            # 向量检索
            vector_results = self.index_module.search(query, top_k=top_k)

            # 图检索
            graph_docs = self.graph_module.graph_rag_search(query, top_k=top_k)
            graph_results = [
                {"text": d.page_content, "metadata": d.metadata}
                for d in graph_docs
            ]

            # 融合结果
            merged = self._merge_results(
                vector_results,
                graph_results,
                vector_weight,
                graph_weight,
                top_k
            )
            return merged
        except Exception as e:
            return [{"error": str(e), "text": "", "doc_type": "", "score": 0.0}]

    def _merge_results(
        self,
        vector_results: List[Dict],
        graph_results: List[Dict],
        vector_weight: float,
        graph_weight: float,
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        融合检索结果

        使用加权倒数排名融合（Weighted Reciprocal Rank Fusion）
        """
        merged = {}

        # 处理向量检索结果
        for i, r in enumerate(vector_results):
            key = r.get("node_id", f"v_{i}")
            # 倒数排名分数
            score = (1.0 / (i + 1)) * vector_weight
            if key in merged:
                merged[key]["score"] += score
            else:
                merged[key] = {
                    "text": r.get("text", ""),
                    "score": score,
                    "doc_type": r.get("doc_type", ""),
                    "node_id": key,
                    "metadata": r
                }

        # 处理图检索结果
        for i, r in enumerate(graph_results):
            key = r.get("metadata", {}).get("node_id", f"g_{i}")
            score = (1.0 / (i + 1)) * graph_weight
            if key in merged:
                merged[key]["score"] += score
            else:
                merged[key] = {
                    "text": r.get("text", ""),
                    "score": score,
                    "doc_type": r.get("metadata", {}).get("doc_type", ""),
                    "node_id": key,
                    "metadata": r.get("metadata", {})
                }

        # 按分数排序并返回top_k
        sorted_results = sorted(merged.values(), key=lambda x: x["score"], reverse=True)
        return sorted_results[:top_k]


class ProvisionSearchTool(BaseTool):
    """
    法条专用检索工具

    专门检索民法典法条内容，适用于明确的法条查询场景。
    """
    name: str = "provision_search"
    description: str = "专门检索民法典法条内容。当用户询问特定法条或法律条文时使用此工具。"
    args_schema: Type[BaseModel] = ProvisionSearchInput

    index_module: MilvusLegalIndexModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        执行法条检索

        Args:
            query: 用户查询
            top_k: 返回法条数量

        Returns:
            法条列表
        """
        try:
            results = self.index_module.search_provisions(query, top_k=top_k)
            return [
                {
                    "text": r.get("text", ""),
                    "doc_type": "provision",
                    "article_number": r.get("article_number"),
                    "book": r.get("book", ""),
                    "chapter": r.get("chapter", ""),
                    "score": r.get("score", 0.0),
                    "node_id": r.get("node_id", ""),
                    "metadata": r
                }
                for r in results
            ]
        except Exception as e:
            return [{"error": str(e), "text": "", "doc_type": "provision", "score": 0.0}]


class CaseSearchTool(BaseTool):
    """
    案例专用检索工具

    专门检索法律案例，适用于案例查询和分析场景。
    """
    name: str = "case_search"
    description: str = "专门检索法律案例。当用户询问案例、判决、或需要参考类似案例时使用此工具。"
    args_schema: Type[BaseModel] = CaseSearchInput

    index_module: MilvusLegalIndexModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        执行案例检索

        Args:
            query: 用户查询
            top_k: 返回案例数量

        Returns:
            案例列表
        """
        try:
            results = self.index_module.search_cases(query, top_k=top_k)
            return [
                {
                    "text": r.get("text", ""),
                    "doc_type": "case",
                    "title": r.get("title", ""),
                    "case_cause": r.get("case_cause", ""),
                    "entry_no": r.get("entry_no", ""),
                    "score": r.get("score", 0.0),
                    "node_id": r.get("node_id", ""),
                    "metadata": r
                }
                for r in results
            ]
        except Exception as e:
            return [{"error": str(e), "text": "", "doc_type": "case", "score": 0.0}]


# =============================================================================
# 工具工厂函数
# =============================================================================

def create_retrieval_tools(
    index_module: MilvusLegalIndexModule,
    graph_module: GraphLegalRetrievalModule
) -> List[BaseTool]:
    """
    创建检索工具集合

    Args:
        index_module: Milvus向量索引模块
        graph_module: Neo4j图检索模块

    Returns:
        工具列表
    """
    return [
        VectorSearchTool(index_module=index_module),
        GraphSearchTool(graph_module=graph_module),
        HybridSearchTool(index_module=index_module, graph_module=graph_module),
        ProvisionSearchTool(index_module=index_module),
        CaseSearchTool(index_module=index_module),
    ]
