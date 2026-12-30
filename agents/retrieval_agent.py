#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Retrieval Agent - 检索Agent

负责从向量数据库和知识图谱中检索法律文档。
根据查询类型和策略选择合适的检索方式。

作者: Anthony
日期: 2025-03
"""

from typing import Dict, Any, List, Optional
from openai import OpenAI
import time

from state.legal_state import LegalRAGState, merge_state, add_agent_output
from agents.prompts.retrieval_prompts import RETRIEVAL_SYSTEM_PROMPT
from tools.retrieval_tools import (
    VectorSearchTool,
    GraphSearchTool,
    HybridSearchTool,
    ProvisionSearchTool,
    CaseSearchTool
)


class RetrievalAgent:
    """
    检索Agent (Retrieval)

    职责：
    1. 根据查询分析结果选择检索策略
    2. 执行向量检索、图检索或混合检索
    3. 返回相关的法律文档

    检索策略：
    - vector_only: 纯向量检索
    - graph_only: 纯图检索
    - hybrid: 混合检索
    - provision_first: 法条优先
    - case_first: 案例优先
    """

    def __init__(
        self,
        vector_index,  # MilvusLegalIndexModule
        graph_retrieval,  # GraphLegalRetrievalModule
        llm_client: Optional[OpenAI] = None,
        llm_model: str = "qwen-plus",
        default_top_k: int = 10
    ):
        """
        初始化Retrieval Agent

        Args:
            vector_index: Milvus向量索引模块
            graph_retrieval: Neo4j图检索模块
            llm_client: OpenAI客户端（可选，用于智能策略选择）
            llm_model: LLM模型名称
            default_top_k: 默认返回文档数量
        """
        self.vector_index = vector_index
        self.graph_retrieval = graph_retrieval
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.default_top_k = default_top_k

        # 初始化工具
        self.tools = self._init_tools()

    def _init_tools(self) -> Dict[str, Any]:
        """初始化检索工具"""
        return {
            "vector_search": VectorSearchTool(index_module=self.vector_index),
            "graph_search": GraphSearchTool(graph_module=self.graph_retrieval),
            "hybrid_search": HybridSearchTool(
                index_module=self.vector_index,
                graph_module=self.graph_retrieval
            ),
            "provision_search": ProvisionSearchTool(index_module=self.vector_index),
            "case_search": CaseSearchTool(index_module=self.vector_index),
        }

    def run(self, state: LegalRAGState) -> LegalRAGState:
        """
        执行Retrieval逻辑

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 更新当前Agent
        state = merge_state(state, {"current_agent": "supervisor"})

        # 获取查询和分析结果
        query = state.get("query", "")
        query_analysis = state.get("query_analysis", {})

        # 确定检索策略
        strategy = self._determine_strategy(state, query_analysis)
        top_k = query_analysis.get("top_k", self.default_top_k)

        # 记录开始时间
        start_time = time.time()

        # 执行检索
        documents = self._execute_retrieval(query, strategy, top_k)

        # 计算耗时
        elapsed_time = (time.time() - start_time) * 1000

        # 更新状态
        state = merge_state(state, {
            "documents": documents,
            "retrieval_strategy": strategy,
            "retrieval_stats": {
                "strategy": strategy,
                "document_count": len(documents),
                "elapsed_ms": elapsed_time,
                "top_k": top_k
            }
        })

        # 记录输出
        state = add_agent_output(
            state,
            agent_name="retrieval",
            action=f"strategy:{strategy}",
            result=f"检索到 {len(documents)} 个文档"
        )

        return state

    def _determine_strategy(
        self,
        state: LegalRAGState,
        query_analysis: Dict[str, Any]
    ) -> str:
        """
        确定检索策略

        优先使用分析结果中的推荐策略，否则使用默认策略
        """
        # 从分析结果获取推荐策略
        recommended = query_analysis.get("recommended_strategy", "")
        if recommended:
            return recommended

        # 从意图获取策略
        intent = query_analysis.get("intent", "")
        category = query_analysis.get("category", "")

        # 根据类别选择策略
        strategy_map = {
            "provision_query": "provision_first",
            "case_query": "case_first",
            "legal_advice": "hybrid",
            "reasoning": "hybrid"
        }

        if category in strategy_map:
            return strategy_map[category]

        # 根据意图选择策略
        intent_map = {
            "provision_lookup": "provision_first",
            "case_lookup": "case_first",
            "legal_reasoning": "hybrid",
            "legal_advice": "hybrid"
        }

        if intent in intent_map:
            return intent_map[intent]

        # 默认使用混合检索
        return "hybrid"

    def _execute_retrieval(
        self,
        query: str,
        strategy: str,
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        执行检索

        Args:
            query: 用户查询
            strategy: 检索策略
            top_k: 返回文档数量

        Returns:
            检索结果列表
        """
        documents = []

        try:
            # 1. 先检测是否有法条编号，如果有则优先使用图数据库精确查询
            import re
            article_patterns = [
                r'第(\d+)条',
                r'(\d+)条',
            ]
            article_numbers = []
            for pattern in article_patterns:
                matches = re.findall(pattern, query)
                article_numbers.extend([int(m) for m in matches])

            if article_numbers:
                # 使用图数据库精确查询
                print(f"[检索] 检测到法条编号: {article_numbers}，使用图数据库精确查询")
                graph_docs = self.graph_retrieval.graph_rag_search(query, top_k)
                if graph_docs:
                    for doc in graph_docs:
                        documents.append({
                            "text": doc.page_content,
                            "doc_type": doc.metadata.get("doc_type", "provision"),
                            "article_number": doc.metadata.get("article_number"),
                            "book": doc.metadata.get("book", ""),
                            "chapter": doc.metadata.get("chapter", ""),
                            "score": 1.0,  # 精确匹配给最高分
                            "node_id": doc.metadata.get("full_citation", ""),
                        })
                    print(f"[检索] 图数据库返回 {len(documents)} 个文档")
                    return documents

            # 2. 没有法条编号或图数据库没有结果，使用常规检索
            if strategy == "vector_only":
                documents = self.tools["vector_search"]._run(query, top_k)

            elif strategy == "graph_only":
                documents = self.tools["graph_search"]._run(query, top_k)

            elif strategy == "hybrid":
                documents = self.tools["hybrid_search"]._run(query, top_k)

            elif strategy == "provision_first":
                # 先检索法条
                provisions = self.tools["provision_search"]._run(query, top_k // 2 + 2)
                # 再补充案例
                cases = self.tools["case_search"]._run(query, top_k // 2)
                documents = provisions + cases

            elif strategy == "case_first":
                # 先检索案例
                cases = self.tools["case_search"]._run(query, top_k // 2 + 2)
                # 再补充法条
                provisions = self.tools["provision_search"]._run(query, top_k // 2)
                documents = cases + provisions

            else:
                # 默认混合检索
                documents = self.tools["hybrid_search"]._run(query, top_k)

        except Exception as e:
            print(f"检索错误: {e}")
            import traceback
            traceback.print_exc()
            documents = []

        # 后处理：去重和排序
        documents = self._post_process(documents, top_k)

        return documents

    def _post_process(
        self,
        documents: List[Dict[str, Any]],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        后处理检索结果

        - 去重
        - 过滤无效结果
        - 限制数量
        """
        if not documents:
            return []

        # 去重（基于node_id）
        seen = set()
        unique_docs = []
        for doc in documents:
            node_id = doc.get("node_id", "")
            if node_id and node_id not in seen:
                seen.add(node_id)
                unique_docs.append(doc)
            elif not node_id:
                unique_docs.append(doc)

        # 过滤无效结果
        valid_docs = [
            doc for doc in unique_docs
            if doc.get("text") and not doc.get("error")
        ]

        # 按分数排序
        valid_docs.sort(key=lambda x: x.get("score", 0), reverse=True)

        # 限制数量
        return valid_docs[:top_k]

    def search_provisions(self, query: str, top_k: int = 5) -> List[Dict]:
        """便捷方法：检索法条"""
        return self.tools["provision_search"]._run(query, top_k)

    def search_cases(self, query: str, top_k: int = 5) -> List[Dict]:
        """便捷方法：检索案例"""
        return self.tools["case_search"]._run(query, top_k)

    def search_hybrid(self, query: str, top_k: int = 10) -> List[Dict]:
        """便捷方法：混合检索"""
        return self.tools["hybrid_search"]._run(query, top_k)
