#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generation Agent - 生成Agent

负责基于检索结果生成专业的法律回答。
支持普通回答生成和法律推理生成。

作者: Anthony
日期: 2025-03
"""

from typing import Dict, Any, List, Optional
import time

from state.legal_state import LegalRAGState, merge_state, add_agent_output
from agents.prompts.generation_prompts import (
    GENERATION_SYSTEM_PROMPT,
    LEGAL_RESPONSE_PROMPT,
    LEGAL_REASONING_PROMPT
)
from tools.generation_tools import (
    GenerateAnswerTool,
    LegalReasoningTool,
    FormatSourcesTool
)


class GenerationAgent:
    """
    生成Agent (Generation)

    职责：
    1. 基于检索文档生成法律回答
    2. 对于推理类问题，生成完整的法律推理链
    3. 格式化来源引用
    4. 处理流式输出

    生成模式：
    - 普通生成：适用于一般咨询
    - 推理生成：适用于需要法律推理的复杂问题
    """

    def __init__(
        self,
        generation_module,  # LegalGenerationModule
        llm_client = None,
        llm_model: str = "qwen-plus"
    ):
        """
        初始化Generation Agent

        Args:
            generation_module: LegalGenerationModule实例
            llm_client: OpenAI客户端（可选）
            llm_model: LLM模型名称
        """
        self.generation_module = generation_module
        self.llm_client = llm_client
        self.llm_model = llm_model

        # 初始化工具
        self.tools = self._init_tools()

    def _init_tools(self) -> Dict[str, Any]:
        """初始化生成工具"""
        return {
            "generate_answer": GenerateAnswerTool(generation_module=self.generation_module),
            "legal_reasoning": LegalReasoningTool(generation_module=self.generation_module),
            "format_sources": FormatSourcesTool(generation_module=self.generation_module),
        }

    def run(self, state: LegalRAGState) -> LegalRAGState:
        """
        执行Generation逻辑

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 更新当前Agent
        state = merge_state(state, {"current_agent": "generation"})

        # 获取必要信息
        query = state.get("query", "")
        documents = state.get("documents", [])
        query_analysis = state.get("query_analysis", {})

        # 记录开始时间
        start_time = time.time()

        # 根据是否需要推理选择生成方式
        reasoning_required = query_analysis.get("reasoning_required", False)

        if reasoning_required:
            # 法律推理生成
            result = self._generate_reasoning(state, query, documents, query_analysis)
        else:
            # 普通回答生成
            result = self._generate_answer(query, documents, query_analysis)

        # 格式化来源
        sources = self._format_sources(documents)

        # 计算耗时
        elapsed_time = (time.time() - start_time) * 1000

        # 更新状态
        state = merge_state(state, {
            "answer": result.get("answer", ""),
            "sources": sources,
            "generation_stats": {
                "elapsed_ms": elapsed_time,
                "reasoning_mode": reasoning_required,
                "document_count": len(documents),
                "usage": result.get("usage", {})
            },
            "is_complete": True,
            "next_agent": "end"
        })

        # 记录输出
        state = add_agent_output(
            state,
            agent_name="generation",
            action="reasoning" if reasoning_required else "generate",
            result=f"生成回答 ({len(result.get('answer', ''))} 字符)"
        )

        return state

    def _generate_answer(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        query_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        生成普通回答

        Args:
            query: 用户查询
            documents: 检索文档
            query_analysis: 查询分析结果

        Returns:
            生成结果
        """
        try:
            result = self.tools["generate_answer"]._run(
                query=query,
                documents=documents,
                query_analysis=query_analysis
            )
            return result
        except Exception as e:
            return {
                "answer": f"生成回答时发生错误: {str(e)}",
                "usage": {"error": str(e)}
            }

    def _generate_reasoning(
        self,
        state: LegalRAGState,
        query: str,
        documents: List[Dict[str, Any]],
        query_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        生成法律推理回答

        Args:
            state: 当前状态
            query: 用户查询
            documents: 检索文档
            query_analysis: 查询分析结果

        Returns:
            生成结果
        """
        # 获取推理链（如果有）
        reasoning_chain = state.get("reasoning_chain", [])
        reasoning_chain_str = "\n".join(reasoning_chain) if reasoning_chain else ""

        try:
            result = self.tools["legal_reasoning"]._run(
                query=query,
                documents=documents,
                reasoning_chain=reasoning_chain_str
            )
            return result
        except Exception as e:
            # 回退到普通生成
            return self._generate_answer(query, documents, query_analysis)

    def _format_sources(self, documents: List[Dict[str, Any]]) -> str:
        """
        格式化来源引用

        Args:
            documents: 文档列表

        Returns:
            格式化的来源字符串
        """
        if not documents:
            return ""

        # 分离法条和案例
        provisions = [d for d in documents if d.get("doc_type") == "provision"]
        cases = [d for d in documents if d.get("doc_type") == "case"]

        parts = []

        # 格式化法条
        if provisions:
            parts.append("### 相关法条")
            for i, p in enumerate(provisions[:5], 1):
                article_num = p.get("metadata", {}).get("article_number") or p.get("article_number", "")
                text = p.get("text", "")[:100]
                if article_num:
                    parts.append(f"{i}. 《民法典》第{article_num}条：{text}...")
                else:
                    parts.append(f"{i}. {text[:100]}...")

        # 格式化案例
        if cases:
            parts.append("\n### 相关案例")
            for i, c in enumerate(cases[:3], 1):
                title = c.get("metadata", {}).get("title") or c.get("title", "未知案例")
                parts.append(f"{i}. {title}")

        return "\n".join(parts)

    def generate(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        reasoning: bool = False
    ) -> str:
        """
        便捷方法：生成回答

        Args:
            query: 用户查询
            documents: 检索文档
            reasoning: 是否使用推理模式

        Returns:
            生成的回答
        """
        query_analysis = {"reasoning_required": reasoning}

        if reasoning:
            result = self._generate_reasoning(
                {"reasoning_chain": []},
                query,
                documents,
                query_analysis
            )
        else:
            result = self._generate_answer(query, documents, query_analysis)

        return result.get("answer", "")
