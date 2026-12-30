#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Supervisor Agent - 协调Agent

负责工作流编排，决定调用哪个Agent以及执行顺序。
是整个多Agent系统的核心协调者。

作者: Anthony
日期: 2025-03
"""

from typing import Dict, Any, List, Optional
from openai import OpenAI
import json
import re

from state.legal_state import LegalRAGState, merge_state, add_agent_output
from agents.prompts.supervisor_prompts import (
    SUPERVISOR_SYSTEM_PROMPT,
    SUPERVISOR_ROUTING_PROMPT
)


class SupervisorAgent:
    """
    协调Agent (Supervisor)

    职责：
    1. 分析用户查询，确定工作流程
    2. 协调其他Agent的执行顺序
    3. 判断工作流是否完成

    工作流程：
    START → Supervisor → [Analysis → Retrieval → Generation] → END
    """

    def __init__(
        self,
        llm_client: OpenAI,
        llm_model: str = "qwen-plus",
        max_iterations: int = 10
    ):
        """
        初始化Supervisor Agent

        Args:
            llm_client: OpenAI客户端
            llm_model: 使用的LLM模型
            max_iterations: 最大迭代次数，防止无限循环
        """
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.max_iterations = max_iterations

    def run(self, state: LegalRAGState) -> LegalRAGState:
        """
        执行Supervisor逻辑

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 更新当前Agent
        state = merge_state(state, {"current_agent": "supervisor"})

        # 检查迭代次数
        iteration = state.get("iteration_count", 0)
        if iteration >= self.max_iterations:
            return merge_state(state, {
                "is_complete": True,
                "error": "达到最大迭代次数",
                "next_agent": "end"
            })

        # 决定下一个Agent
        next_agent = self._decide_next_agent(state)

        # 记录输出
        state = add_agent_output(
            state,
            agent_name="supervisor",
            action="route",
            result=f"决定下一步: {next_agent}"
        )

        # 更新状态
        state = merge_state(state, {
            "next_agent": next_agent,
            "iteration_count": iteration + 1,
            "is_complete": next_agent == "end"
        })

        return state

    def _decide_next_agent(self, state: LegalRAGState) -> str:
        """
        决定下一个要执行的Agent

        决策逻辑：
        1. 如果还没有分析结果 → Analysis
        2. 如果已分析但没有文档 → Retrieval
        3. 如果有文档但没有回答 → Generation
        4. 如果已有回答 → End

        Args:
            state: 当前状态

        Returns:
            下一个Agent名称
        """
        # 获取状态信息
        query_analysis = state.get("query_analysis")
        documents = state.get("documents") or []
        answer = state.get("answer")

        # 检查各阶段完成情况
        has_analysis = query_analysis is not None
        has_documents = len(documents) > 0
        has_answer = answer is not None and len(answer) > 0

        # 使用LLM进行智能路由（可选）
        if self._should_use_llm_routing(state):
            return self._llm_routing(state)

        # 规则路由
        if not has_analysis:
            return "analysis"
        elif not has_documents:
            return "retrieval"
        elif not has_answer:
            return "generation"
        else:
            return "end"

    def _should_use_llm_routing(self, state: LegalRAGState) -> bool:
        """
        判断是否需要使用LLM进行路由

        对于复杂查询，使用LLM可以获得更好的路由决策
        """
        query_analysis = state.get("query_analysis") or {}
        complexity = query_analysis.get("complexity", 0) if query_analysis else 0

        # 复杂度超过0.7时使用LLM路由
        return complexity > 0.7

    def _llm_routing(self, state: LegalRAGState) -> str:
        """
        使用LLM进行智能路由

        Args:
            state: 当前状态

        Returns:
            下一个Agent名称
        """
        # 构建路由提示词
        prompt = SUPERVISOR_ROUTING_PROMPT.format(
            query=state.get("query", ""),
            current_agent=state.get("current_agent", ""),
            completed_agents=self._get_completed_agents(state),
            doc_count=len(state.get("documents", [])),
            has_analysis=state.get("query_analysis") is not None,
            has_answer=state.get("answer") is not None
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": SUPERVISOR_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=200
            )

            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)

            if json_match:
                result = json.loads(json_match.group())
                next_agent = result.get("next_agent", "analysis")

                # 验证返回值
                valid_agents = ["analysis", "retrieval", "generation", "end"]
                if next_agent in valid_agents:
                    return next_agent

        except Exception as e:
            print(f"LLM路由失败: {e}")

        # 回退到规则路由
        return self._rule_based_routing(state)

    def _rule_based_routing(self, state: LegalRAGState) -> str:
        """基于规则的路由"""
        query_analysis = state.get("query_analysis")
        documents = state.get("documents", [])
        answer = state.get("answer")

        if not query_analysis:
            return "analysis"
        elif not documents:
            return "retrieval"
        elif not answer:
            return "generation"
        else:
            return "end"

    def _get_completed_agents(self, state: LegalRAGState) -> str:
        """获取已完成的Agent列表"""
        completed = []

        if state.get("query_analysis"):
            completed.append("Analysis")
        if state.get("documents"):
            completed.append("Retrieval")
        if state.get("answer"):
            completed.append("Generation")

        return ", ".join(completed) if completed else "无"

    def get_workflow_summary(self, state: LegalRAGState) -> Dict[str, Any]:
        """
        获取工作流摘要

        Args:
            state: 当前状态

        Returns:
            工作流摘要
        """
        return {
            "query": state.get("query", "")[:100],
            "iteration": state.get("iteration_count", 0),
            "current_agent": state.get("current_agent", ""),
            "next_agent": state.get("next_agent", ""),
            "is_complete": state.get("is_complete", False),
            "has_analysis": state.get("query_analysis") is not None,
            "document_count": len(state.get("documents", [])),
            "has_answer": state.get("answer") is not None,
            "agent_outputs": len(state.get("agent_outputs", []))
        }
