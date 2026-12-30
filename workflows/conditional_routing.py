#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
条件路由模块

定义LangGraph的条件边逻辑，决定工作流的下一步走向。

作者: Anthony
日期: 2025-03
"""

from typing import Literal
from state.legal_state import LegalRAGState


def route_from_supervisor(state: LegalRAGState) -> Literal["analysis", "retrieval", "generation", "deep_research_planner", "end"]:
    """
    从Supervisor路由到下一个Agent

    决策逻辑：
    1. 如果还没有分析结果 → analysis
    2. 如果已分析但没有文档 → retrieval
    3. 如果有文档但没有回答 → generation
    4. 如果已有回答 → end

    Args:
        state: 当前状态

    Returns:
        下一个节点名称
    """
    next_agent = state.get("next_agent", "analysis")

    # 映射到有效节点
    mapping = {
        "analysis": "analysis",
        "retrieval": "retrieval",
        "generation": "generation",
        "deep_research_planner": "deep_research_planner",
        "end": "end"
    }

    return mapping.get(next_agent, "analysis")


def route_from_retrieval(state: LegalRAGState) -> Literal["analysis", "generation", "supervisor"]:
    """
    从Retrieval路由到下一个Agent

    决策逻辑：
    1. 如果检索结果不足，可能需要重新分析 → analysis
    2. 如果检索完成，进入生成 → generation
    3. 默认返回supervisor进行决策 → supervisor

    Args:
        state: 当前状态

    Returns:
        下一个节点名称
    """
    documents = state.get("documents", [])
    query_analysis = state.get("query_analysis", {})

    # 检查检索结果
    if len(documents) == 0:
        # 没有检索到结果，可能需要重新分析
        return "supervisor"

    # 检查是否需要补充检索
    complexity = query_analysis.get("complexity", 0)
    if complexity > 0.7 and len(documents) < 5:
        # 复杂查询但结果不足，返回supervisor决策
        return "supervisor"

    # 正常流程：进入生成
    return "generation"


def route_from_analysis(state: LegalRAGState) -> Literal["retrieval", "deep_research_planner", "supervisor"]:
    """
    从Analysis路由到下一个Agent

    决策逻辑：
    1. 简单查询（hop_count <= 1）→ 原有 retrieval
    2. 复杂查询（hop_count >= 2）或强制深度研究 → deep_research_planner
    3. 分析失败 → supervisor

    Args:
        state: 当前状态

    Returns:
        下一个节点名称
    """
    query_analysis = state.get("query_analysis")

    if query_analysis is None:
        return "supervisor"

    # 判断是否需要深度研究
    # query_analysis 的 complexity 字段或 hop_count 字段
    complexity = query_analysis.get("complexity", 0.0)
    hop_count = query_analysis.get("hop_count", 1)
    research_mode = state.get("research_mode", "standard")

    # standard_forced 模式：忽略复杂度路由，强制走普通检索
    if research_mode == "standard_forced":
        return "retrieval"

    if research_mode == "deep_research" or hop_count >= 2 or complexity >= 0.7:
        return "deep_research_planner"

    return "retrieval"


def route_from_generation(state: LegalRAGState) -> Literal["end", "supervisor"]:
    """
    从Generation路由到下一个节点

    决策逻辑：
    1. 生成完成 → end
    2. 生成失败 → supervisor

    Args:
        state: 当前状态

    Returns:
        下一个节点名称
    """
    answer = state.get("answer")
    error = state.get("error")

    if error:
        return "supervisor"

    if answer:
        return "end"

    return "supervisor"


def should_continue(state: LegalRAGState) -> bool:
    """
    判断工作流是否应该继续

    Args:
        state: 当前状态

    Returns:
        True如果应该继续，False如果应该结束
    """
    is_complete = state.get("is_complete", False)
    iteration = state.get("iteration_count", 0)
    max_iterations = 10

    if is_complete:
        return False

    if iteration >= max_iterations:
        return False

    return True


def route_from_deep_research(state: LegalRAGState) -> Literal["generation", "supervisor"]:
    """
    深度研究完成后的路由

    决策逻辑：
    1. 深度研究完成并有合成知识 → generation
    2. 深度研究失败或无结果   → supervisor

    Args:
        state: 当前状态

    Returns:
        下一个节点名称
    """
    synthesized = state.get("synthesized_knowledge")
    error = state.get("error")

    if error:
        return "supervisor"

    if synthesized:
        return "generation"

    # 降级：有普通文档也可以去生成
    documents = state.get("documents") or []
    if documents:
        return "generation"

    return "supervisor"
