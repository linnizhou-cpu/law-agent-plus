#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepResearch 模块

法律深度研究核心模块，参考字节跳动 DeerFlow v2.0 的 Sub-Agent 并行架构
与阿里 Qwen-Agent 的 RAG 聚合策略，实现迭代式多跳法律深度检索。

主要组件：
- DeepResearchPlanner      : 问题拆解 → 子任务规划
- SubAgentRunner           : 并行 Sub-Agent 执行引擎
- ResearchCoordinator      : 迭代研究循环控制
- KnowledgeSynthesizer     : 多源知识合成
- CoverageEvaluator        : 覆盖度评估

作者: Anthony
日期: 2026-04
版本: v1.0.0
"""

from .planner import DeepResearchPlanner, ResearchPlan, ResearchTask
from .sub_agent_runner import (
    ResearchResult,
    SubAgentRunner,
    build_default_executor_map,
)
from .coverage_evaluator import CoverageEvaluator, CoverageReport
from .knowledge_synthesizer import KnowledgeSynthesizer, SynthesizedKnowledge
from .research_coordinator import ResearchCoordinator, ResearchSession

__all__ = [
    # 规划器
    "DeepResearchPlanner",
    "ResearchPlan",
    "ResearchTask",
    # 执行引擎
    "ResearchResult",
    "SubAgentRunner",
    "build_default_executor_map",
    # 评估器
    "CoverageEvaluator",
    "CoverageReport",
    # 合成器
    "KnowledgeSynthesizer",
    "SynthesizedKnowledge",
    # 协调器
    "ResearchCoordinator",
    "ResearchSession",
]
