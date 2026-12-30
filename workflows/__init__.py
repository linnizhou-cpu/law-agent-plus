#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LangGraph工作流模块

定义法律RAG系统的StateGraph工作流

完整 LegalRAGGraph 会加载检索 Agent 和数据库客户端。包级导入保持
轻量，便于单独测试路由函数、配置和 DeepResearch 组件。
"""

from .conditional_routing import (
    route_from_supervisor,
    route_from_retrieval,
    route_from_analysis,
    route_from_generation,
    route_from_deep_research,
)
from .graph_config import GraphConfig

try:
    from .legal_rag_graph import LegalRAGGraph
except ModuleNotFoundError:
    LegalRAGGraph = None

try:
    from .case_analysis_graph import CaseAnalysisGraph, CaseAnalysisGraphState
except ModuleNotFoundError:
    CaseAnalysisGraph = None
    CaseAnalysisGraphState = None

try:
    from .agentic_case_graph import AgenticCaseGraph, AgenticCaseGraphState
except ModuleNotFoundError:
    AgenticCaseGraph = None
    AgenticCaseGraphState = None

__all__ = [
    "LegalRAGGraph",
    "CaseAnalysisGraph",
    "CaseAnalysisGraphState",
    "AgenticCaseGraph",
    "AgenticCaseGraphState",
    "route_from_supervisor",
    "route_from_retrieval",
    "route_from_analysis",
    "route_from_generation",
    "route_from_deep_research",
    "GraphConfig",
]
