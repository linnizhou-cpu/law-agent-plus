#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
状态定义模块

定义LangGraph状态结构和状态转换逻辑
"""

from .legal_state import (
    LegalRAGState,
    LegalQueryAnalysis,
    RetrievedDocument,
    AgentOutput,
    create_initial_state,
    merge_state,
)

__all__ = [
    "LegalRAGState",
    "LegalQueryAnalysis",
    "RetrievedDocument",
    "AgentOutput",
    "create_initial_state",
    "merge_state",
]
