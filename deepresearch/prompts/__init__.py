#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DeepResearch Prompts 模块"""

from .planner_prompts import (
    PLANNER_SYSTEM_PROMPT,
    TASK_DECOMPOSITION_PROMPT,
    COVERAGE_CHECK_PROMPT,
)
from .synthesis_prompts import (
    SYNTHESIS_SYSTEM_PROMPT,
    KNOWLEDGE_SYNTHESIS_PROMPT,
    REASONING_CHAIN_PROMPT,
)

__all__ = [
    "PLANNER_SYSTEM_PROMPT",
    "TASK_DECOMPOSITION_PROMPT",
    "COVERAGE_CHECK_PROMPT",
    "SYNTHESIS_SYSTEM_PROMPT",
    "KNOWLEDGE_SYNTHESIS_PROMPT",
    "REASONING_CHAIN_PROMPT",
]
