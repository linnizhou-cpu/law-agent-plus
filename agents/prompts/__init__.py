#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Agent提示词模块"""

from .supervisor_prompts import SUPERVISOR_SYSTEM_PROMPT, SUPERVISOR_ROUTING_PROMPT
from .retrieval_prompts import RETRIEVAL_SYSTEM_PROMPT
from .analysis_prompts import ANALYSIS_SYSTEM_PROMPT, QUERY_ANALYSIS_PROMPT
from .generation_prompts import GENERATION_SYSTEM_PROMPT, LEGAL_REASONING_PROMPT

__all__ = [
    "SUPERVISOR_SYSTEM_PROMPT",
    "SUPERVISOR_ROUTING_PROMPT",
    "RETRIEVAL_SYSTEM_PROMPT",
    "ANALYSIS_SYSTEM_PROMPT",
    "QUERY_ANALYSIS_PROMPT",
    "GENERATION_SYSTEM_PROMPT",
    "LEGAL_REASONING_PROMPT",
]
