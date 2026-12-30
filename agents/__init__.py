#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG多Agent系统

基于LangGraph实现的多Agent协作架构。

注意：部分 Agent 依赖 Milvus、Neo4j、LangChain 等外部服务或可选依赖。
包级导入保持宽容，避免只使用轻量案件分析模块时被检索依赖阻塞。
"""

from .claim_element_agent import ClaimElementAgent, ClaimElementAnalyzer
from .evidence_gap_agent import EvidenceGapAgent, EvidenceGapAnalyzer
from .case_planner_agent import CasePlannerAgent, CaseTask
from .case_tool_executor_agent import CaseToolExecutorAgent
from .case_verifier_agent import CaseVerifierAgent
from .case_legal_research_agent import CaseLegalResearchAgent
from .citation_verifier_agent import CitationVerifierAgent

try:
    from .supervisor import SupervisorAgent
except ModuleNotFoundError:
    SupervisorAgent = None

try:
    from .retrieval_agent import RetrievalAgent
except ModuleNotFoundError:
    RetrievalAgent = None

try:
    from .analysis_agent import AnalysisAgent
except ModuleNotFoundError:
    AnalysisAgent = None

try:
    from .generation_agent import GenerationAgent
except ModuleNotFoundError:
    GenerationAgent = None

__all__ = [
    "SupervisorAgent",
    "RetrievalAgent",
    "AnalysisAgent",
    "GenerationAgent",
    "ClaimElementAgent",
    "ClaimElementAnalyzer",
    "EvidenceGapAgent",
    "EvidenceGapAnalyzer",
    "CasePlannerAgent",
    "CaseTask",
    "CaseToolExecutorAgent",
    "CaseVerifierAgent",
    "CaseLegalResearchAgent",
    "CitationVerifierAgent",
]
