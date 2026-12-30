#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件研判轻量工作流

该图专门验证案件对象构建、请求权构成要件分析和证据缺口分析。
它不依赖 Milvus、Neo4j 或 LLM，适合作为 Legal RAG 主图升级前的
可测试业务链路。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agents.claim_element_agent import ClaimElementAgent
from agents.evidence_gap_agent import EvidenceGapAgent
from case_models import build_case_file
from state.legal_state import AgentOutput, add_agent_output, merge_state


class CaseAnalysisGraphState(TypedDict, total=False):
    """案件研判图状态"""

    query: str
    case_description: str
    case_type: str
    case_elements: Dict[str, Any]
    legal_issues: List[str]
    case_file: Dict[str, Any]
    claims: List[Dict[str, Any]]
    evidence_gaps: Dict[str, Any]
    recommendations: List[str]
    current_agent: Optional[str]
    next_agent: Optional[str]
    agent_outputs: List[AgentOutput]
    is_complete: bool
    error: Optional[str]


class CaseAnalysisGraph:
    """
    案件研判轻量图

    流程：
    case_builder -> claim_element -> evidence_gap -> END
    """

    def __init__(self):
        self.claim_element_agent = ClaimElementAgent()
        self.evidence_gap_agent = EvidenceGapAgent()
        self.app = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(CaseAnalysisGraphState)
        workflow.add_node("case_builder", self._case_builder_node)
        workflow.add_node("claim_element", self.claim_element_agent.run)
        workflow.add_node("evidence_gap", self._evidence_gap_node)

        workflow.set_entry_point("case_builder")
        workflow.add_edge("case_builder", "claim_element")
        workflow.add_edge("claim_element", "evidence_gap")
        workflow.add_edge("evidence_gap", END)
        return workflow.compile()

    def _case_builder_node(self, state: CaseAnalysisGraphState) -> CaseAnalysisGraphState:
        case_description = state.get("case_description") or state.get("query", "")
        case_file = build_case_file(
            case_description=case_description,
            case_type=state.get("case_type", ""),
            case_elements=state.get("case_elements") or {},
            legal_issues=state.get("legal_issues") or [],
            case_id=state.get("case_id", "case_demo"),
        )

        state = merge_state(state, {
            "current_agent": "case_builder",
            "case_file": case_file.to_dict(),
            "next_agent": "claim_element",
        })
        return add_agent_output(
            state,
            agent_name="case_builder",
            action="build_case_file",
            result=f"构建案件对象: {case_file.title}",
        )

    def _evidence_gap_node(self, state: CaseAnalysisGraphState) -> CaseAnalysisGraphState:
        state = self.evidence_gap_agent.run(state)
        return merge_state(state, {
            "is_complete": True,
            "next_agent": "end",
        })

    def analyze(
        self,
        case_description: str,
        case_type: str = "",
        case_elements: Optional[Dict[str, Any]] = None,
        legal_issues: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        initial_state: CaseAnalysisGraphState = {
            "query": case_description,
            "case_description": case_description,
            "case_type": case_type,
            "case_elements": case_elements or {},
            "legal_issues": legal_issues or [],
            "agent_outputs": [],
            "is_complete": False,
            "error": None,
        }
        return self.app.invoke(initial_state)
