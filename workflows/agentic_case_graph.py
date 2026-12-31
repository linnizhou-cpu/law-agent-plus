#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Agentic 案件研判工作流

相比 `CaseAnalysisGraph` 的固定链路，本图加入 Planner / Executor /
Verifier 三段式闭环，用任务计划驱动工具调用。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agents.case_planner_agent import CasePlannerAgent
from agents.case_tool_executor_agent import CaseToolExecutorAgent
from agents.case_verifier_agent import CaseVerifierAgent
from agents.citation_verifier_agent import CitationVerifierAgent
from case_models import build_case_file
from state.legal_state import AgentOutput, add_agent_output, merge_state


class AgenticCaseGraphState(TypedDict, total=False):
    """Agentic 案件研判状态"""

    query: str
    case_description: str
    case_type: str
    require_research: bool
    as_of: str
    case_id: str
    references: List[Dict[str, str]]
    case_elements: Dict[str, Any]
    legal_issues: List[str]
    case_file: Dict[str, Any]
    case_plan: List[Dict[str, Any]]
    claims: List[Dict[str, Any]]
    evidence_gaps: Dict[str, Any]
    legal_research_summary: Dict[str, Any]
    limitation_analysis: Dict[str, Any]
    damages_analysis: Dict[str, Any]
    citation_report: Dict[str, Any]
    task_results: Dict[str, Any]
    completed_tasks: List[str]
    case_verification: Dict[str, Any]
    clarification_questions: List[str]
    repair_tasks: List[Dict[str, Any]]
    recommendations: List[str]
    current_agent: Optional[str]
    next_agent: Optional[str]
    agent_outputs: List[AgentOutput]
    is_complete: bool
    error: Optional[str]


class AgenticCaseGraph:
    """
    任务规划驱动的案件研判图

    case_builder -> case_planner -> tool_executor -> citation_verifier -> case_verifier -> END
    """

    def __init__(
        self,
        legal_research_agent=None,
        retrieval_agent=None,
        research_coordinator=None,
    ):
        self.require_research = any(x is not None for x in (retrieval_agent, research_coordinator, legal_research_agent))
        self.as_of = getattr(legal_research_agent, "as_of", None)
        self.case_planner = CasePlannerAgent()
        self.tool_executor = CaseToolExecutorAgent(
            legal_research_agent=legal_research_agent,
            retrieval_agent=retrieval_agent,
            research_coordinator=research_coordinator,
        )
        self.citation_verifier = CitationVerifierAgent()
        self.case_verifier = CaseVerifierAgent()
        self.app = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgenticCaseGraphState)
        workflow.add_node("case_builder", self._case_builder_node)
        workflow.add_node("case_planner", self.case_planner.run)
        workflow.add_node("tool_executor", self.tool_executor.run)
        workflow.add_node("citation_verifier", self.citation_verifier.run)
        workflow.add_node("case_verifier", self.case_verifier.run)

        workflow.set_entry_point("case_builder")
        workflow.add_edge("case_builder", "case_planner")
        workflow.add_edge("case_planner", "tool_executor")
        workflow.add_edge("tool_executor", "citation_verifier")
        workflow.add_edge("citation_verifier", "case_verifier")
        workflow.add_edge("case_verifier", END)
        return workflow.compile()

    def _case_builder_node(self, state: AgenticCaseGraphState) -> AgenticCaseGraphState:
        if self.as_of and state.get("as_of") and self.as_of != state["as_of"]:
            raise ValueError("检索日期和核验日期不一致")
        state = {**state, "require_research": self.require_research, "as_of": state.get("as_of") or self.as_of}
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
            "next_agent": "case_planner",
        })
        return add_agent_output(
            state,
            agent_name="case_builder",
            action="build_case_file",
            result=f"构建案件对象: {case_file.title}",
        )

    def analyze(
        self,
        case_description: str,
        case_type: str = "",
        case_elements: Optional[Dict[str, Any]] = None,
        legal_issues: Optional[List[str]] = None,
        as_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        initial_state: AgenticCaseGraphState = {
            "query": case_description,
            "as_of": as_of,
            "case_description": case_description,
            "case_type": case_type,
            "case_elements": case_elements or {},
            "legal_issues": legal_issues or [],
            "agent_outputs": [],
            "task_results": {},
            "completed_tasks": [],
            "is_complete": False,
            "error": None,
        }
        return self.app.invoke(initial_state)
