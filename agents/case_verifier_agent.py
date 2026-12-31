#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件结果校验 Agent

检查计划任务执行结果是否完整，并根据证据缺口生成追问问题或返工任务。
"""

from __future__ import annotations

from typing import Any, Dict, List

from state.legal_state import add_agent_output, merge_state


class CaseVerifierAgent:
    """案件研判结果校验器"""

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        plan = state.get("case_plan") or []
        completed = set(state.get("completed_tasks") or [])
        missing_tasks = [
            task for task in plan
            if task.get("task_id") not in completed
        ]
        claims = state.get("claims") or []
        evidence_gaps = state.get("evidence_gaps") or {}
        citation_report = state.get("citation_report") or {}

        clarification_questions = self._build_clarification_questions(evidence_gaps)
        for task in missing_tasks:
            result = (state.get("task_results") or {}).get(task.get("task_id"), {})
            if result.get("message"):
                clarification_questions.append(result["message"])
        repair_tasks = self._build_repair_tasks(missing_tasks, evidence_gaps, state)
        is_complete = not (missing_tasks or repair_tasks or clarification_questions
                           or citation_report.get("needs_human_review"))

        verification = {
            "is_complete": is_complete,
            "missing_tasks": missing_tasks,
            "claim_count": len(claims),
            "gap_count": len(evidence_gaps.get("gaps", [])),
            "citation_precision": citation_report.get("citation_precision"),
            "citation_needs_human_review": citation_report.get("needs_human_review", False),
            "clarification_questions": clarification_questions,
            "repair_tasks": repair_tasks,
            "summary": self._summary(is_complete, missing_tasks, clarification_questions, citation_report),
        }

        state = merge_state(state, {
            "case_verification": verification,
            "clarification_questions": clarification_questions,
            "repair_tasks": repair_tasks,
            "current_agent": "case_verifier",
            "next_agent": "end" if is_complete else "human_review",
            "is_complete": is_complete,
        })
        return add_agent_output(
            state,
            agent_name="case_verifier",
            action="verify_case_analysis",
            result=verification["summary"],
        )

    def _build_clarification_questions(self, evidence_gaps: Dict[str, Any]) -> List[str]:
        questions: List[str] = []
        for gap in evidence_gaps.get("gaps", []):
            if gap.get("severity") != "high":
                continue
            required = "、".join(gap.get("required_evidence", [])[:3])
            questions.append(
                f"关于“{gap.get('claim_type')} - {gap.get('element_name')}”，"
                f"是否可以补充或确认：{required}？"
            )
        return self._dedupe(questions)

    def _build_repair_tasks(
        self,
        missing_tasks: List[Dict[str, Any]],
        evidence_gaps: Dict[str, Any],
        state: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        # 当前 MVP 不自动补造证据；高风险证据缺口转为追问。
        if missing_tasks:
            return missing_tasks

        if not state.get("legal_research_summary") and state.get("claims"):
            return [{
                "task_id": "task_legal_research_repair",
                "task_type": "legal_research",
                "tool_name": "CaseLegalResearchAgent",
                "reason": "请求权已有结果但缺少法律依据整理，补充研究摘要。",
                "priority": 90,
                "depends_on": ["task_claim_analysis"],
                "status": "pending",
            }]

        return []

    def _summary(
        self,
        is_complete: bool,
        missing_tasks: List[Dict[str, Any]],
        clarification_questions: List[str],
        citation_report: Dict[str, Any],
    ) -> str:
        if clarification_questions:
            return f"需要用户补充 {len(clarification_questions)} 个关键问题。"
        if missing_tasks:
            return f"仍有 {len(missing_tasks)} 个计划任务未完成。"
        if citation_report.get("needs_human_review"):
            return f"案件研判完成，但引用需复核：{citation_report.get('summary', '')}"
        if is_complete:
            return "案件研判任务已完成。"
        return "案件研判需要补充执行。"

    def _dedupe(self, items: List[str]) -> List[str]:
        seen = set()
        result = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            result.append(item)
        return result
