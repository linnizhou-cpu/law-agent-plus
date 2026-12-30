#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件任务执行 Agent

根据 CasePlannerAgent 生成的任务计划动态调用工具。这个模块是让项目
从固定 pipeline 走向 agentic workflow 的关键：任务由计划驱动，而不是
写死在流程里。
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from agents.claim_element_agent import ClaimElementAgent
from agents.evidence_gap_agent import EvidenceGapAgent
from agents.case_legal_research_agent import CaseLegalResearchAgent
from case_models import EvidenceItem
from state.legal_state import add_agent_output, merge_state
from tools.damages_calculator import DamagesCalculator
from tools.limitation_calculator import LimitationCalculator


class CaseToolExecutorAgent:
    """案件任务执行器"""

    def __init__(
        self,
        legal_research_agent: Optional[CaseLegalResearchAgent] = None,
        retrieval_agent: Optional[Any] = None,
        research_coordinator: Optional[Any] = None,
    ):
        self.claim_agent = ClaimElementAgent()
        self.evidence_gap_agent = EvidenceGapAgent()
        self.legal_research_agent = legal_research_agent or CaseLegalResearchAgent(
            retrieval_agent=retrieval_agent,
            research_coordinator=research_coordinator,
        )
        self.limitation_calculator = LimitationCalculator()
        self.damages_calculator = DamagesCalculator()

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        plan = list(state.get("case_plan") or [])
        completed = set(state.get("completed_tasks") or [])
        task_results = dict(state.get("task_results") or {})

        executed_now: List[str] = []
        for task in sorted(plan, key=lambda item: item.get("priority", 99)):
            task_id = task.get("task_id")
            if not task_id or task_id in completed:
                continue
            if not self._dependencies_met(task, completed):
                continue

            result = self._execute_task(task, state)
            task_results[task_id] = result
            completed.add(task_id)
            executed_now.append(task_id)

            if task.get("task_type") == "claim_analysis":
                state = merge_state(state, {
                    "claims": result.get("claims", []),
                    "case_file": result.get("case_file", state.get("case_file")),
                })
            elif task.get("task_type") == "evidence_gap":
                state = merge_state(state, {
                    "evidence_gaps": result.get("evidence_gaps", {}),
                    "recommendations": result.get("recommendations", []),
                })
            elif task.get("task_type") == "limitation_check":
                state = merge_state(state, {"limitation_analysis": result})
            elif task.get("task_type") == "damages_estimate":
                state = merge_state(state, {"damages_analysis": result})
            elif task.get("task_type") == "legal_research":
                state = merge_state(state, {"legal_research_summary": result})

        updated_plan = [
            {**task, "status": "completed" if task.get("task_id") in completed else task.get("status", "pending")}
            for task in plan
        ]

        state = merge_state(state, {
            "case_plan": updated_plan,
            "task_results": task_results,
            "completed_tasks": list(completed),
            "current_agent": "tool_executor",
            "next_agent": "case_verifier",
        })
        return add_agent_output(
            state,
            agent_name="tool_executor",
            action="execute_case_plan",
            result=f"本轮执行任务 {len(executed_now)} 个: {', '.join(executed_now) if executed_now else '无'}",
        )

    def _dependencies_met(self, task: Dict[str, Any], completed: set) -> bool:
        return all(dep in completed for dep in task.get("depends_on", []))

    def _execute_task(self, task: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        task_type = task.get("task_type")
        if task_type == "claim_analysis":
            return self._execute_claim_analysis(state)
        if task_type == "evidence_gap":
            return self._execute_evidence_gap(state)
        if task_type == "limitation_check":
            return self._execute_limitation_check(state)
        if task_type == "damages_estimate":
            return self._execute_damages_estimate(state)
        if task_type == "legal_research":
            return self._execute_legal_research(state)
        return {
            "success": False,
            "message": f"未知任务类型: {task_type}",
        }

    def _execute_claim_analysis(self, state: Dict[str, Any]) -> Dict[str, Any]:
        intermediate = self.claim_agent.run(state)
        return {
            "success": True,
            "claims": intermediate.get("claims", []),
            "case_file": intermediate.get("case_file", state.get("case_file")),
        }

    def _execute_evidence_gap(self, state: Dict[str, Any]) -> Dict[str, Any]:
        intermediate = self.evidence_gap_agent.run(state)
        return {
            "success": True,
            "evidence_gaps": intermediate.get("evidence_gaps", {}),
            "recommendations": intermediate.get("recommendations", []),
        }

    def _execute_limitation_check(self, state: Dict[str, Any]) -> Dict[str, Any]:
        case_type = state.get("case_type") or (state.get("case_file") or {}).get("case_type") or "普通民事纠纷"
        damage_date = self._extract_date(state)
        result = self.limitation_calculator.calculate(
            case_type=case_type,
            damage_date=damage_date,
        )
        return {
            "success": True,
            "case_type": result.case_type,
            "limitation_years": result.limitation_years,
            "deadline_date": result.deadline_date.isoformat() if result.deadline_date else None,
            "status": result.status.value,
            "confidence": result.confidence,
            "legal_basis": result.legal_basis,
            "trace": result.calculation_trace,
            "disclaimers": result.disclaimers,
        }

    def _execute_damages_estimate(self, state: Dict[str, Any]) -> Dict[str, Any]:
        text = self._collect_text(state)
        case_type = state.get("case_type", "")
        amount = self._extract_amount(text)

        if "劳动" in case_type or "工资" in text or "辞退" in text:
            result = self.damages_calculator.calculate_labor_dispute(
                work_years=self._extract_work_years(text) or 1,
                average_monthly_wage=amount or 8000,
                dispute_type="illegal_termination" if "辞退" in text or "解除" in text else "economic_compensation",
            )
        elif "合同" in case_type or "违约" in text or "付款" in text:
            result = self.damages_calculator.calculate_contract_breach(
                contract_amount=amount or 100000,
                breach_type="liquidated_damages" if "违约金" in text else "actual_loss",
                actual_loss=amount,
            )
        else:
            return {
                "success": False,
                "message": "当前信息不足以选择赔偿估算模型。",
            }

        return {
            "success": True,
            "damage_type": result.damage_type,
            "total_amount": result.total_amount,
            "items": [item.to_dict() for item in result.items],
            "confidence": result.confidence,
            "trace": result.calculation_trace,
            "disclaimers": result.disclaimers,
        }

    def _execute_legal_research(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return self.legal_research_agent.run(state)

    def _collect_text(self, state: Dict[str, Any]) -> str:
        case_file = state.get("case_file") or {}
        parts = [
            state.get("query", ""),
            state.get("case_description", ""),
            state.get("case_type", ""),
            " ".join(state.get("legal_issues") or []),
            str(case_file.get("title", "")),
            " ".join(str(item.get("content", "")) for item in case_file.get("facts", [])),
            " ".join(str(item.get("content_summary", "")) for item in case_file.get("evidence_items", [])),
        ]
        return "\n".join(parts)

    def _extract_date(self, state: Dict[str, Any]) -> Optional[str]:
        text = self._collect_text(state)
        match = re.search(r"(20\d{2})[-年/.](\d{1,2})[-月/.](\d{1,2})", text)
        if not match:
            return None
        year, month, day = match.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"

    def _extract_amount(self, text: str) -> Optional[float]:
        wan_match = re.search(r"(\d+(?:\.\d+)?)\s*万", text)
        if wan_match:
            return float(wan_match.group(1)) * 10000
        yuan_match = re.search(r"(\d+(?:\.\d+)?)\s*元", text)
        if yuan_match:
            return float(yuan_match.group(1))
        return None

    def _extract_work_years(self, text: str) -> Optional[float]:
        mapping = {"一年": 1, "两年": 2, "二年": 2, "三年": 3, "四年": 4, "五年": 5}
        for keyword, years in mapping.items():
            if keyword in text:
                return float(years)
        match = re.search(r"工作\s*(\d+(?:\.\d+)?)\s*年", text)
        if match:
            return float(match.group(1))
        return None
