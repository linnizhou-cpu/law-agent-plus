#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件主控规划 Agent

把案情分析从固定 pipeline 升级为可解释的任务计划：
先根据案情、证据和争议焦点决定需要调用哪些工具，再交给执行器动态执行。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from state.legal_state import add_agent_output, merge_state


@dataclass
class CaseTask:
    """案件研判任务"""

    task_id: str
    task_type: str
    tool_name: str
    reason: str
    priority: int = 1
    depends_on: List[str] = field(default_factory=list)
    status: str = "pending"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CasePlannerAgent:
    """
    案件主控规划器

    当前版本用规则生成计划，保持可测试。后续可把 `_plan_tasks` 替换为
    LLM planner，但输出结构保持不变。
    """

    LIMITATION_KEYWORDS = ["时效", "过期", "多久", "最近", "去年", "离职", "辞退", "事故", "逾期"]
    DAMAGES_KEYWORDS = ["赔偿", "补偿", "违约金", "工资", "金额", "付款", "损失", "退款"]
    RESEARCH_KEYWORDS = [
        "法条", "案例", "类案", "依据", "能不能", "是否", "责任", "风险",
        "解除合同", "违法解除", "拖欠工资", "损害赔偿", "工伤认定",
    ]

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        case_file = state.get("case_file") or {}
        text = self._collect_text(state)
        tasks = self._plan_tasks(text, case_file, state.get("require_research", False))

        state = merge_state(state, {
            "case_plan": [task.to_dict() for task in tasks],
            "current_agent": "case_planner",
            "next_agent": "tool_executor",
        })
        return add_agent_output(
            state,
            agent_name="case_planner",
            action="plan_case_tasks",
            result=f"生成任务计划 {len(tasks)} 个",
        )

    def _plan_tasks(self, text: str, case_file: Dict[str, Any], require_research=False) -> List[CaseTask]:
        tasks = [
            CaseTask(
                task_id="task_claim_analysis",
                task_type="claim_analysis",
                tool_name="ClaimElementAgent",
                reason="识别请求权基础并逐项分析构成要件。",
                priority=1,
            )
        ]

        if self._has_any(text, self.RESEARCH_KEYWORDS) or require_research:
            tasks.append(CaseTask(
                task_id="task_legal_research",
                task_type="legal_research",
                tool_name="CaseLegalResearchAgent",
                reason="需要检索或整理法律依据、类案和风险提示。",
                priority=2,
                depends_on=["task_claim_analysis"],
            ))

        if self._has_any(text, self.LIMITATION_KEYWORDS):
            tasks.append(CaseTask(
                task_id="task_limitation_check",
                task_type="limitation_check",
                tool_name="LimitationCalculator",
                reason="案情涉及辞退、事故、逾期或时效表达，需要检查时效风险。",
                priority=3,
                depends_on=["task_claim_analysis"],
            ))

        if self._has_any(text, self.DAMAGES_KEYWORDS):
            tasks.append(CaseTask(
                task_id="task_damages_estimate",
                task_type="damages_estimate",
                tool_name="DamagesCalculator",
                reason="案情包含赔偿、工资、违约金或付款损失，需要估算金额口径。",
                priority=4,
                depends_on=["task_claim_analysis"],
            ))

        tasks.append(CaseTask(
            task_id="task_evidence_gap",
            task_type="evidence_gap",
            tool_name="EvidenceGapAgent",
            reason="基于请求权要件结果识别缺失证据和补证建议。",
            priority=5,
            depends_on=["task_claim_analysis"],
        ))

        return sorted(tasks, key=lambda task: task.priority)

    def _collect_text(self, state: Dict[str, Any]) -> str:
        case_file = state.get("case_file") or {}
        parts = [
            state.get("case_description", ""),
            state.get("query", ""),
            state.get("case_type", ""),
            " ".join(state.get("legal_issues") or []),
            str(case_file.get("title", "")),
            str(case_file.get("case_type", "")),
            " ".join(str(item.get("content", "")) for item in case_file.get("facts", [])),
            " ".join(str(item.get("content_summary", "")) for item in case_file.get("evidence_items", [])),
        ]
        return "\n".join(parts)

    def _has_any(self, text: str, keywords: List[str]) -> bool:
        return any(keyword in text for keyword in keywords)
