#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
证据缺口分析 Agent

根据请求权构成要件的满足状态，输出缺失证据、风险原因和补证建议。
第一版与 ClaimElementAnalyzer 配套使用，可独立测试。
"""

from __future__ import annotations

from typing import Any, Dict, List

from case_models import Claim, ElementStatus, EvidenceItem, LegalElement
from state.legal_state import add_agent_output, merge_state


class EvidenceGapAnalyzer:
    """证据缺口分析器"""

    def analyze(
        self,
        claims: List[Claim],
        evidence_items: List[EvidenceItem] | None = None,
    ) -> Dict[str, Any]:
        evidence_items = evidence_items or []
        gaps: List[Dict[str, Any]] = []
        recommendations: List[str] = []

        for claim in claims:
            for element in claim.elements:
                if element.status == ElementStatus.SATISFIED:
                    continue

                required = element.missing_evidence or ["可证明该要件的直接证据"]
                severity = self._severity(element)
                gap = {
                    "claim_id": claim.claim_id,
                    "claim_type": claim.claim_type,
                    "element_id": element.element_id,
                    "element_name": element.name,
                    "status": element.status.value,
                    "required_evidence": required,
                    "current_supporting_evidence": element.supporting_evidence,
                    "risk": self._risk_message(element),
                    "severity": severity,
                }
                gaps.append(gap)
                recommendations.append(self._recommendation(claim.claim_type, element.name, required))

        conflicts = self._find_conflicts(evidence_items)
        weak_evidence = self._find_weak_evidence(evidence_items)

        return {
            "gaps": gaps,
            "conflicts": conflicts,
            "weak_evidence": weak_evidence,
            "recommendations": self._dedupe(recommendations),
            "summary": self._summary(gaps, conflicts, weak_evidence),
        }

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        claims = [self._claim_from_dict(item) for item in state.get("claims", [])]
        case_file = state.get("case_file") or {}
        evidence_items = [
            EvidenceItem(**item)
            for item in case_file.get("evidence_items", [])
            if isinstance(item, dict)
        ]

        result = self.analyze(claims, evidence_items)
        state = merge_state(state, {
            "evidence_gaps": result,
            "recommendations": result.get("recommendations", []),
            "next_agent": "legal_research",
        })
        return add_agent_output(
            state,
            agent_name="evidence_gap",
            action="analyze_evidence_gaps",
            result=f"发现证据缺口 {len(result.get('gaps', []))} 个",
        )

    def _claim_from_dict(self, data: Dict[str, Any]) -> Claim:
        elements = []
        for raw in data.get("elements", []):
            status = raw.get("status", ElementStatus.UNKNOWN.value)
            elements.append(LegalElement(
                element_id=raw.get("element_id", ""),
                name=raw.get("name", ""),
                description=raw.get("description", ""),
                status=ElementStatus(status),
                supporting_evidence=list(raw.get("supporting_evidence", [])),
                missing_evidence=list(raw.get("missing_evidence", [])),
                reasoning=raw.get("reasoning", ""),
            ))

        return Claim(
            claim_id=data.get("claim_id", ""),
            claim_type=data.get("claim_type", ""),
            legal_basis=list(data.get("legal_basis", [])),
            requested_remedy=data.get("requested_remedy", ""),
            elements=elements,
            evidence_support=data.get("evidence_support", ""),
            conclusion=data.get("conclusion", ""),
        )

    def _severity(self, element: LegalElement) -> str:
        if element.status == ElementStatus.MISSING:
            return "high"
        if element.status == ElementStatus.PARTIAL:
            return "medium"
        if element.status == ElementStatus.DISPUTED:
            return "high"
        return "low"

    def _risk_message(self, element: LegalElement) -> str:
        if element.status == ElementStatus.MISSING:
            return "关键构成要件缺少事实或证据支撑，直接影响该请求能否成立。"
        if element.status == ElementStatus.PARTIAL:
            return "已有事实线索但证据不足，需要补强后再形成较确定结论。"
        if element.status == ElementStatus.DISPUTED:
            return "该要件存在争议，需要核对相反证据或对方抗辩。"
        return "风险较低。"

    def _recommendation(self, claim_type: str, element_name: str, required: List[str]) -> str:
        return (
            f"针对“{claim_type} - {element_name}”，建议补充："
            f"{'、'.join(required[:4])}。"
        )

    def _find_conflicts(self, evidence_items: List[EvidenceItem]) -> List[Dict[str, Any]]:
        conflicts = []
        for item in evidence_items:
            if item.contradicted_facts:
                conflicts.append({
                    "evidence_id": item.evidence_id,
                    "name": item.name,
                    "contradicted_facts": item.contradicted_facts,
                    "risk": "该证据与部分事实存在冲突，需人工复核。",
                })
        return conflicts

    def _find_weak_evidence(self, evidence_items: List[EvidenceItem]) -> List[Dict[str, Any]]:
        weak = []
        for item in evidence_items:
            if item.reliability < 0.5 or item.need_human_review:
                weak.append({
                    "evidence_id": item.evidence_id,
                    "name": item.name,
                    "reliability": item.reliability,
                    "risk": "证据可信度偏低或需要人工复核。",
                })
        return weak

    def _summary(
        self,
        gaps: List[Dict[str, Any]],
        conflicts: List[Dict[str, Any]],
        weak_evidence: List[Dict[str, Any]],
    ) -> str:
        high = sum(1 for item in gaps if item.get("severity") == "high")
        medium = sum(1 for item in gaps if item.get("severity") == "medium")
        return (
            f"共发现证据缺口 {len(gaps)} 个，其中高风险 {high} 个、中风险 {medium} 个；"
            f"冲突证据 {len(conflicts)} 个，弱证据 {len(weak_evidence)} 个。"
        )

    def _dedupe(self, items: List[str]) -> List[str]:
        seen = set()
        result = []
        for item in items:
            if item in seen:
                continue
            seen.add(item)
            result.append(item)
        return result


class EvidenceGapAgent(EvidenceGapAnalyzer):
    """兼容 Agent 命名的薄封装"""

    pass
