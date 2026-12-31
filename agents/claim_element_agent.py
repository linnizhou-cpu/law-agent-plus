#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
请求权与构成要件分析 Agent

第一版采用规则模板 + 证据关键词匹配，不依赖外部 LLM。它的目标是把
案情解析结果进一步升级为可审计的请求权分析结果。
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional

from case_models import (
    CaseFile,
    Citation,
    Claim,
    ElementStatus,
    EvidenceItem,
    LegalElement,
    RiskLevel,
    build_case_file,
)
from state.legal_state import add_agent_output, merge_state


class ClaimElementAnalyzer:
    """请求权与构成要件分析器"""

    def __init__(self, standards_path: Optional[str] = None):
        self.standards_path = standards_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "tools",
            "legal_standards",
            "claim_elements.json",
        )
        self.standards = self._load_standards()
        self.templates = self.standards.get("claim_templates", [])

    def analyze_case(self, case_file: CaseFile) -> List[Claim]:
        """对案件档案进行请求权和构成要件分析"""
        text = self._case_text(case_file)
        selected_templates = self._select_templates(case_file, text)

        claims: List[Claim] = []
        for index, template in enumerate(selected_templates, 1):
            elements = self._analyze_elements(
                claim_index=index,
                template=template,
                case_file=case_file,
                text=text,
            )
            risk_level = self._risk_level(elements)
            claims.append(Claim(
                claim_id=f"claim_{index}",
                claim_type=template.get("claim_type", "未知请求"),
                legal_basis=list(template.get("legal_basis", [])),
                requested_remedy=template.get("requested_remedy", ""),
                elements=elements,
                evidence_support=self._summarize_support(elements),
                risk_level=risk_level,
                conclusion=self._build_conclusion(template.get("claim_type", ""), risk_level, elements),
            ))

        case_file.claims = claims
        return claims

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        LangGraph 风格入口。

        支持 CaseAnalysisState 或普通 dict。输出字段：
        - case_file
        - claims
        """
        case_file = self._state_to_case_file(state)
        claims = self.analyze_case(case_file)

        updates = {
            "case_file": case_file.to_dict(),
            "claims": [claim.to_dict() for claim in claims],
            "next_agent": "evidence_gap",
        }
        state = merge_state(state, updates)
        return add_agent_output(
            state,
            agent_name="claim_element",
            action="analyze_claim_elements",
            result=f"识别请求权 {len(claims)} 个",
        )

    def _load_standards(self) -> Dict[str, Any]:
        with open(self.standards_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _state_to_case_file(self, state: Dict[str, Any]) -> CaseFile:
        existing = state.get("case_file")
        if isinstance(existing, CaseFile):
            return existing
        if isinstance(existing, dict):
            return self._case_file_from_dict(existing)

        return build_case_file(
            case_description=state.get("case_description") or state.get("query") or "",
            case_type=state.get("case_type", ""),
            case_elements=state.get("case_elements") or {},
            legal_issues=state.get("legal_issues") or [],
            case_id=state.get("case_id", "case_demo"),
        )

    def _case_file_from_dict(self, data: Dict[str, Any]) -> CaseFile:
        evidence_items = [
            item if isinstance(item, EvidenceItem) else EvidenceItem(**item)
            for item in data.get("evidence_items", [])
        ]
        return CaseFile(
            case_id=data.get("case_id", "case_demo"),
            title=data.get("title", "案件"),
            case_type=data.get("case_type", ""),
            cause_of_action=list(data.get("cause_of_action", [])),
            parties=list(data.get("parties", [])),
            timeline=list(data.get("timeline", [])),
            facts=list(data.get("facts", [])),
            evidence_items=evidence_items,
            legal_issues=list(data.get("legal_issues", [])),
            missing_facts=list(data.get("missing_facts", [])),
        )

    def _select_templates(self, case_file: CaseFile, text: str) -> List[Dict[str, Any]]:
        scored: List[tuple[int, Dict[str, Any]]] = []
        case_type = case_file.case_type or ""
        causes = " ".join(case_file.cause_of_action)

        domains = {domain for t in self.templates for domain in t.get("domains", [])}
        for template in self.templates:
            if case_type == "其他":
                continue
            if template.get("claim_type") == "工伤认定" and not any(
                k in text for k in ("上下班途中", "通勤", "上班路上", "下班路上")
            ):
                continue
            if case_type in domains and case_type not in template.get("domains", []):
                continue
            trigger_hits = sum(2 for keyword in template.get("trigger_keywords", []) if keyword in text)
            basis_hits = sum(1 for basis in template.get("legal_basis", []) if basis in text)
            element_fact_hits = sum(
                1
                for element in template.get("elements", [])
                for keyword in element.get("fact_keywords", [])
                if keyword in text
            )

            # 只靠领域相同不足以生成请求权，否则劳动争议会误召回工伤等相邻模板。
            if trigger_hits == 0 and basis_hits == 0 and (case_type in domains or element_fact_hits < 2):
                continue

            score = 0
            if any(domain and domain in case_type for domain in template.get("domains", [])):
                score += 3
            if any(domain and domain in causes for domain in template.get("domains", [])):
                score += 2
            score += trigger_hits
            score += basis_hits
            score += min(element_fact_hits, 4)

            if score > 0:
                scored.append((score, template))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [template for _, template in scored[:4]]

    def _analyze_elements(
        self,
        claim_index: int,
        template: Dict[str, Any],
        case_file: CaseFile,
        text: str,
    ) -> List[LegalElement]:
        elements: List[LegalElement] = []

        for index, item in enumerate(template.get("elements", []), 1):
            evidence_hits = self._match_evidence(case_file.evidence_items, item.get("evidence_keywords", []))
            fact_hits = self._match_keywords(text, item.get("fact_keywords", []))

            if evidence_hits:
                status = ElementStatus.SATISFIED
                reasoning = f"已有证据支持：{', '.join(e.name for e in evidence_hits[:3])}"
                missing_evidence: List[str] = []
            elif fact_hits:
                status = ElementStatus.PARTIAL
                reasoning = f"案情描述出现相关事实线索：{', '.join(fact_hits[:4])}，但仍需证据固定。"
                missing_evidence = list(item.get("evidence_keywords", []))[:4]
            else:
                status = ElementStatus.MISSING
                reasoning = "当前案情和证据未能覆盖该构成要件。"
                missing_evidence = list(item.get("evidence_keywords", []))[:4]

            citations = [
                Citation(
                    citation_id=f"cite_{claim_index}_{index}_{basis_index}",
                    source_type="statute",
                    source_id=basis,
                    title=basis,
                    supports=item.get("name", ""),
                    verified=False,
                    verification_message="待 CitationVerifier 结合检索结果校验",
                )
                for basis_index, basis in enumerate(template.get("legal_basis", []), 1)
            ]

            elements.append(LegalElement(
                element_id=f"element_{claim_index}_{index}",
                name=item.get("name", f"要件{index}"),
                description=item.get("description", ""),
                status=status,
                supporting_evidence=[e.evidence_id for e in evidence_hits],
                missing_evidence=missing_evidence,
                citations=citations,
                reasoning=reasoning,
            ))

        return elements

    def _match_evidence(
        self,
        evidence_items: Iterable[EvidenceItem],
        keywords: Iterable[str],
    ) -> List[EvidenceItem]:
        hits: List[EvidenceItem] = []
        for evidence in evidence_items:
            if re.match(r"^(没有|未提供|缺少|无|待补|暂无)", evidence.name):
                continue
            haystack = f"{evidence.name} {evidence.evidence_type} {evidence.content_summary}"
            if any(keyword and keyword in haystack for keyword in keywords):
                hits.append(evidence)
        return hits

    def _match_keywords(self, text: str, keywords: Iterable[str]) -> List[str]:
        return [keyword for keyword in keywords if keyword and keyword in text]

    def _case_text(self, case_file: CaseFile) -> str:
        parts = [
            case_file.title,
            case_file.case_type,
            " ".join(case_file.cause_of_action),
            " ".join(case_file.legal_issues),
            " ".join(str(fact.get("content", "")) for fact in case_file.facts),
            " ".join(evidence.content_summary for evidence in case_file.evidence_items),
        ]
        parts.extend(str(item) for item in case_file.timeline)
        parts.extend(str(item) for item in case_file.parties)
        return "\n".join(parts)

    def _risk_level(self, elements: List[LegalElement]) -> RiskLevel:
        if not elements:
            return RiskLevel.HIGH

        missing = sum(1 for item in elements if item.status == ElementStatus.MISSING)
        partial = sum(1 for item in elements if item.status == ElementStatus.PARTIAL)

        if missing >= 2:
            return RiskLevel.HIGH
        if missing == 1 or partial >= 2:
            return RiskLevel.MEDIUM
        if partial == 1:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    def _summarize_support(self, elements: List[LegalElement]) -> str:
        satisfied = sum(1 for item in elements if item.status == ElementStatus.SATISFIED)
        partial = sum(1 for item in elements if item.status == ElementStatus.PARTIAL)
        missing = sum(1 for item in elements if item.status == ElementStatus.MISSING)
        return f"满足 {satisfied} 项，部分满足 {partial} 项，缺失 {missing} 项。"

    def _build_conclusion(
        self,
        claim_type: str,
        risk_level: RiskLevel,
        elements: List[LegalElement],
    ) -> str:
        missing_names = [item.name for item in elements if item.status == ElementStatus.MISSING]
        partial_names = [item.name for item in elements if item.status == ElementStatus.PARTIAL]

        if risk_level == RiskLevel.LOW:
            return f"{claim_type} 的基础要件支持较充分，可进入法条和类案研究。"
        if missing_names:
            return f"{claim_type} 可以初步分析，但需优先补充：{', '.join(missing_names)}。"
        if partial_names:
            return f"{claim_type} 具备事实线索，但需固定证据：{', '.join(partial_names)}。"
        return f"{claim_type} 需结合进一步证据和人工复核判断。"


class ClaimElementAgent(ClaimElementAnalyzer):
    """兼容 Agent 命名的薄封装"""

    pass
