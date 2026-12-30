#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件级结构化数据模型

这些模型用于把 Legal RAG 的一次性问答状态升级为可分析、可校验、
可回放的案件状态。模型保持轻量，避免引入运行时依赖，便于 Agent、
工具和评测模块共同复用。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class ElementStatus(str, Enum):
    """构成要件满足状态"""

    SATISFIED = "satisfied"
    PARTIAL = "partial"
    MISSING = "missing"
    DISPUTED = "disputed"
    UNKNOWN = "unknown"


class RiskLevel(str, Enum):
    """风险等级"""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Citation:
    """法条、案例或证据引用"""

    citation_id: str
    source_type: str
    source_id: str
    title: str
    quote: str = ""
    supports: str = ""
    verified: bool = False
    verification_message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceItem:
    """证据条目"""

    evidence_id: str
    name: str
    evidence_type: str
    source: str = "user"
    content_summary: str = ""
    supported_facts: List[str] = field(default_factory=list)
    contradicted_facts: List[str] = field(default_factory=list)
    reliability: float = 0.5
    need_human_review: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LegalElement:
    """请求权构成要件"""

    element_id: str
    name: str
    description: str
    status: ElementStatus = ElementStatus.UNKNOWN
    supporting_evidence: List[str] = field(default_factory=list)
    missing_evidence: List[str] = field(default_factory=list)
    citations: List[Citation] = field(default_factory=list)
    reasoning: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class Claim:
    """案件请求权或主张"""

    claim_id: str
    claim_type: str
    legal_basis: List[str] = field(default_factory=list)
    requested_remedy: str = ""
    amount: Optional[float] = None
    elements: List[LegalElement] = field(default_factory=list)
    evidence_support: str = ""
    risk_level: RiskLevel = RiskLevel.MEDIUM
    conclusion: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["risk_level"] = self.risk_level.value
        data["elements"] = [element.to_dict() for element in self.elements]
        return data


@dataclass
class CaseFile:
    """案件档案"""

    case_id: str
    title: str
    case_type: str = ""
    cause_of_action: List[str] = field(default_factory=list)
    parties: List[Dict[str, Any]] = field(default_factory=list)
    timeline: List[Dict[str, Any]] = field(default_factory=list)
    facts: List[Dict[str, Any]] = field(default_factory=list)
    evidence_items: List[EvidenceItem] = field(default_factory=list)
    claims: List[Claim] = field(default_factory=list)
    legal_issues: List[str] = field(default_factory=list)
    missing_facts: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["evidence_items"] = [item.to_dict() for item in self.evidence_items]
        data["claims"] = [claim.to_dict() for claim in self.claims]
        return data


def normalize_evidence(raw_evidence: List[Any]) -> List[EvidenceItem]:
    """
    将 CaseParserAgent 可能产出的字符串或 dict 证据统一成 EvidenceItem。
    """
    normalized: List[EvidenceItem] = []

    for index, item in enumerate(raw_evidence or [], 1):
        evidence_id = f"ev_{index}"

        if isinstance(item, EvidenceItem):
            normalized.append(item)
            continue

        if isinstance(item, dict):
            normalized.append(EvidenceItem(
                evidence_id=str(item.get("evidence_id") or item.get("id") or evidence_id),
                name=str(item.get("name") or item.get("title") or item.get("type") or f"证据{index}"),
                evidence_type=str(item.get("evidence_type") or item.get("type") or "unknown"),
                source=str(item.get("source") or "user"),
                content_summary=str(item.get("content_summary") or item.get("summary") or item.get("content") or ""),
                supported_facts=list(item.get("supported_facts") or []),
                contradicted_facts=list(item.get("contradicted_facts") or []),
                reliability=float(item.get("reliability", 0.5) or 0.5),
                need_human_review=bool(item.get("need_human_review", False)),
            ))
            continue

        text = str(item)
        normalized.append(EvidenceItem(
            evidence_id=evidence_id,
            name=text[:40] or f"证据{index}",
            evidence_type=_guess_evidence_type(text),
            content_summary=text,
            reliability=0.6,
        ))

    return normalized


def build_case_file(
    case_description: str,
    case_type: str = "",
    case_elements: Optional[Dict[str, Any]] = None,
    legal_issues: Optional[List[str]] = None,
    case_id: str = "case_demo",
) -> CaseFile:
    """
    从案情描述和 CaseParserAgent 的输出构建 CaseFile。
    """
    elements = case_elements or {}
    return CaseFile(
        case_id=case_id,
        title=_build_title(case_description, case_type),
        case_type=case_type,
        cause_of_action=_as_string_list(elements.get("case_causes") or []),
        parties=list(elements.get("parties") or []),
        timeline=list(elements.get("timeline") or []),
        facts=_build_facts(case_description, elements),
        evidence_items=normalize_evidence(elements.get("evidence") or []),
        legal_issues=list(legal_issues or elements.get("disputed_points") or []),
        missing_facts=_as_string_list(elements.get("missing_facts") or []),
    )


def _build_title(case_description: str, case_type: str) -> str:
    prefix = case_type or "案件"
    summary = case_description.strip().replace("\n", " ")[:30]
    return f"{prefix}：{summary}" if summary else prefix


def _build_facts(case_description: str, elements: Dict[str, Any]) -> List[Dict[str, Any]]:
    facts: List[Dict[str, Any]] = []

    for index, event in enumerate(elements.get("key_events") or [], 1):
        facts.append({
            "fact_id": f"fact_{index}",
            "content": event if isinstance(event, str) else str(event),
            "source": "case_elements",
        })

    if not facts and case_description:
        facts.append({
            "fact_id": "fact_1",
            "content": case_description.strip(),
            "source": "case_description",
        })

    return facts


def _as_string_list(values: List[Any]) -> List[str]:
    return [str(value) for value in values if value]


def _guess_evidence_type(text: str) -> str:
    mapping = {
        "合同": "contract",
        "协议": "contract",
        "工资": "payment_record",
        "流水": "payment_record",
        "转账": "payment_record",
        "聊天": "communication",
        "微信": "communication",
        "短信": "communication",
        "考勤": "attendance",
        "社保": "employment",
        "发票": "invoice",
        "照片": "photo",
        "通知": "notice",
        "认定书": "official_document",
    }
    for keyword, evidence_type in mapping.items():
        if keyword in text:
            return evidence_type
    return "unknown"
