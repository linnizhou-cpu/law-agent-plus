#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
引用校验 Agent

校验请求权和构成要件中的法条/案例引用是否能被法律研究结果支撑。
当前版本不依赖 LLM，使用结构化来源和文本匹配；后续可接入更严格的
Citation Eval 或数据库精确校验。
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Tuple

from state.legal_state import add_agent_output, merge_state


class CitationVerifierAgent:
    """引用校验器"""

    TRUSTED_RESEARCH_MODES = {"retrieval", "deep_research"}

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        claims = copy.deepcopy(state.get("claims") or [])
        research = state.get("legal_research_summary") or {}
        source_index = self._build_source_index(research)
        mode = research.get("mode", "none")

        report_items = []
        total = 0
        verified = 0

        for claim in claims:
            claim_verified = 0
            claim_total = 0

            for basis in claim.get("legal_basis", []):
                claim_total += 1
                total += 1
                ok, source = self._verify_text_citation(basis, source_index, mode)
                if ok:
                    verified += 1
                    claim_verified += 1
                report_items.append(self._report_item(
                    claim=claim,
                    citation_title=basis,
                    verified=ok,
                    source=source,
                    mode=mode,
                ))

            for element in claim.get("elements", []):
                for citation in element.get("citations", []):
                    title = citation.get("title") or citation.get("source_id", "")
                    ok, source = self._verify_text_citation(title, source_index, mode)
                    citation["verified"] = ok
                    citation["verification_message"] = self._verification_message(ok, source, mode)

            claim["citation_verified"] = claim_verified
            claim["citation_total"] = claim_total

        unverified_items = [item for item in report_items if not item["verified"]]
        unsupported_claims = [
            {
                "claim_id": claim.get("claim_id", ""),
                "claim_type": claim.get("claim_type", ""),
                "reason": "该请求权的法律依据未被可信检索结果支撑。",
            }
            for claim in claims
            if claim.get("citation_total", 0) > 0 and claim.get("citation_verified", 0) == 0
        ]

        report = {
            "mode": mode,
            "trusted_mode": mode in self.TRUSTED_RESEARCH_MODES,
            "total_citations": total,
            "verified_citations": verified,
            "unverified_citations": len(unverified_items),
            "citation_precision": verified / total if total else 0.0,
            "unverified_items": unverified_items,
            "unsupported_claims": unsupported_claims,
            "needs_human_review": bool(unverified_items) or mode not in self.TRUSTED_RESEARCH_MODES,
            "summary": self._summary(mode, total, verified, len(unverified_items)),
        }

        state = merge_state(state, {
            "claims": claims,
            "citation_report": report,
            "current_agent": "citation_verifier",
            "next_agent": "case_verifier",
        })
        return add_agent_output(
            state,
            agent_name="citation_verifier",
            action="verify_citations",
            result=report["summary"],
        )

    def _build_source_index(self, research: Dict[str, Any]) -> List[Dict[str, Any]]:
        sources: List[Dict[str, Any]] = []
        for key in ("documents", "relevant_provisions", "relevant_cases"):
            for doc in research.get(key, []) or []:
                if not isinstance(doc, dict):
                    continue
                metadata = doc.get("metadata") or {}
                title = (
                    metadata.get("title")
                    or metadata.get("full_citation")
                    or doc.get("node_id")
                    or doc.get("title")
                    or ""
                )
                text = " ".join([
                    str(title),
                    str(doc.get("node_id", "")),
                    str(doc.get("text", "")),
                    str(metadata.get("article_number", "")),
                ])
                sources.append({
                    "title": str(title),
                    "text": text,
                    "doc_type": doc.get("doc_type") or metadata.get("doc_type") or "other",
                    "source": metadata.get("source", "retrieval"),
                    "node_id": doc.get("node_id", ""),
                })

        for basis in research.get("legal_basis", []) or []:
            sources.append({
                "title": str(basis),
                "text": str(basis),
                "doc_type": "provision",
                "source": "legal_basis",
                "node_id": str(basis),
            })

        return sources

    def _verify_text_citation(
        self,
        citation: str,
        sources: List[Dict[str, Any]],
        mode: str,
    ) -> Tuple[bool, Dict[str, Any]]:
        if mode not in self.TRUSTED_RESEARCH_MODES:
            return False, {}

        normalized_citation = self._normalize(citation)
        article_number = self._extract_article_number(citation)

        for source in sources:
            source_text = self._normalize(source.get("text", ""))
            if normalized_citation and normalized_citation in source_text:
                return True, source
            if article_number and article_number in self._extract_all_article_numbers(source.get("text", "")):
                return True, source

        return False, {}

    def _report_item(
        self,
        claim: Dict[str, Any],
        citation_title: str,
        verified: bool,
        source: Dict[str, Any],
        mode: str,
    ) -> Dict[str, Any]:
        return {
            "claim_id": claim.get("claim_id", ""),
            "claim_type": claim.get("claim_type", ""),
            "citation": citation_title,
            "verified": verified,
            "mode": mode,
            "source_title": source.get("title", "") if source else "",
            "message": self._verification_message(verified, source, mode),
        }

    def _verification_message(self, verified: bool, source: Dict[str, Any], mode: str) -> str:
        if verified:
            return f"已由法律研究结果支撑：{source.get('title') or source.get('node_id')}"
        if mode == "template_fallback":
            return "仅来自请求权模板，未经过真实检索校验，需人工复核或补充检索。"
        if mode == "none":
            return "缺少法律研究结果，无法校验引用。"
        return "未在法律研究结果中找到该引用。"

    def _summary(self, mode: str, total: int, verified: int, unverified: int) -> str:
        if total == 0:
            return "未发现需要校验的引用。"
        if mode not in self.TRUSTED_RESEARCH_MODES:
            return f"引用校验处于待复核状态：{unverified}/{total} 个引用未经过可信检索。"
        return f"引用校验完成：{verified}/{total} 个引用通过，{unverified} 个待复核。"

    def _normalize(self, text: str) -> str:
        return re.sub(r"[\s《》：:，,。；;、（）()]", "", str(text))

    def _extract_article_number(self, text: str) -> str:
        match = re.search(r"第?(\d+)条", str(text))
        return match.group(1) if match else ""

    def _extract_all_article_numbers(self, text: str) -> set:
        return set(re.findall(r"第?(\d+)条", str(text)))
