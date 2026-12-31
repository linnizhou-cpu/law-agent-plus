"""Resolve named statutory references against independent retrieval records."""
from __future__ import annotations

import copy
import re
import unicodedata
from datetime import date

from agents.statute_reader import article_number
from state.legal_state import add_agent_output, merge_state


def compact(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(value or "")))


def citation_key(value):
    # Full match prevents accepting a different act, a suffix article or a paragraph
    # when the index only contains an article-level locator.
    text = compact(value)
    if text.startswith("《") != ("》" in text):
        return None
    match = re.fullmatch(r"《?([^《》第\d]+)》?第([零一二三四五六七八九十百千0-9]+)条", text)
    if match and (number := article_number(match[2])):
        return match[1].removeprefix("中华人民共和国"), number
    return None


def in_force(metadata, as_of):
    """Half-open interval. Missing validity data must not pass an as-of check."""
    if not as_of:
        return True
    try:
        start = date.fromisoformat(metadata["effective_from"])
        end = date.fromisoformat(metadata.get("effective_to") or "9999-12-31")
        return start <= date.fromisoformat(as_of) < end
    except (KeyError, ValueError, TypeError):
        return False


class CitationVerifierAgent:
    TRUSTED_RESEARCH_MODES = {"retrieval", "deep_research"}

    def _build_source_index(self, research):
        # Never accept the generated legal_basis list or references embedded in cases.
        sources = {}
        for group in ("documents", "relevant_provisions"):
            for doc in research.get(group) or []:
                if not isinstance(doc, dict):
                    continue
                meta = doc.get("metadata") or {}
                if doc.get("doc_type", meta.get("doc_type")) != "provision":
                    continue
                title = meta.get("full_citation") or meta.get("title") or doc.get("title") or doc.get("node_id")
                key = citation_key(title)
                if not key or not compact(doc.get("text")) or meta.get("source") == "claim_template":
                    continue
                if meta.get("article_number") is not None and str(meta["article_number"]) != str(key[1]):
                    continue
                if meta.get("law") and compact(meta["law"]).removeprefix("中华人民共和国") != key[0]:
                    continue
                row = {"title": title, "text": doc["text"], "metadata": meta,
                       "id": doc.get("node_id") or title}
                sources.setdefault(key, {})[(row["id"], row["text"], meta.get("effective_from"))] = row
        return sources

    def run(self, state):
        claims = copy.deepcopy(state.get("claims") or [])
        research = state.get("legal_research_summary") or {}
        mode = research.get("mode", "none")
        trusted = mode in self.TRUSTED_RESEARCH_MODES
        sources = self._build_source_index(research)
        as_of = state.get("as_of")
        items, unsupported = [], []

        def check(title, quote=""):
            key = citation_key(title)
            rows = list(sources.get(key, {}).values())
            candidates = [row for row in rows if in_force(row["metadata"], as_of)]
            row = None
            if not trusted:
                reason = "缺少独立检索结果，模板不能自证。"
            elif not key:
                reason = "需核对完整法名、条号及引用层级。"
            elif not rows and any(h["requested"] == title for h in research.get("history", [])):
                reason = "指定日期未匹配该版本，请另查历史条文与过渡规则。"
            elif not rows:
                reason = "检索结果中没有同一法律的对应条文。"
            elif not candidates:
                reason = "日期超出版本区间或缺少效力信息。"
            elif len(candidates) != 1:
                reason = "匹配到多个版本，请核对来源。"
            elif quote and (candidates[0]["metadata"].get("kind") != "original"
                            or not compact(quote) or compact(quote) not in compact(candidates[0]["text"])):
                reason = "无对应原文或引文不一致。"
            else:
                row = candidates[0]
                reason = "引文片段与原文一致。" if quote else "法名与条号匹配，仍需核对原文与适用条件。"
            return {"citation": title, "verified": bool(row), "message": reason,
                    "source_title": row["title"] if row else "", "source_id": row["id"] if row else "",
                    "quote_checked": bool(row and quote)}

        for claim in claims:
            checked = {}
            for title in claim.get("legal_basis") or []:
                checked[title, ""] = check(title)
            for element in claim.get("elements") or []:
                for citation in element.get("citations") or []:
                    title = citation.get("title") or citation.get("source_id", "")
                    quote = citation.get("quote") or citation.get("excerpt") or ""
                    item = checked.setdefault((title, quote), check(title, quote))
                    citation.update(verified=item["verified"], verification_message=item["message"])
            rows = list(checked.values())
            n = sum(row["verified"] for row in rows)
            claim.update(citation_total=len(rows), citation_verified=n)
            identity = {k: claim.get(k, "") for k in ("claim_id", "claim_type")}
            items.extend({**identity, **row} for row in rows)
            if not n:
                unsupported.append({**identity, "reason": "该请求缺少匹配依据。"})

        for ref in state.get("references") or []:
            items.append({"claim_id": "input", "claim_type": "手动核验",
                          **check(ref["title"], ref.get("quote", ""))})
        failed = [row for row in items if not row["verified"]]
        total = len(items)
        verified = total - len(failed)
        report = {
            "mode": mode, "trusted_mode": trusted, "as_of": as_of,
            "total_citations": total, "verified_citations": verified,
            "unverified_citations": len(failed), "citation_precision": verified / total if total else 0.0,
            "items": items, "unverified_items": failed, "unsupported_claims": unsupported,
            "needs_human_review": bool(failed or unsupported or not total or not trusted or not as_of
                                       or any(not row["quote_checked"] for row in items)),
            "summary": f"匹配 {verified}/{total} 条引用。匹配数量不代表法律正确率。",
        }
        state = merge_state(state, {"claims": claims, "citation_report": report,
                                    "current_agent": "citation_verifier", "next_agent": "case_verifier"})
        return add_agent_output(state, agent_name="citation_verifier",
                                action="verify_citations", result=report["summary"])
