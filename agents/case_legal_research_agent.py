#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件法律研究 Agent

为 AgenticCaseGraph 提供 Legal Research 任务执行能力。它是一个适配层：
- 如果注入了 ResearchCoordinator，可执行 DeepResearch；
- 如果注入了 RetrievalAgent/检索器，可执行真实 GraphRAG/Hybrid 检索；
- 如果当前环境没有数据库或 LLM，则回退到请求权模板中的法律依据整理。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


class CaseLegalResearchAgent:
    """案件法律研究适配器"""

    def __init__(
        self,
        retrieval_agent: Optional[Any] = None,
        research_coordinator: Optional[Any] = None,
        default_top_k: int = 8,
    ):
        self.retrieval_agent = retrieval_agent
        self.research_coordinator = research_coordinator
        self.default_top_k = default_top_k

    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        query = self._build_research_query(state)

        if self.research_coordinator is not None:
            result = self._run_deep_research(query, state)
            if result.get("success"):
                return result

        if self.retrieval_agent is not None:
            result = self._run_retrieval(query, state)
            if result.get("success"):
                return result

        return self._run_template_fallback(query, state)

    def _run_deep_research(self, query: str, state: Dict[str, Any]) -> Dict[str, Any]:
        try:
            session = self.research_coordinator.run(
                query=query,
                hop_count=2,
                query_analysis={
                    "category": "case_analysis",
                    "complexity": 0.8,
                    "reasoning_required": True,
                    "case_type": state.get("case_type", ""),
                },
            )
            knowledge = session.final_knowledge
            return {
                "success": True,
                "mode": "deep_research",
                "query": query,
                "research_cycles": session.total_cycles,
                "coverage_score": (
                    session.coverage_history[-1].coverage_score
                    if session.coverage_history else None
                ),
                "documents": knowledge.all_documents[:20] if knowledge else [],
                "legal_basis": self._dedupe(
                    [item.get("title", "") or item.get("node_id", "") for item in (knowledge.provisions if knowledge else [])]
                ),
                "relevant_provisions": knowledge.provisions[:10] if knowledge else [],
                "relevant_cases": knowledge.cases[:5] if knowledge else [],
                "reasoning_path": knowledge.reasoning_chain if knowledge else [],
                "message": "已通过 DeepResearch 完成案件法律研究。",
            }
        except Exception as exc:
            return {
                "success": False,
                "mode": "deep_research",
                "query": query,
                "message": f"DeepResearch 不可用，降级处理: {exc}",
            }

    def _run_retrieval(self, query: str, state: Dict[str, Any]) -> Dict[str, Any]:
        try:
            documents = self._call_retrieval_agent(query)
            return {
                "success": True,
                "mode": "retrieval",
                "query": query,
                "documents": documents,
                "legal_basis": self._extract_legal_basis_from_documents(documents),
                "relevant_provisions": [doc for doc in documents if doc.get("doc_type") == "provision"],
                "relevant_cases": [doc for doc in documents if doc.get("doc_type") == "case"],
                "reasoning_path": self._build_reasoning_path(state, documents),
                "message": "已通过注入的 RetrievalAgent 完成案件法律研究。",
            }
        except Exception as exc:
            return {
                "success": False,
                "mode": "retrieval",
                "query": query,
                "message": f"RetrievalAgent 不可用，降级处理: {exc}",
            }

    def _run_template_fallback(self, query: str, state: Dict[str, Any]) -> Dict[str, Any]:
        claims = state.get("claims") or []
        legal_basis: List[str] = []
        for claim in claims:
            legal_basis.extend(claim.get("legal_basis", []))

        documents = [
            {
                "text": f"{basis} 是“{claim.get('claim_type', '请求权')}”的模板法律依据，需后续结合检索结果校验。",
                "doc_type": "provision",
                "score": 0.5,
                "node_id": basis,
                "metadata": {
                    "source": "claim_template",
                    "claim_type": claim.get("claim_type", ""),
                    "title": basis,
                },
            }
            for claim in claims
            for basis in claim.get("legal_basis", [])
        ]

        return {
            "success": True,
            "mode": "template_fallback",
            "query": query,
            "documents": documents,
            "legal_basis": self._dedupe(legal_basis),
            "relevant_provisions": documents,
            "relevant_cases": [],
            "reasoning_path": self._build_reasoning_path(state, documents),
            "message": "当前未注入检索服务，已根据请求权模板整理法律依据，后续需 CitationVerifier 校验。",
        }

    def _call_retrieval_agent(self, query: str) -> List[Dict[str, Any]]:
        agent = self.retrieval_agent

        if callable(agent):
            result = agent(query)
            return self._normalize_retrieval_result(result)

        if hasattr(agent, "search_hybrid"):
            return self._normalize_retrieval_result(agent.search_hybrid(query, top_k=self.default_top_k))

        if hasattr(agent, "run"):
            state = {
                "query": query,
                "query_analysis": {
                    "recommended_strategy": "hybrid",
                    "top_k": self.default_top_k,
                    "complexity": 0.8,
                },
                "documents": None,
                "agent_outputs": [],
            }
            result_state = agent.run(state)
            return self._normalize_retrieval_result(result_state.get("documents", []))

        raise ValueError("不支持的 retrieval_agent 类型")

    def _normalize_retrieval_result(self, result: Any) -> List[Dict[str, Any]]:
        if isinstance(result, dict):
            if "documents" in result:
                result = result["documents"]
            else:
                result = [result]

        documents = []
        for item in result or []:
            if isinstance(item, dict):
                documents.append(item)
                continue
            documents.append({
                "text": getattr(item, "page_content", str(item)),
                "doc_type": getattr(item, "metadata", {}).get("doc_type", "other") if hasattr(item, "metadata") else "other",
                "score": getattr(item, "score", 0.0),
                "node_id": getattr(item, "metadata", {}).get("node_id", "") if hasattr(item, "metadata") else "",
                "metadata": getattr(item, "metadata", {}) if hasattr(item, "metadata") else {},
            })
        return documents

    def _build_research_query(self, state: Dict[str, Any]) -> str:
        claims = state.get("claims") or []
        claim_types = "、".join(claim.get("claim_type", "") for claim in claims if claim.get("claim_type"))
        legal_issues = "、".join(state.get("legal_issues") or [])
        case_file = state.get("case_file") or {}
        facts = "；".join(str(item.get("content", "")) for item in case_file.get("facts", [])[:6])

        return (
            f"案件类型：{state.get('case_type', '') or case_file.get('case_type', '')}\n"
            f"争议焦点：{legal_issues}\n"
            f"请求权：{claim_types}\n"
            f"关键事实：{facts}\n"
            "请检索相关法条、类案和裁判规则，并说明其对请求权构成要件的支持关系。"
        )

    def _extract_legal_basis_from_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        basis = []
        for doc in documents:
            metadata = doc.get("metadata") or {}
            title = metadata.get("title") or metadata.get("full_citation") or doc.get("node_id")
            article_number = metadata.get("article_number") or doc.get("article_number")
            if title:
                basis.append(str(title))
            elif article_number:
                basis.append(f"第{article_number}条")
        return self._dedupe(basis)

    def _build_reasoning_path(self, state: Dict[str, Any], documents: List[Dict[str, Any]]) -> List[str]:
        claims = [claim.get("claim_type", "") for claim in state.get("claims", []) if claim.get("claim_type")]
        return [
            "从案件事实和争议焦点识别请求权",
            f"围绕请求权检索法律依据：{'、'.join(claims) if claims else '暂无请求权'}",
            f"归并检索材料 {len(documents)} 条，供后续引用校验和报告生成使用",
        ]

    def _dedupe(self, items: List[str]) -> List[str]:
        seen = set()
        result = []
        for item in items:
            if not item or item in seen:
                continue
            seen.add(item)
            result.append(item)
        return result
