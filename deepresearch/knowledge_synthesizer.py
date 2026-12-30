#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
知识合成器

整合多个 Sub-Agent 检索结果，消除冗余，构建推理链。
参考 Qwen-Agent 超长文档 RAG 方案（parallel_doc_qa.py）的聚合策略。

作者: Anthony
日期: 2026-04
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .prompts.synthesis_prompts import (
    SYNTHESIS_SYSTEM_PROMPT,
    KNOWLEDGE_SYNTHESIS_PROMPT,
    REASONING_CHAIN_PROMPT,
)
from .sub_agent_runner import ResearchResult

logger = logging.getLogger(__name__)


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class SynthesizedKnowledge:
    """合成后的结构化知识"""
    provisions: List[Dict[str, Any]] = field(default_factory=list)  # 法条列表（去重+排序）
    cases: List[Dict[str, Any]] = field(default_factory=list)        # 案例列表
    key_concepts: List[str] = field(default_factory=list)            # 关键法律概念
    legal_principles: List[str] = field(default_factory=list)        # 法律原则
    contradictions: List[str] = field(default_factory=list)          # 发现的矛盾/冲突
    reasoning_chain: List[str] = field(default_factory=list)         # 推理链步骤
    reasoning_outline: List[str] = field(default_factory=list)       # 推理链大纲
    all_documents: List[Dict[str, Any]] = field(default_factory=list)  # 所有文档（原始）
    synthesis_metadata: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 知识合成器实现
# =============================================================================

class KnowledgeSynthesizer:
    """
    多源法律知识合成器

    参考 Qwen-Agent 超长文档 RAG 的聚合策略：
    - 法条：按编章条顺序排列，去除重复
    - 案例：按相关度 + 时间排序
    - 推理链：构建多步法律逻辑链

    主要功能：
    1. 合并多个子任务的检索结果
    2. 消除重复文档（基于文本相似度）
    3. 调用 LLM 构建结构化推理链
    4. 输出 SynthesizedKnowledge 供生成agent使用
    """

    def __init__(
        self,
        llm_client: OpenAI,
        llm_model: str = "qwen-plus",
        dedup_threshold: float = 0.9,  # 文本重复度阈值（简化实现：精确匹配前N字符）
    ) -> None:
        """
        初始化知识合成器

        Args:
            llm_client: OpenAI兼容客户端
            llm_model: 使用的LLM模型
            dedup_threshold: 去重阈值
        """
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.dedup_threshold = dedup_threshold

    def synthesize(
        self,
        results: List[ResearchResult],
        original_query: str,
    ) -> SynthesizedKnowledge:
        """
        合并多源检索结果并构建推理链

        Args:
            results: 各子任务的检索结果
            original_query: 原始用户查询

        Returns:
            SynthesizedKnowledge 合成后的结构化知识
        """
        logger.info("KnowledgeSynthesizer: 开始合成 %d 个子任务结果", len(results))

        # 步骤1: 合并并去重所有文档
        all_docs = self._merge_and_dedup(results)

        # 步骤2: 分类（法条 vs 案例 vs 其他）
        provisions = [d for d in all_docs if d.get("doc_type") == "provision"]
        cases = [d for d in all_docs if d.get("doc_type") == "case"]

        # 步骤3: 调用LLM进行结构化合成
        try:
            synthesis_data = self._call_llm_synthesize(results, original_query)
        except Exception as exc:
            logger.warning("LLM合成失败，使用基础合成: %s", exc)
            synthesis_data = {}

        # 步骤4: 构建推理链
        try:
            reasoning_data = self._call_llm_reasoning_chain(synthesis_data, original_query)
        except Exception as exc:
            logger.warning("推理链构建失败，使用空推理链: %s", exc)
            reasoning_data = {}

        knowledge = SynthesizedKnowledge(
            provisions=synthesis_data.get("provisions", provisions),
            cases=synthesis_data.get("cases", cases),
            key_concepts=synthesis_data.get("key_concepts", []),
            legal_principles=synthesis_data.get("legal_principles", []),
            contradictions=synthesis_data.get("contradictions", []),
            reasoning_chain=[
                step.get("conclusion", str(step))
                for step in reasoning_data.get("reasoning_steps", [])
            ],
            reasoning_outline=synthesis_data.get("reasoning_outline", []),
            all_documents=all_docs,
            synthesis_metadata={
                "total_results": len(results),
                "total_docs": len(all_docs),
                "provisions_count": len(provisions),
                "cases_count": len(cases),
                "final_conclusion": reasoning_data.get("final_conclusion", ""),
                "confidence": reasoning_data.get("confidence", 0.0),
            },
        )

        logger.info(
            "KnowledgeSynthesizer: 合成完成 — 法条%d条，案例%d条，推理步骤%d步",
            len(knowledge.provisions),
            len(knowledge.cases),
            len(knowledge.reasoning_chain),
        )
        return knowledge

    # -------------------------------------------------------------------------
    # 内部辅助方法
    # -------------------------------------------------------------------------

    def _merge_and_dedup(self, results: List[ResearchResult]) -> List[Dict[str, Any]]:
        """合并所有检索结果并去除重复文档"""
        seen_fingerprints: set = set()
        merged: List[Dict[str, Any]] = []

        for result in results:
            if not result.success:
                continue
            for doc in result.documents:
                # 使用文本前128字符作为指纹
                text = doc.get("text", "")
                fingerprint = text[:128].strip()
                if fingerprint and fingerprint not in seen_fingerprints:
                    seen_fingerprints.add(fingerprint)
                    # 添加来源任务信息
                    doc_copy = dict(doc)
                    doc_copy.setdefault("source_task_id", result.task_id)
                    merged.append(doc_copy)

        # 法条按 score 降序排列
        merged.sort(key=lambda d: float(d.get("score", 0.0)), reverse=True)
        return merged

    def _build_sub_results_text(self, results: List[ResearchResult]) -> str:
        """将子任务结果格式化为文本（供LLM处理）"""
        parts = []
        for r in results:
            if not r.success or not r.documents:
                continue
            docs_preview = []
            for doc in r.documents[:5]:  # 每个子任务最多取5条
                text = doc.get("text", "")[:200]
                docs_preview.append(f"  - [{doc.get('doc_type', 'unknown')}] {text}")
            parts.append(
                f"### 子任务: {r.task_id} ({r.task_type})\n"
                f"查询: {r.query}\n"
                f"结果 ({len(r.documents)}条):\n" + "\n".join(docs_preview)
            )
        return "\n\n".join(parts) if parts else "暂无有效检索结果"

    def _call_llm_synthesize(
        self,
        results: List[ResearchResult],
        query: str,
    ) -> Dict[str, Any]:
        """调用LLM进行知识合成"""
        sub_results_text = self._build_sub_results_text(results)
        prompt = KNOWLEDGE_SYNTHESIS_PROMPT.format(
            query=query,
            sub_results=sub_results_text,
        )
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=3000,
        )
        content = response.choices[0].message.content or ""
        return self._parse_json_block(content) or {}

    def _call_llm_reasoning_chain(
        self,
        synthesis_data: Dict[str, Any],
        query: str,
    ) -> Dict[str, Any]:
        """调用LLM构建推理链"""
        prompt = REASONING_CHAIN_PROMPT.format(
            query=query,
            synthesized_knowledge=json.dumps(synthesis_data, ensure_ascii=False)[:3000],
        )
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=2048,
        )
        content = response.choices[0].message.content or ""
        return self._parse_json_block(content) or {}

    @staticmethod
    def _parse_json_block(text: str) -> Optional[Dict[str, Any]]:
        """从文本中提取JSON对象"""
        try:
            match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
            json_str = match.group(1) if match else text.strip()
            if not json_str.startswith("{"):
                obj_match = re.search(r"\{.*\}", json_str, re.DOTALL)
                json_str = obj_match.group(0) if obj_match else "{}"
            return json.loads(json_str)
        except (json.JSONDecodeError, AttributeError):
            return None
