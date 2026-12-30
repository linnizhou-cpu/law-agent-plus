#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
覆盖度评估器

评估当前研究进展是否已充分覆盖用户查询的核心需求，
决定是否继续迭代深化检索。

作者: Anthony
日期: 2026-04
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .prompts.planner_prompts import COVERAGE_CHECK_PROMPT
from .sub_agent_runner import ResearchResult

logger = logging.getLogger(__name__)


@dataclass
class CoverageReport:
    """覆盖度评估报告"""
    coverage_score: float                      # 覆盖度分数 [0, 1]
    covered_aspects: List[str]                 # 已覆盖的方面
    missing_aspects: List[str]                 # 尚未覆盖的方面
    need_more_research: bool                   # 是否需要继续检索
    supplement_queries: List[str]              # 补充检索查询


class CoverageEvaluator:
    """
    覆盖度评估器

    判断当前已检索的知识是否充分覆盖用户查询需求。
    若覆盖度低于阈值，生成补充检索查询，触发新一轮迭代。

    阈值设计：
    - coverage_score >= 0.9 → 充分覆盖，停止迭代
    - coverage_score < 0.9  → 需要补充检索
    """

    SUFFICIENT_COVERAGE = 0.9   # 覆盖度阈值

    def __init__(
        self,
        llm_client: OpenAI,
        llm_model: str = "qwen-plus",
        sufficient_threshold: float = SUFFICIENT_COVERAGE,
    ) -> None:
        """
        初始化覆盖度评估器

        Args:
            llm_client: OpenAI兼容客户端
            llm_model: 使用的LLM模型
            sufficient_threshold: 覆盖度充分阈值
        """
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.sufficient_threshold = sufficient_threshold

    def evaluate(
        self,
        query: str,
        results: List[ResearchResult],
        completed_task_descriptions: Optional[List[str]] = None,
    ) -> CoverageReport:
        """
        评估当前研究的覆盖度

        Args:
            query: 原始用户查询
            results: 已完成的子任务结果列表
            completed_task_descriptions: 已执行的任务描述列表

        Returns:
            CoverageReport 覆盖度报告
        """
        knowledge_summary = self._build_knowledge_summary(results)
        completed_tasks_str = json.dumps(
            completed_task_descriptions or [r.task_type for r in results],
            ensure_ascii=False,
        )

        prompt = COVERAGE_CHECK_PROMPT.format(
            query=query,
            completed_tasks=completed_tasks_str,
            knowledge_summary=knowledge_summary,
        )

        try:
            return self._call_llm_for_coverage(prompt)
        except Exception as exc:
            logger.warning("覆盖度评估LLM调用失败，使用启发式评估: %s", exc)
            return self._heuristic_coverage(results)

    # -------------------------------------------------------------------------
    # 内部辅助方法
    # -------------------------------------------------------------------------

    def _build_knowledge_summary(self, results: List[ResearchResult]) -> str:
        """从检索结果中提取简要摘要"""
        parts = []
        for r in results:
            if not r.success:
                continue
            total = len(r.documents)
            prov_count = len(r.provisions)
            case_count = len(r.cases)
            sample = ""
            if r.documents:
                sample_text = r.documents[0].get("text", "")[:80]
                sample = f"，示例: {sample_text}..."
            parts.append(
                f"[{r.task_id}/{r.task_type}] 共{total}条文档（法条{prov_count}条，案例{case_count}条）{sample}"
            )
        return "\n".join(parts) if parts else "暂无检索结果"

    def _call_llm_for_coverage(self, prompt: str) -> CoverageReport:
        """调用LLM评估覆盖度"""
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": "你是一位专业的法律研究质量评估专家，负责评估法律研究的完整性和覆盖度。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        content = response.choices[0].message.content or ""
        return self._parse_coverage_report(content)

    def _parse_coverage_report(self, llm_output: str) -> CoverageReport:
        """解析LLM输出的覆盖度报告JSON"""
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", llm_output, re.DOTALL)
        json_str = match.group(1) if match else llm_output.strip()
        if not json_str.startswith("{"):
            obj_match = re.search(r"\{.*\}", json_str, re.DOTALL)
            json_str = obj_match.group(0) if obj_match else "{}"

        data: Dict[str, Any] = json.loads(json_str)
        score = float(data.get("coverage_score", 0.7))
        # 优先使用 LLM 返回的 need_more_research 字段；
        # 若 LLM 未提供该字段，则根据阈值推断
        if "need_more_research" in data:
            need_more = bool(data["need_more_research"])
        else:
            need_more = score < self.sufficient_threshold
        return CoverageReport(
            coverage_score=score,
            covered_aspects=data.get("covered_aspects", []),
            missing_aspects=data.get("missing_aspects", []),
            need_more_research=need_more,
            supplement_queries=data.get("supplement_queries", []),
        )

    def _heuristic_coverage(self, results: List[ResearchResult]) -> CoverageReport:
        """启发式覆盖度评估（LLM不可用时使用）"""
        successful = [r for r in results if r.success]
        total_docs = sum(len(r.documents) for r in successful)

        # 简单启发：文档数 >= 5 且有成功任务则认为基本覆盖
        if len(successful) >= 2 and total_docs >= 5:
            score = min(0.75 + len(successful) * 0.05, 0.95)
        else:
            score = max(0.3, len(successful) * 0.2)

        return CoverageReport(
            coverage_score=score,
            covered_aspects=[f"已检索 {total_docs} 条文档"],
            missing_aspects=[] if score >= self.sufficient_threshold else ["需要更多检索"],
            need_more_research=score < self.sufficient_threshold,
            supplement_queries=[],
        )
