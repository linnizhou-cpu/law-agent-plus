#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepResearch 规划器

将复杂法律问题拆解为可并行执行的检索子任务。
参考 DeerFlow v2.0 的 lead_agent 任务分解模式。

作者: Anthony
日期: 2026-04
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .prompts.planner_prompts import (
    PLANNER_SYSTEM_PROMPT,
    TASK_DECOMPOSITION_PROMPT,
)

logger = logging.getLogger(__name__)


# =============================================================================
# 数据结构定义
# =============================================================================

@dataclass
class ResearchTask:
    """单个检索子任务"""
    task_id: str                          # 任务唯一标识
    task_type: str                        # 任务类型（见下方常量）
    description: str                      # 任务描述
    query: str                            # 具体检索查询
    priority: int = 1                     # 执行优先级（1=最高）
    depends_on: List[str] = field(default_factory=list)  # 前置任务ID列表
    expected_output: str = ""             # 期望输出类型
    status: str = "pending"               # pending / running / done / failed
    result: Optional[Dict[str, Any]] = None  # 执行结果

    # 子任务类型常量
    TYPE_PROVISION_LOOKUP = "provision_lookup"
    TYPE_CASE_SEARCH = "case_search"
    TYPE_GRAPH_HOP = "graph_hop"
    TYPE_CONCEPT_REASONING = "concept_reasoning"
    TYPE_CROSS_REFERENCE = "cross_reference"


@dataclass
class ResearchPlan:
    """完整研究计划"""
    original_query: str
    tasks: List[ResearchTask]
    hop_count: int
    plan_metadata: Dict[str, Any] = field(default_factory=dict)


# =============================================================================
# 规划器实现
# =============================================================================

class DeepResearchPlanner:
    """
    法律深度研究规划器

    将复杂法律问题拆解为可并行执行的子检索任务。
    参考 DeerFlow lead_agent 的任务分解模式。

    支持的子任务类型：
    - provision_lookup: 法条精确检索
    - case_search: 案例语义检索
    - graph_hop: 多跳图检索
    - concept_reasoning: 法律概念推理
    - cross_reference: 法条交叉引用分析
    """

    # 子任务并行度配置
    TASK_PARALLEL_DEGREE = {
        ResearchTask.TYPE_PROVISION_LOOKUP: "high",
        ResearchTask.TYPE_CASE_SEARCH: "high",
        ResearchTask.TYPE_GRAPH_HOP: "medium",
        ResearchTask.TYPE_CONCEPT_REASONING: "low",
        ResearchTask.TYPE_CROSS_REFERENCE: "medium",
    }

    def __init__(
        self,
        llm_client: OpenAI,
        llm_model: str = "qwen-plus",
        max_tasks: int = 5,
    ) -> None:
        """
        初始化规划器

        Args:
            llm_client: OpenAI兼容客户端
            llm_model: 使用的LLM模型名称
            max_tasks: 最大子任务数量（防止过度拆分）
        """
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.max_tasks = max_tasks

    def plan(
        self,
        query: str,
        hop_count: int,
        query_analysis: Optional[Dict[str, Any]] = None,
    ) -> ResearchPlan:
        """
        将复杂法律问题拆解为子任务计划

        Args:
            query: 用户法律查询
            hop_count: 推理深度（2跳/3跳）
            query_analysis: 已有的查询分析结果（可选）

        Returns:
            ResearchPlan 包含所有子任务的研究计划
        """
        logger.info("DeepResearchPlanner: 开始规划查询 [hop_count=%d] %s", hop_count, query[:50])

        # 构建分解提示词
        prompt = TASK_DECOMPOSITION_PROMPT.format(
            query=query,
            hop_count=hop_count,
            query_analysis=json.dumps(query_analysis or {}, ensure_ascii=False),
        )

        try:
            tasks = self._call_llm_for_tasks(prompt)
        except Exception as exc:
            logger.warning("LLM规划失败，使用回退策略: %s", exc)
            tasks = self._fallback_plan(query, hop_count)

        # 截断到最大任务数
        tasks = tasks[: self.max_tasks]

        logger.info("DeepResearchPlanner: 生成 %d 个子任务", len(tasks))
        return ResearchPlan(
            original_query=query,
            tasks=tasks,
            hop_count=hop_count,
            plan_metadata={"query_analysis": query_analysis or {}},
        )

    # -------------------------------------------------------------------------
    # 内部辅助方法
    # -------------------------------------------------------------------------

    def _call_llm_for_tasks(self, prompt: str) -> List[ResearchTask]:
        """调用LLM生成任务列表"""
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=2048,
        )
        content = response.choices[0].message.content or ""
        return self._parse_tasks(content)

    def _parse_tasks(self, llm_output: str) -> List[ResearchTask]:
        """从LLM输出中解析JSON任务列表"""
        # 提取代码块中的JSON
        match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", llm_output, re.DOTALL)
        json_str = match.group(1) if match else llm_output.strip()

        # 尝试直接提取JSON数组
        if not json_str.startswith("["):
            array_match = re.search(r"\[.*\]", json_str, re.DOTALL)
            json_str = array_match.group(0) if array_match else "[]"

        raw_tasks: List[Dict[str, Any]] = json.loads(json_str)
        return [
            ResearchTask(
                task_id=t.get("task_id", f"task_{i+1}"),
                task_type=t.get("task_type", ResearchTask.TYPE_PROVISION_LOOKUP),
                description=t.get("description", ""),
                query=t.get("query", ""),
                priority=int(t.get("priority", i + 1)),
                depends_on=t.get("depends_on", []),
                expected_output=t.get("expected_output", ""),
            )
            for i, t in enumerate(raw_tasks)
        ]

    def _fallback_plan(self, query: str, hop_count: int) -> List[ResearchTask]:
        """LLM不可用时的回退规划策略"""
        tasks = [
            ResearchTask(
                task_id="task_1",
                task_type=ResearchTask.TYPE_PROVISION_LOOKUP,
                description="法条精确检索",
                query=query,
                priority=1,
                depends_on=[],
                expected_output="相关法律条文",
            ),
            ResearchTask(
                task_id="task_2",
                task_type=ResearchTask.TYPE_CASE_SEARCH,
                description="相似案例检索",
                query=query,
                priority=1,
                depends_on=[],
                expected_output="相似裁判案例",
            ),
        ]
        if hop_count >= 2:
            tasks.append(
                ResearchTask(
                    task_id="task_3",
                    task_type=ResearchTask.TYPE_GRAPH_HOP,
                    description="多跳图检索",
                    query=query,
                    priority=2,
                    depends_on=["task_1"],
                    expected_output="关联法条关系链",
                )
            )
        return tasks
