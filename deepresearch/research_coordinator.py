#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
研究协调器

控制迭代式深度研究循环，参考 DeerFlow 的 Context Engineering 机制。
最大迭代轮次 max_cycles=3，防止无限检索。

作者: Anthony
日期: 2026-04
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from openai import OpenAI

from .coverage_evaluator import CoverageEvaluator, CoverageReport
from .knowledge_synthesizer import KnowledgeSynthesizer, SynthesizedKnowledge
from .planner import DeepResearchPlanner, ResearchPlan, ResearchTask
from .sub_agent_runner import ResearchResult, SubAgentRunner

logger = logging.getLogger(__name__)


@dataclass
class ResearchSession:
    """单次深度研究会话的完整记录"""
    query: str
    total_cycles: int = 0
    all_results: List[ResearchResult] = field(default_factory=list)
    coverage_history: List[CoverageReport] = field(default_factory=list)
    final_knowledge: Optional[SynthesizedKnowledge] = None
    stopped_reason: str = ""  # "max_cycles" | "sufficient_coverage" | "no_new_tasks"


class ResearchCoordinator:
    """
    研究协调器

    迭代式深度研究控制器，协调：
    1. DeepResearchPlanner  → 子任务规划
    2. SubAgentRunner       → 并行执行
    3. CoverageEvaluator    → 覆盖度评估
    4. KnowledgeSynthesizer → 知识合成

    迭代逻辑（参考 DeerFlow Context Engineering）：
    1. 规划并执行第一轮子任务
    2. 评估覆盖度
    3. 若不足 → 根据 missing_aspects 生成补充任务 → 执行 → 再次评估
    4. 达到 max_cycles 或覆盖度充分 → 停止迭代
    5. 将所有结果交给合成器，生成 SynthesizedKnowledge
    """

    def __init__(
        self,
        planner: DeepResearchPlanner,
        runner: SubAgentRunner,
        evaluator: CoverageEvaluator,
        synthesizer: KnowledgeSynthesizer,
        max_cycles: int = 3,
    ) -> None:
        """
        初始化研究协调器

        Args:
            planner: DeepResearchPlanner 实例
            runner: SubAgentRunner 实例
            evaluator: CoverageEvaluator 实例
            synthesizer: KnowledgeSynthesizer 实例
            max_cycles: 最大研究轮次（硬上限，防止无限循环）
        """
        self.planner = planner
        self.runner = runner
        self.evaluator = evaluator
        self.synthesizer = synthesizer
        self.max_cycles = max_cycles

    def run(
        self,
        query: str,
        hop_count: int,
        query_analysis: Optional[Dict[str, Any]] = None,
    ) -> ResearchSession:
        """
        执行完整的深度研究流程

        Args:
            query: 用户法律查询
            hop_count: 推理跳数（由 AnalysisAgent 判定）
            query_analysis: 已有的查询分析结果

        Returns:
            ResearchSession 完整研究会话记录
        """
        session = ResearchSession(query=query)
        logger.info("ResearchCoordinator: 开始深度研究 [max_cycles=%d] %s", self.max_cycles, query[:50])

        # 第一轮：基于初始规划执行
        plan: ResearchPlan = self.planner.plan(query, hop_count, query_analysis)
        session = self._execute_cycle(session, plan.tasks)

        # 迭代补充检索
        for cycle in range(1, self.max_cycles):
            coverage: CoverageReport = session.coverage_history[-1]

            if not coverage.need_more_research:
                session.stopped_reason = "sufficient_coverage"
                logger.info("ResearchCoordinator: 覆盖度充分 (%.2f)，在第%d轮停止", coverage.coverage_score, cycle)
                break

            if not coverage.supplement_queries:
                session.stopped_reason = "no_new_tasks"
                logger.info("ResearchCoordinator: 无补充查询，停止迭代")
                break

            logger.info("ResearchCoordinator: 第%d轮补充检索 (%d个查询)", cycle + 1, len(coverage.supplement_queries))
            supplement_tasks = self._build_supplement_tasks(
                coverage.supplement_queries,
                base_index=len(session.all_results),
            )
            session = self._execute_cycle(session, supplement_tasks)
        else:
            session.stopped_reason = "max_cycles"
            logger.info("ResearchCoordinator: 达到最大轮次 %d，停止迭代", self.max_cycles)

        # 最终知识合成
        session.final_knowledge = self.synthesizer.synthesize(session.all_results, query)
        logger.info(
            "ResearchCoordinator: 完成。轮次=%d，总文档=%d，停止原因=%s",
            session.total_cycles,
            sum(len(r.documents) for r in session.all_results if r.success),
            session.stopped_reason,
        )
        return session

    # -------------------------------------------------------------------------
    # 内部辅助方法
    # -------------------------------------------------------------------------

    def _execute_cycle(
        self,
        session: ResearchSession,
        tasks: List[ResearchTask],
    ) -> ResearchSession:
        """执行一轮子任务并更新 session"""
        session.total_cycles += 1

        # 并行执行
        results = self.runner.run_parallel_sync(tasks)
        session.all_results.extend(results)

        # 评估覆盖度
        completed_descs = [t.description for t in tasks]
        coverage = self.evaluator.evaluate(
            query=session.query,
            results=session.all_results,
            completed_task_descriptions=completed_descs,
        )
        session.coverage_history.append(coverage)

        logger.info(
            "ResearchCoordinator: 第%d轮完成 — 覆盖度=%.2f, 需要继续=%s",
            session.total_cycles,
            coverage.coverage_score,
            coverage.need_more_research,
        )
        return session

    def _build_supplement_tasks(
        self,
        supplement_queries: List[str],
        base_index: int,
    ) -> List[ResearchTask]:
        """根据补充查询列表生成新的子任务"""
        tasks = []
        for i, sq in enumerate(supplement_queries[:3]):  # 每轮最多3个补充任务
            tasks.append(
                ResearchTask(
                    task_id=f"supplement_{base_index + i + 1}",
                    task_type=ResearchTask.TYPE_PROVISION_LOOKUP,
                    description=f"补充检索: {sq[:40]}",
                    query=sq,
                    priority=1,
                    depends_on=[],
                    expected_output="补充法律依据",
                )
            )
        return tasks
