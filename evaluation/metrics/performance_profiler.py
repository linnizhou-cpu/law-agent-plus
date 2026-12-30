#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
性能分析模块
作者: Anthony
日期: 2025-12-29
功能: 分析RAG系统的Token消耗和响应时间
"""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
from datetime import datetime
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@dataclass
class TokenUsage:
    """Token使用统计"""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: 'TokenUsage') -> 'TokenUsage':
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens
        )


@dataclass
class TimingBreakdown:
    """时间分解"""
    query_analysis_ms: float = 0.0      # 查询分析耗时
    vector_retrieval_ms: float = 0.0    # 向量检索耗时
    graph_retrieval_ms: float = 0.0     # 图检索耗时
    result_fusion_ms: float = 0.0       # 结果融合耗时
    generation_ms: float = 0.0          # 生成耗时
    total_ms: float = 0.0               # 总耗时

    def to_dict(self) -> Dict[str, float]:
        return {
            "query_analysis_ms": self.query_analysis_ms,
            "vector_retrieval_ms": self.vector_retrieval_ms,
            "graph_retrieval_ms": self.graph_retrieval_ms,
            "result_fusion_ms": self.result_fusion_ms,
            "generation_ms": self.generation_ms,
            "total_ms": self.total_ms
        }


@dataclass
class PerformanceResult:
    """单次查询的性能结果"""
    query_id: str
    query: str
    retrieval_strategy: str
    timing: TimingBreakdown
    token_usage: TokenUsage
    retrieved_doc_count: int
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PerformanceReport:
    """性能分析报告"""
    total_queries: int
    avg_total_time_ms: float
    avg_token_usage: float
    by_strategy: Dict[str, Dict[str, float]]    # 按策略统计
    timing_breakdown: Dict[str, float]          # 平均时间分解
    token_breakdown: Dict[str, float]           # Token分解
    results: List[PerformanceResult]
    timestamp: str


class PerformanceProfiler:
    """
    性能分析器

    分析RAG系统的性能指标：
    1. 响应时间：各阶段耗时统计
    2. Token消耗：各环节Token使用量
    3. 检索效率：检索文档数量和质量
    """

    def __init__(
        self,
        warmup_rounds: int = 3,
        test_rounds: int = 10
    ) -> None:
        """
        初始化性能分析器

        Args:
            warmup_rounds: 预热轮次
            test_rounds: 测试轮次
        """
        self.warmup_rounds = warmup_rounds
        self.test_rounds = test_rounds

        # 当前查询的性能数据
        self._current_timing: Dict[str, float] = {}
        self._current_tokens: TokenUsage = TokenUsage()

    @contextmanager
    def timer(self, stage: str):
        """计时上下文管理器"""
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000
            self._current_timing[stage] = elapsed_ms

    def record_token_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int
    ) -> None:
        """记录Token使用"""
        self._current_tokens.prompt_tokens += prompt_tokens
        self._current_tokens.completion_tokens += completion_tokens
        self._current_tokens.total_tokens += prompt_tokens + completion_tokens

    def reset_current(self) -> None:
        """重置当前记录"""
        self._current_timing = {}
        self._current_tokens = TokenUsage()

    def get_current_timing(self) -> TimingBreakdown:
        """获取当前计时"""
        return TimingBreakdown(
            query_analysis_ms=self._current_timing.get("query_analysis", 0),
            vector_retrieval_ms=self._current_timing.get("vector_retrieval", 0),
            graph_retrieval_ms=self._current_timing.get("graph_retrieval", 0),
            result_fusion_ms=self._current_timing.get("result_fusion", 0),
            generation_ms=self._current_timing.get("generation", 0),
            total_ms=sum(self._current_timing.values())
        )

    def get_current_tokens(self) -> TokenUsage:
        """获取当前Token使用"""
        return self._current_tokens

    def profile_single(
        self,
        query: str,
        query_func: Callable[[str], Dict[str, Any]],
        query_id: str = ""
    ) -> PerformanceResult:
        """
        分析单次查询的性能

        Args:
            query: 查询文本
            query_func: 查询函数，返回包含result的字典
            query_id: 查询ID

        Returns:
            PerformanceResult: 性能结果
        """
        self.reset_current()

        start_total = time.perf_counter()

        # 执行查询
        result = query_func(query)

        total_ms = (time.perf_counter() - start_total) * 1000

        timing = self.get_current_timing()
        timing.total_ms = total_ms

        return PerformanceResult(
            query_id=query_id,
            query=query,
            retrieval_strategy=result.get("strategy", "unknown"),
            timing=timing,
            token_usage=self.get_current_tokens(),
            retrieved_doc_count=result.get("retrieval_count", 0),
            metadata=result.get("metadata", {})
        )

    def profile_batch(
        self,
        queries: List[str],
        query_func: Callable[[str], Dict[str, Any]]
    ) -> PerformanceReport:
        """
        批量性能分析

        Args:
            queries: 查询列表
            query_func: 查询函数

        Returns:
            PerformanceReport: 性能报告
        """
        results = []

        # 预热
        logger.info(f"预热中 ({self.warmup_rounds}轮)...")
        for _ in range(self.warmup_rounds):
            for q in queries[:3]:
                try:
                    query_func(q)
                except Exception:
                    pass

        # 正式测试
        logger.info(f"开始性能测试 ({len(queries)}个查询)...")
        for i, query in enumerate(queries):
            logger.info(f"测试进度: {i+1}/{len(queries)}")

            result = self.profile_single(
                query=query,
                query_func=query_func,
                query_id=f"q_{i+1}"
            )
            results.append(result)

        return self._generate_report(results)

    def profile_comparison(
        self,
        queries: List[str],
        systems: Dict[str, Callable[[str], Dict[str, Any]]]
    ) -> Dict[str, PerformanceReport]:
        """
        对比多个系统的性能

        Args:
            queries: 查询列表
            systems: 系统字典，key为系统名，value为查询函数

        Returns:
            各系统的性能报告
        """
        reports = {}

        for name, query_func in systems.items():
            logger.info(f"分析系统: {name}")
            reports[name] = self.profile_batch(queries, query_func)

        return reports

    def _generate_report(
        self,
        results: List[PerformanceResult]
    ) -> PerformanceReport:
        """生成性能报告"""
        total = len(results)

        # 平均指标
        avg_total_time = sum(r.timing.total_ms for r in results) / total if total > 0 else 0
        avg_tokens = sum(r.token_usage.total_tokens for r in results) / total if total > 0 else 0

        # 按策略分组
        by_strategy: Dict[str, Dict[str, float]] = {}
        strategy_groups: Dict[str, List[PerformanceResult]] = {}

        for r in results:
            strategy = r.retrieval_strategy
            if strategy not in strategy_groups:
                strategy_groups[strategy] = []
            strategy_groups[strategy].append(r)

        for strategy, group in strategy_groups.items():
            count = len(group)
            by_strategy[strategy] = {
                "count": count,
                "avg_time_ms": sum(r.timing.total_ms for r in group) / count,
                "avg_tokens": sum(r.token_usage.total_tokens for r in group) / count,
                "avg_docs": sum(r.retrieved_doc_count for r in group) / count
            }

        # 时间分解
        timing_breakdown = {
            "query_analysis_ms": sum(r.timing.query_analysis_ms for r in results) / total,
            "vector_retrieval_ms": sum(r.timing.vector_retrieval_ms for r in results) / total,
            "graph_retrieval_ms": sum(r.timing.graph_retrieval_ms for r in results) / total,
            "result_fusion_ms": sum(r.timing.result_fusion_ms for r in results) / total,
            "generation_ms": sum(r.timing.generation_ms for r in results) / total,
        } if total > 0 else {}

        # Token分解
        token_breakdown = {
            "prompt_tokens": sum(r.token_usage.prompt_tokens for r in results) / total,
            "completion_tokens": sum(r.token_usage.completion_tokens for r in results) / total,
        } if total > 0 else {}

        return PerformanceReport(
            total_queries=total,
            avg_total_time_ms=avg_total_time,
            avg_token_usage=avg_tokens,
            by_strategy=by_strategy,
            timing_breakdown=timing_breakdown,
            token_breakdown=token_breakdown,
            results=results,
            timestamp=datetime.now().isoformat()
        )

    def generate_comparison_summary(
        self,
        reports: Dict[str, PerformanceReport]
    ) -> Dict[str, Any]:
        """
        生成性能对比摘要

        Args:
            reports: 各系统的性能报告

        Returns:
            对比摘要
        """
        summary = {
            "systems": {},
            "comparison": {}
        }

        for name, report in reports.items():
            summary["systems"][name] = {
                "avg_time_ms": f"{report.avg_total_time_ms:.1f}",
                "avg_tokens": f"{report.avg_token_usage:.0f}",
                "total_queries": report.total_queries
            }

        # 计算改进
        if "naive_rag" in reports and "graph_rag" in reports:
            naive = reports["naive_rag"]
            graph = reports["graph_rag"]

            # 时间对比
            if naive.avg_total_time_ms > 0:
                time_diff = graph.avg_total_time_ms - naive.avg_total_time_ms
                time_change = time_diff / naive.avg_total_time_ms * 100
                summary["comparison"]["time_change"] = f"{time_change:+.1f}%"
                summary["comparison"]["time_diff_ms"] = f"{time_diff:+.1f}"

            # Token对比
            if naive.avg_token_usage > 0:
                token_diff = graph.avg_token_usage - naive.avg_token_usage
                token_change = token_diff / naive.avg_token_usage * 100
                summary["comparison"]["token_change"] = f"{token_change:+.1f}%"
                summary["comparison"]["token_diff"] = f"{token_diff:+.0f}"

        return summary


class InstrumentedRAGSystem:
    """
    带性能监控的RAG系统包装器

    使用方法：
    ```python
    profiler = PerformanceProfiler()
    instrumented = InstrumentedRAGSystem(rag_system, profiler)
    result = instrumented.query("问题")
    performance = profiler.get_current_timing()
    ```
    """

    def __init__(self, rag_system: Any, profiler: PerformanceProfiler) -> None:
        """
        初始化包装器

        Args:
            rag_system: 原始RAG系统
            profiler: 性能分析器
        """
        self.rag_system = rag_system
        self.profiler = profiler

    def query(self, question: str, **kwargs) -> Dict[str, Any]:
        """
        带性能监控的查询

        Args:
            question: 问题
            **kwargs: 其他参数

        Returns:
            查询结果
        """
        self.profiler.reset_current()

        # 1. 查询分析
        with self.profiler.timer("query_analysis"):
            analysis = self.rag_system.query_router.analyze_query(question)

        # 2. 检索
        strategy = analysis.recommended_strategy.value

        if "vector" in strategy:
            with self.profiler.timer("vector_retrieval"):
                # 向量检索
                pass

        if "graph" in strategy or strategy == "hybrid":
            with self.profiler.timer("graph_retrieval"):
                # 图检索
                pass

        # 3. 融合
        with self.profiler.timer("result_fusion"):
            # 结果融合
            pass

        # 4. 生成
        with self.profiler.timer("generation"):
            result = self.rag_system.query(question, **kwargs)

        result["strategy"] = strategy
        result["timing"] = self.profiler.get_current_timing().to_dict()
        result["tokens"] = {
            "prompt": self.profiler.get_current_tokens().prompt_tokens,
            "completion": self.profiler.get_current_tokens().completion_tokens,
            "total": self.profiler.get_current_tokens().total_tokens
        }

        return result
