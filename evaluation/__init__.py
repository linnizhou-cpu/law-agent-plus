#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG系统评测模块
作者: Anthony
日期: 2025-12-29
功能: 提供Graph RAG系统的全面评测能力
"""

from .config import EvaluationConfig
from .metrics.accuracy_evaluator import AccuracyEvaluator
from .metrics.hallucination_detector import HallucinationDetector
from .metrics.intent_evaluator import IntentEvaluator
from .metrics.performance_profiler import PerformanceProfiler
from .run_evaluation import EvaluationRunner, EvaluationResult, AggregatedMetrics

__all__ = [
    "EvaluationConfig",
    "AccuracyEvaluator",
    "HallucinationDetector",
    "IntentEvaluator",
    "PerformanceProfiler",
    "EvaluationRunner",
    "EvaluationResult",
    "AggregatedMetrics",
]
