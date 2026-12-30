#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
评测配置文件
作者: Anthony
日期: 2025-12-29
功能: 定义评测系统的全局配置
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any
from pathlib import Path


@dataclass
class EvaluationConfig:
    """评测配置类"""

    # =========================================================================
    # 路径配置
    # =========================================================================
    eval_dir: str = "evaluation"
    datasets_dir: str = "evaluation/datasets"
    results_dir: str = "evaluation/results"
    reports_dir: str = "evaluation/reports"
    output_dir: str = "evaluation/results"  # 评测结果输出目录

    # =========================================================================
    # 数据集文件
    # =========================================================================
    provision_qa_file: str = "provision_qa.json"
    case_qa_file: str = "case_qa.json"
    multi_hop_qa_file: str = "multi_hop_qa.json"
    intent_labels_file: str = "intent_labels.json"

    # =========================================================================
    # 评测参数
    # =========================================================================
    # LLM-as-Judge 评分配置
    judge_model: str = "qwen-plus"
    judge_temperature: float = 0.1

    # 准确率评测
    accuracy_score_threshold: float = 0.7  # 答案被视为正确的最低分数

    # 幻觉检测
    hallucination_strict_mode: bool = True  # 严格模式：任何无法追溯的事实都算幻觉

    # 性能评测
    warmup_rounds: int = 3  # 预热轮次
    test_rounds: int = 10   # 正式测试轮次

    # =========================================================================
    # 对比实验配置
    # =========================================================================
    baselines: List[str] = field(default_factory=lambda: [
        "naive_rag",      # 纯向量检索
        "graph_rag",      # 图+向量混合
    ])

    strategies_to_test: List[str] = field(default_factory=lambda: [
        "vector_only",
        "graph_only",
        "hybrid",
        "provision_first",
        "case_first",
    ])

    # =========================================================================
    # 难度分级
    # =========================================================================
    difficulty_levels: List[str] = field(default_factory=lambda: [
        "simple",     # 简单：单法条查询
        "medium",     # 中等：案例查询、法条解释
        "complex",    # 复杂：多跳推理、法律分析
    ])

    # =========================================================================
    # 评测指标权重
    # =========================================================================
    metric_weights: Dict[str, float] = field(default_factory=lambda: {
        "accuracy": 0.3,
        "hallucination": 0.25,
        "relevance": 0.2,
        "completeness": 0.15,
        "response_time": 0.1,
    })

    def get_dataset_path(self, dataset_name: str) -> Path:
        """获取数据集完整路径"""
        base = Path(__file__).parent
        return base / "datasets" / dataset_name

    def get_results_path(self) -> Path:
        """获取结果保存路径"""
        base = Path(__file__).parent
        results_path = base / "results"
        results_path.mkdir(exist_ok=True)
        return results_path

    def get_reports_path(self) -> Path:
        """获取报告保存路径"""
        base = Path(__file__).parent
        reports_path = base / "reports"
        reports_path.mkdir(exist_ok=True)
        return reports_path
