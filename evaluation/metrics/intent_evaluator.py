#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
意图识别评测模块
作者: Anthony
日期: 2025-12-29
功能: 评测查询路由器的意图识别准确率
"""

import json
import logging
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class IntentResult:
    """单条查询的意图识别结果"""
    query_id: str
    query: str
    true_category: str              # 标注的真实类别
    predicted_category: str         # 预测的类别
    true_strategy: str              # 标注的真实策略
    predicted_strategy: str         # 预测的策略
    category_correct: bool          # 类别是否正确
    strategy_correct: bool          # 策略是否正确
    confidence: float               # 预测置信度
    reasoning: str                  # 预测理由


@dataclass
class IntentReport:
    """意图识别评测报告"""
    total_queries: int
    category_accuracy: float        # 类别准确率
    strategy_accuracy: float        # 策略准确率
    overall_accuracy: float         # 综合准确率
    by_category: Dict[str, Dict[str, Any]]     # 按类别统计
    by_strategy: Dict[str, Dict[str, Any]]     # 按策略统计
    confusion_matrix: Dict[str, Dict[str, int]]  # 混淆矩阵
    results: List[IntentResult]
    timestamp: str


class IntentEvaluator:
    """
    意图识别评测器

    评测查询路由器的意图识别能力，包括：
    1. 查询类别识别准确率（法条/案例/咨询/推理）
    2. 检索策略选择准确率（5种策略）
    3. 混淆矩阵分析
    """

    # 查询类别
    QUERY_CATEGORIES = [
        "provision_query",    # 法条查询
        "case_query",         # 案例查询
        "legal_advice",       # 法律咨询
        "comparative",        # 比较分析
        "reasoning",          # 法律推理
    ]

    # 检索策略
    SEARCH_STRATEGIES = [
        "vector_only",        # 纯向量检索
        "graph_only",         # 纯图检索
        "hybrid",             # 混合检索
        "provision_first",    # 法条优先
        "case_first",         # 案例优先
    ]

    def __init__(self, query_router: Any = None) -> None:
        """
        初始化意图识别评测器

        Args:
            query_router: 查询路由器实例
        """
        self.query_router = query_router

    def set_router(self, query_router: Any) -> None:
        """设置查询路由器"""
        self.query_router = query_router

    def evaluate_single(
        self,
        query: str,
        true_category: str,
        true_strategy: str,
        query_id: str = ""
    ) -> IntentResult:
        """
        评测单条查询的意图识别

        Args:
            query: 查询文本
            true_category: 真实类别
            true_strategy: 真实策略
            query_id: 查询ID

        Returns:
            IntentResult: 评测结果
        """
        if not self.query_router:
            raise ValueError("未设置查询路由器")

        # 使用路由器分析查询
        analysis = self.query_router.analyze_query(query)

        predicted_category = analysis.query_category.value
        predicted_strategy = analysis.recommended_strategy.value

        return IntentResult(
            query_id=query_id,
            query=query,
            true_category=true_category,
            predicted_category=predicted_category,
            true_strategy=true_strategy,
            predicted_strategy=predicted_strategy,
            category_correct=true_category == predicted_category,
            strategy_correct=true_strategy == predicted_strategy,
            confidence=analysis.confidence,
            reasoning=analysis.reasoning
        )

    def evaluate_batch(
        self,
        labeled_queries: List[Dict[str, Any]]
    ) -> IntentReport:
        """
        批量评测意图识别

        Args:
            labeled_queries: 标注的查询列表，每个包含query, true_category, true_strategy

        Returns:
            IntentReport: 评测报告
        """
        results = []

        for i, item in enumerate(labeled_queries):
            logger.info(f"意图评测进度: {i+1}/{len(labeled_queries)}")

            result = self.evaluate_single(
                query=item["query"],
                true_category=item["true_category"],
                true_strategy=item["true_strategy"],
                query_id=item.get("id", f"q_{i+1}")
            )
            results.append(result)

        return self._generate_report(results)

    def evaluate_without_router(
        self,
        labeled_queries: List[Dict[str, Any]],
        predictions: List[Dict[str, str]]
    ) -> IntentReport:
        """
        使用预先生成的预测结果评测（不需要实际路由器）

        Args:
            labeled_queries: 标注的查询列表
            predictions: 预测结果列表，每个包含predicted_category, predicted_strategy

        Returns:
            IntentReport: 评测报告
        """
        results = []

        for i, (item, pred) in enumerate(zip(labeled_queries, predictions)):
            true_category = item["true_category"]
            true_strategy = item["true_strategy"]
            predicted_category = pred.get("predicted_category", "")
            predicted_strategy = pred.get("predicted_strategy", "")

            result = IntentResult(
                query_id=item.get("id", f"q_{i+1}"),
                query=item["query"],
                true_category=true_category,
                predicted_category=predicted_category,
                true_strategy=true_strategy,
                predicted_strategy=predicted_strategy,
                category_correct=true_category == predicted_category,
                strategy_correct=true_strategy == predicted_strategy,
                confidence=pred.get("confidence", 0.0),
                reasoning=pred.get("reasoning", "")
            )
            results.append(result)

        return self._generate_report(results)

    def _generate_report(self, results: List[IntentResult]) -> IntentReport:
        """生成评测报告"""
        total = len(results)
        category_correct = sum(1 for r in results if r.category_correct)
        strategy_correct = sum(1 for r in results if r.strategy_correct)
        both_correct = sum(1 for r in results if r.category_correct and r.strategy_correct)

        # 按类别统计
        by_category: Dict[str, Dict[str, Any]] = {}
        for cat in self.QUERY_CATEGORIES:
            cat_results = [r for r in results if r.true_category == cat]
            if cat_results:
                correct = sum(1 for r in cat_results if r.category_correct)
                by_category[cat] = {
                    "count": len(cat_results),
                    "correct": correct,
                    "accuracy": correct / len(cat_results),
                    "avg_confidence": sum(r.confidence for r in cat_results) / len(cat_results)
                }

        # 按策略统计
        by_strategy: Dict[str, Dict[str, Any]] = {}
        for strat in self.SEARCH_STRATEGIES:
            strat_results = [r for r in results if r.true_strategy == strat]
            if strat_results:
                correct = sum(1 for r in strat_results if r.strategy_correct)
                by_strategy[strat] = {
                    "count": len(strat_results),
                    "correct": correct,
                    "accuracy": correct / len(strat_results)
                }

        # 构建混淆矩阵（类别）
        confusion_matrix: Dict[str, Dict[str, int]] = {}
        for true_cat in self.QUERY_CATEGORIES:
            confusion_matrix[true_cat] = {}
            for pred_cat in self.QUERY_CATEGORIES:
                count = sum(
                    1 for r in results
                    if r.true_category == true_cat and r.predicted_category == pred_cat
                )
                confusion_matrix[true_cat][pred_cat] = count

        return IntentReport(
            total_queries=total,
            category_accuracy=category_correct / total if total > 0 else 0,
            strategy_accuracy=strategy_correct / total if total > 0 else 0,
            overall_accuracy=both_correct / total if total > 0 else 0,
            by_category=by_category,
            by_strategy=by_strategy,
            confusion_matrix=confusion_matrix,
            results=results,
            timestamp=datetime.now().isoformat()
        )

    def generate_summary(self, report: IntentReport) -> Dict[str, Any]:
        """
        生成评测摘要

        Args:
            report: 评测报告

        Returns:
            摘要信息
        """
        # 找出表现最好和最差的类别
        best_category = max(
            report.by_category.items(),
            key=lambda x: x[1]["accuracy"],
            default=("", {"accuracy": 0})
        )
        worst_category = min(
            report.by_category.items(),
            key=lambda x: x[1]["accuracy"],
            default=("", {"accuracy": 1})
        )

        # 找出最常见的误分类
        misclassifications = []
        for true_cat, preds in report.confusion_matrix.items():
            for pred_cat, count in preds.items():
                if true_cat != pred_cat and count > 0:
                    misclassifications.append({
                        "true": true_cat,
                        "predicted": pred_cat,
                        "count": count
                    })
        misclassifications.sort(key=lambda x: x["count"], reverse=True)

        return {
            "overall": {
                "category_accuracy": f"{report.category_accuracy * 100:.1f}%",
                "strategy_accuracy": f"{report.strategy_accuracy * 100:.1f}%",
                "overall_accuracy": f"{report.overall_accuracy * 100:.1f}%"
            },
            "best_category": {
                "name": best_category[0],
                "accuracy": f"{best_category[1]['accuracy'] * 100:.1f}%"
            },
            "worst_category": {
                "name": worst_category[0],
                "accuracy": f"{worst_category[1]['accuracy'] * 100:.1f}%"
            },
            "top_misclassifications": misclassifications[:3],
            "total_queries": report.total_queries
        }

    @staticmethod
    def create_labeled_dataset_template() -> List[Dict[str, Any]]:
        """创建标注数据集模板"""
        return [
            {
                "id": "q_001",
                "query": "民法典第1032条的内容是什么？",
                "true_category": "provision_query",
                "true_strategy": "provision_first",
                "difficulty": "simple",
                "notes": "直接法条查询"
            },
            {
                "id": "q_002",
                "query": "监护权纠纷的典型案例有哪些？",
                "true_category": "case_query",
                "true_strategy": "case_first",
                "difficulty": "medium",
                "notes": "案例查询"
            },
            {
                "id": "q_003",
                "query": "隐私权和个人信息保护有什么区别和联系？",
                "true_category": "reasoning",
                "true_strategy": "hybrid",
                "difficulty": "complex",
                "notes": "需要推理分析"
            },
            {
                "id": "q_004",
                "query": "邻居在公共区域安装摄像头对着我家门口，我应该怎么办？",
                "true_category": "legal_advice",
                "true_strategy": "hybrid",
                "difficulty": "medium",
                "notes": "法律咨询"
            },
            {
                "id": "q_005",
                "query": "合同无效和合同可撤销有什么区别？",
                "true_category": "comparative",
                "true_strategy": "provision_first",
                "difficulty": "medium",
                "notes": "概念比较"
            }
        ]
