#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
准确率评测模块
作者: Anthony
日期: 2025-12-29
功能: 评测RAG系统回答的准确性，使用LLM-as-Judge方法
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class AccuracyResult:
    """单条问答的准确率评测结果"""
    question_id: str
    question: str
    ground_truth: str
    generated_answer: str
    score: float                    # 0-1 分数
    correctness: bool              # 是否正确 (score >= threshold)
    relevance_score: float         # 相关性分数
    completeness_score: float      # 完整性分数
    factual_score: float           # 事实准确性分数
    reasoning: str                 # 评判理由
    difficulty: str                # 难度级别
    hop_count: int                 # 推理跳数
    retrieval_strategy: str        # 使用的检索策略
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AccuracyReport:
    """准确率评测报告"""
    total_questions: int
    correct_count: int
    accuracy: float
    avg_score: float
    by_difficulty: Dict[str, Dict[str, float]]  # 按难度分组的准确率
    by_hop_count: Dict[int, Dict[str, float]]   # 按跳数分组的准确率
    by_strategy: Dict[str, Dict[str, float]]    # 按策略分组的准确率
    results: List[AccuracyResult]
    timestamp: str


class AccuracyEvaluator:
    """
    准确率评测器

    使用LLM-as-Judge方法评估RAG系统生成回答的准确性
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-plus",
        temperature: float = 0.1,
        score_threshold: float = 0.7
    ) -> None:
        """
        初始化准确率评测器

        Args:
            api_key: API密钥
            base_url: API基础URL
            model: 评判模型
            temperature: 生成温度
            score_threshold: 正确答案的分数阈值
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.score_threshold = score_threshold

        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def evaluate_single(
        self,
        question: str,
        ground_truth: str,
        generated_answer: str,
        question_id: str = "",
        difficulty: str = "medium",
        hop_count: int = 1,
        retrieval_strategy: str = "unknown"
    ) -> AccuracyResult:
        """
        评测单条问答的准确性

        Args:
            question: 问题
            ground_truth: 标准答案
            generated_answer: 生成的回答
            question_id: 问题ID
            difficulty: 难度级别
            hop_count: 推理跳数
            retrieval_strategy: 检索策略

        Returns:
            AccuracyResult: 评测结果
        """
        prompt = self._build_judge_prompt(question, ground_truth, generated_answer)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=1000
            )

            content = response.choices[0].message.content.strip()
            scores = self._parse_judge_response(content)

            # 计算综合分数
            overall_score = (
                scores["relevance"] * 0.3 +
                scores["completeness"] * 0.3 +
                scores["factual"] * 0.4
            )

            return AccuracyResult(
                question_id=question_id,
                question=question,
                ground_truth=ground_truth,
                generated_answer=generated_answer,
                score=overall_score,
                correctness=overall_score >= self.score_threshold,
                relevance_score=scores["relevance"],
                completeness_score=scores["completeness"],
                factual_score=scores["factual"],
                reasoning=scores["reasoning"],
                difficulty=difficulty,
                hop_count=hop_count,
                retrieval_strategy=retrieval_strategy
            )

        except Exception as e:
            logger.error(f"评测失败: {e}")
            return AccuracyResult(
                question_id=question_id,
                question=question,
                ground_truth=ground_truth,
                generated_answer=generated_answer,
                score=0.0,
                correctness=False,
                relevance_score=0.0,
                completeness_score=0.0,
                factual_score=0.0,
                reasoning=f"评测失败: {str(e)}",
                difficulty=difficulty,
                hop_count=hop_count,
                retrieval_strategy=retrieval_strategy
            )

    def evaluate_batch(
        self,
        qa_pairs: List[Dict[str, Any]],
        retrieval_strategy: str = "unknown"
    ) -> AccuracyReport:
        """
        批量评测问答对

        Args:
            qa_pairs: 问答对列表，每个包含question, ground_truth, generated_answer
            retrieval_strategy: 检索策略

        Returns:
            AccuracyReport: 评测报告
        """
        results = []

        for i, qa in enumerate(qa_pairs):
            logger.info(f"评测进度: {i+1}/{len(qa_pairs)}")

            result = self.evaluate_single(
                question=qa["question"],
                ground_truth=qa["ground_truth"],
                generated_answer=qa["generated_answer"],
                question_id=qa.get("id", f"q_{i+1}"),
                difficulty=qa.get("difficulty", "medium"),
                hop_count=qa.get("hop_count", 1),
                retrieval_strategy=retrieval_strategy
            )
            results.append(result)

        # 生成报告
        return self._generate_report(results)

    def _get_system_prompt(self) -> str:
        """获取评判系统提示"""
        return """你是一位专业的法律问答评测专家。你的任务是评估AI系统生成的法律回答的质量。

评测维度：
1. 相关性 (Relevance): 回答是否针对问题，是否切中要点
2. 完整性 (Completeness): 回答是否涵盖了标准答案中的关键信息
3. 事实准确性 (Factual Accuracy): 回答中的法律条文、案例事实是否正确

评分标准 (0-1):
- 0.0-0.3: 差 - 答非所问或严重错误
- 0.4-0.6: 中等 - 部分正确但有遗漏或小错误
- 0.7-0.8: 良好 - 基本正确，细节完善
- 0.9-1.0: 优秀 - 完全正确且表述专业

请严格按照JSON格式返回评测结果。"""

    def _build_judge_prompt(
        self,
        question: str,
        ground_truth: str,
        generated_answer: str
    ) -> str:
        """构建评判提示"""
        return f"""请评测以下法律问答的质量：

【问题】
{question}

【标准答案】
{ground_truth}

【生成回答】
{generated_answer}

请从以下维度评分（0-1分），并给出评判理由：

返回JSON格式：
{{
    "relevance": 0.85,
    "completeness": 0.80,
    "factual": 0.90,
    "reasoning": "生成回答准确引用了民法典第1032条..."
}}"""

    def _parse_judge_response(self, content: str) -> Dict[str, Any]:
        """解析评判响应"""
        # 尝试提取JSON
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            try:
                result = json.loads(json_match.group())
                return {
                    "relevance": float(result.get("relevance", 0.5)),
                    "completeness": float(result.get("completeness", 0.5)),
                    "factual": float(result.get("factual", 0.5)),
                    "reasoning": result.get("reasoning", "无法解析评判理由")
                }
            except json.JSONDecodeError:
                pass

        # 解析失败，返回默认值
        return {
            "relevance": 0.5,
            "completeness": 0.5,
            "factual": 0.5,
            "reasoning": "评判响应解析失败"
        }

    def _generate_report(self, results: List[AccuracyResult]) -> AccuracyReport:
        """生成评测报告"""
        total = len(results)
        correct = sum(1 for r in results if r.correctness)
        avg_score = sum(r.score for r in results) / total if total > 0 else 0

        # 按难度分组
        by_difficulty = {}
        for diff in ["simple", "medium", "complex"]:
            diff_results = [r for r in results if r.difficulty == diff]
            if diff_results:
                by_difficulty[diff] = {
                    "count": len(diff_results),
                    "accuracy": sum(1 for r in diff_results if r.correctness) / len(diff_results),
                    "avg_score": sum(r.score for r in diff_results) / len(diff_results)
                }

        # 按跳数分组
        by_hop_count = {}
        for hop in set(r.hop_count for r in results):
            hop_results = [r for r in results if r.hop_count == hop]
            by_hop_count[hop] = {
                "count": len(hop_results),
                "accuracy": sum(1 for r in hop_results if r.correctness) / len(hop_results),
                "avg_score": sum(r.score for r in hop_results) / len(hop_results)
            }

        # 按策略分组
        by_strategy = {}
        for strategy in set(r.retrieval_strategy for r in results):
            strat_results = [r for r in results if r.retrieval_strategy == strategy]
            by_strategy[strategy] = {
                "count": len(strat_results),
                "accuracy": sum(1 for r in strat_results if r.correctness) / len(strat_results),
                "avg_score": sum(r.score for r in strat_results) / len(strat_results)
            }

        return AccuracyReport(
            total_questions=total,
            correct_count=correct,
            accuracy=correct / total if total > 0 else 0,
            avg_score=avg_score,
            by_difficulty=by_difficulty,
            by_hop_count=by_hop_count,
            by_strategy=by_strategy,
            results=results,
            timestamp=datetime.now().isoformat()
        )

    def compare_systems(
        self,
        qa_pairs: List[Dict[str, Any]],
        system_answers: Dict[str, List[str]]
    ) -> Dict[str, AccuracyReport]:
        """
        对比多个系统的准确率

        Args:
            qa_pairs: 问答对列表
            system_answers: 各系统的回答，key为系统名，value为回答列表

        Returns:
            各系统的评测报告
        """
        reports = {}

        for system_name, answers in system_answers.items():
            logger.info(f"评测系统: {system_name}")

            # 构建完整的qa对
            full_qa_pairs = []
            for i, qa in enumerate(qa_pairs):
                full_qa_pairs.append({
                    **qa,
                    "generated_answer": answers[i] if i < len(answers) else ""
                })

            reports[system_name] = self.evaluate_batch(full_qa_pairs, system_name)

        return reports

    def generate_comparison_summary(
        self,
        reports: Dict[str, AccuracyReport]
    ) -> Dict[str, Any]:
        """
        生成系统对比摘要

        Args:
            reports: 各系统的评测报告

        Returns:
            对比摘要
        """
        summary = {
            "systems": {},
            "comparison": {},
            "improvements": {}
        }

        for name, report in reports.items():
            summary["systems"][name] = {
                "accuracy": f"{report.accuracy * 100:.1f}%",
                "avg_score": f"{report.avg_score:.3f}",
                "correct": report.correct_count,
                "total": report.total_questions
            }

        # 计算改进幅度
        if "naive_rag" in reports and "graph_rag" in reports:
            naive = reports["naive_rag"]
            graph = reports["graph_rag"]

            accuracy_improvement = (graph.accuracy - naive.accuracy) / naive.accuracy * 100
            score_improvement = (graph.avg_score - naive.avg_score) / naive.avg_score * 100

            summary["improvements"] = {
                "accuracy_improvement": f"+{accuracy_improvement:.1f}%",
                "score_improvement": f"+{score_improvement:.1f}%"
            }

            # 按难度对比
            for diff in ["simple", "medium", "complex"]:
                if diff in naive.by_difficulty and diff in graph.by_difficulty:
                    naive_acc = naive.by_difficulty[diff]["accuracy"]
                    graph_acc = graph.by_difficulty[diff]["accuracy"]
                    if naive_acc > 0:
                        improvement = (graph_acc - naive_acc) / naive_acc * 100
                        summary["comparison"][f"{diff}_improvement"] = f"+{improvement:.1f}%"

        return summary
