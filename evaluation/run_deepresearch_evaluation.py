#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepResearch 模块专项评测脚本

评测 DeepResearch 深度研究模块在多跳推理问题上的性能，
并与标准检索（standard_forced 基线）进行对比。

评测指标：
1. 多跳推理成功率（关键词覆盖，vs 标准检索基线）
2. 准确率对比（LLM-as-Judge，0-1 评分）
3. 幻觉率对比（规则 + LLM 双重检测）
4. 平均研究轮次（反映迭代深化效率）
5. 推理链完整度（reasoning_path 覆盖率）
6. 响应时间对比（并行 vs 串行）
7. 覆盖度评分（coverage_score）

参考 Qwen-Agent DeepPlanning Benchmark 评测体系。

作者: Anthony
日期: 2026-04
版本: v2.0.0
"""

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

DATASETS_DIR = PROJECT_ROOT / "evaluation" / "datasets"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
REPORTS_DIR = PROJECT_ROOT / "evaluation" / "reports"


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class SingleResult:
    """单道题目的评测结果"""
    question_id: str
    question: str
    hop_count: int
    ground_truth: str

    # DeepResearch 结果
    dr_answer: str = ""
    dr_reasoning_path: List[str] = field(default_factory=list)
    dr_coverage_score: float = 0.0
    dr_research_cycles: int = 0
    dr_elapsed_seconds: float = 0.0
    dr_success: bool = False

    # 基线（standard_forced 标准检索）结果
    baseline_answer: str = ""
    baseline_elapsed_seconds: float = 0.0
    baseline_success: bool = False

    # 基础指标（关键词覆盖）
    reasoning_path_completeness: float = 0.0  # 推理链完整度 [0,1]
    answer_keyword_coverage: float = 0.0      # 关键词覆盖率 [0,1]

    # 准确率（LLM-as-Judge）
    dr_accuracy_score: float = 0.0
    dr_accuracy_correct: bool = False
    dr_relevance_score: float = 0.0
    dr_completeness_score: float = 0.0
    dr_factual_score: float = 0.0
    baseline_accuracy_score: float = 0.0
    baseline_accuracy_correct: bool = False

    # 幻觉检测
    dr_hallucination_rate: float = 0.0
    dr_has_hallucination: bool = False
    dr_hallucination_count: int = 0
    baseline_hallucination_rate: float = 0.0
    baseline_has_hallucination: bool = False
    baseline_hallucination_count: int = 0

    notes: str = ""


@dataclass
class EvaluationReport:
    """完整评测报告"""
    eval_id: str
    created_at: str
    dataset_version: str
    total_questions: int

    # -------------------------------------------------------------------------
    # 多跳推理成功率（关键词覆盖）
    # -------------------------------------------------------------------------
    hop2_dr_success_rate: float = 0.0
    hop2_baseline_success_rate: float = 0.0
    hop3_dr_success_rate: float = 0.0
    hop3_baseline_success_rate: float = 0.0

    overall_dr_success_rate: float = 0.0
    overall_baseline_success_rate: float = 0.0

    # -------------------------------------------------------------------------
    # 深度研究固有指标
    # -------------------------------------------------------------------------
    avg_research_cycles: float = 0.0
    avg_coverage_score: float = 0.0
    avg_reasoning_path_completeness: float = 0.0
    avg_dr_elapsed_seconds: float = 0.0
    avg_baseline_elapsed_seconds: float = 0.0

    # -------------------------------------------------------------------------
    # 准确率对比（LLM-as-Judge）
    # -------------------------------------------------------------------------
    llm_eval_enabled: bool = False

    overall_dr_accuracy: float = 0.0
    overall_baseline_accuracy: float = 0.0
    accuracy_improvement: float = 0.0        # DR - baseline

    hop2_dr_accuracy: float = 0.0
    hop2_baseline_accuracy: float = 0.0
    hop3_dr_accuracy: float = 0.0
    hop3_baseline_accuracy: float = 0.0

    avg_dr_relevance: float = 0.0
    avg_dr_completeness: float = 0.0
    avg_dr_factual: float = 0.0

    # -------------------------------------------------------------------------
    # 幻觉率对比
    # -------------------------------------------------------------------------
    overall_dr_hallucination_rate: float = 0.0
    overall_baseline_hallucination_rate: float = 0.0
    hallucination_reduction: float = 0.0     # baseline - DR（正值表示 DR 幻觉更少）

    hop2_dr_hallucination_rate: float = 0.0
    hop2_baseline_hallucination_rate: float = 0.0
    hop3_dr_hallucination_rate: float = 0.0
    hop3_baseline_hallucination_rate: float = 0.0

    # -------------------------------------------------------------------------
    # 详细结果
    # -------------------------------------------------------------------------
    results: List[SingleResult] = field(default_factory=list)


# =============================================================================
# 评测器
# =============================================================================

class DeepResearchEvaluator:
    """
    DeepResearch 模块专项评测器

    对 multi_hop_qa.json 中的多跳题目分别运行：
    - DeepResearch 深度研究模式（mode="deep_research"）
    - 标准检索基线（mode="standard_forced"，跳过复杂度路由）

    计算三类指标并对比：
    1. 关键词覆盖率（成功率）
    2. LLM-as-Judge 准确率（relevance / completeness / factual）
    3. 幻觉率（规则检测 + LLM 深度检测）

    性能目标（来自升级方案）：
    - 2跳推理成功率 ≥ 85%
    - 3跳推理成功率 ≥ 70%
    - 推理链完整度 ≥ 80%
    """

    SUCCESS_THRESHOLD = 0.5   # 关键词覆盖率阈值：>=此值视为成功

    def __init__(
        self,
        legal_rag_system: Any,
        dataset_path: Optional[Path] = None,
        max_questions: Optional[int] = None,
        enable_llm_eval: bool = True,
        api_key: str = "",
    ) -> None:
        """
        初始化评测器

        Args:
            legal_rag_system: LegalRAGGraphApp 实例（含 DeepResearch 能力）
            dataset_path: 测试集路径，默认 evaluation/datasets/multi_hop_qa.json
            max_questions: 最多评测题数（调试用），None 表示全部
            enable_llm_eval: 是否启用 LLM-as-Judge 准确率和幻觉率评测
            api_key: DashScope API 密钥，留空则自动从环境变量/文件读取
        """
        self.system = legal_rag_system
        self.dataset_path = dataset_path or (DATASETS_DIR / "multi_hop_qa.json")
        self.max_questions = max_questions
        self.enable_llm_eval = enable_llm_eval

        # 初始化 LLM 评测器（仅在启用时）
        self._accuracy_evaluator = None
        self._hallucination_detector = None
        if enable_llm_eval:
            self._setup_llm_evaluators(api_key)

    # -------------------------------------------------------------------------
    # API 密钥加载
    # -------------------------------------------------------------------------

    @staticmethod
    def _load_api_key() -> str:
        """从环境变量或 api_keys.json 文件加载 DashScope API 密钥"""
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")
        if api_key:
            return api_key

        config_path = PROJECT_ROOT.parent / "api_keys.json"
        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config = json.load(f)
                api_key = (
                    config.get("dashscope", "") or
                    config.get("dashscope_api_key", "") or
                    config.get("DASHSCOPE_API_KEY", "")
                )
            except Exception:
                pass

        if not api_key:
            logger.warning("未找到 API 密钥，请设置 DASHSCOPE_API_KEY 环境变量或创建 api_keys.json")
        return api_key

    # -------------------------------------------------------------------------
    # LLM 评测器初始化
    # -------------------------------------------------------------------------

    def _setup_llm_evaluators(self, api_key: str) -> None:
        """初始化准确率评测器和幻觉检测器"""
        from evaluation.metrics.accuracy_evaluator import AccuracyEvaluator
        from evaluation.metrics.hallucination_detector import HallucinationDetector

        key = api_key or self._load_api_key()
        if not key:
            logger.warning("缺少 API 密钥，LLM 评测已禁用")
            self.enable_llm_eval = False
            return

        base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        self._accuracy_evaluator = AccuracyEvaluator(
            api_key=key,
            base_url=base_url,
            model="qwen-plus",
            temperature=0.1,
            score_threshold=0.7,
        )
        self._hallucination_detector = HallucinationDetector(
            api_key=key,
            base_url=base_url,
            model="qwen-plus",
            temperature=0.1,
            strict_mode=True,
        )
        logger.info("LLM 准确率评测器和幻觉检测器初始化完成")

    def run(self) -> EvaluationReport:
        """
        执行完整评测流程

        Returns:
            EvaluationReport 完整评测报告
        """
        dataset = self._load_dataset()
        questions = dataset.get("data", [])
        if self.max_questions:
            questions = questions[: self.max_questions]

        eval_id = f"deepresearch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        llm_tag = " [含LLM评测]" if self.enable_llm_eval else " [仅关键词]"
        logger.info(
            "开始 DeepResearch 评测%s [eval_id=%s, 共%d题]",
            llm_tag, eval_id, len(questions),
        )

        results: List[SingleResult] = []
        for i, q in enumerate(questions):
            logger.info(
                "[%d/%d] 评测题目 %s (hop=%d)",
                i + 1, len(questions), q["id"], q.get("hop_count", 2),
            )
            result = self._evaluate_single(q)
            results.append(result)

        report = self._aggregate(eval_id, dataset.get("version", "unknown"), results)
        self._save_report(eval_id, report)
        self._print_summary(report)
        return report

    # -------------------------------------------------------------------------
    # 内部方法
    # -------------------------------------------------------------------------

    def _load_dataset(self) -> Dict[str, Any]:
        """加载多跳推理测试集"""
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"测试集不存在: {self.dataset_path}")
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _evaluate_single(self, question: Dict[str, Any]) -> SingleResult:
        """评测单道题目（DeepResearch + 基线各运行一次）"""
        qid = question["id"]
        q_text = question["question"]
        ground_truth = question["ground_truth"]
        hop_count = question.get("hop_count", 2)
        key_points: List[str] = question.get("key_points", [])

        result = SingleResult(
            question_id=qid,
            question=q_text,
            hop_count=hop_count,
            ground_truth=ground_truth,
        )

        # --- DeepResearch 模式 ---
        dr_documents: List[str] = []
        try:
            t0 = time.monotonic()
            dr_output = self.system.query(q_text, mode="deep_research")
            result.dr_elapsed_seconds = time.monotonic() - t0
            result.dr_answer = dr_output.get("answer", "")
            result.dr_reasoning_path = dr_output.get("reasoning_path", [])
            result.dr_coverage_score = float(dr_output.get("coverage_score") or 0.0)
            result.dr_research_cycles = int(dr_output.get("research_cycles") or 0)
            # 提取检索文档文本（供幻觉检测使用）
            dr_documents = self._extract_doc_texts(dr_output)
        except Exception as exc:
            logger.warning("[%s] DeepResearch 执行异常: %s", qid, exc)
            result.notes += f"DR异常: {exc}; "

        # --- 基线模式（standard_forced：绕过复杂度路由，强制标准检索） ---
        baseline_documents: List[str] = []
        try:
            t0 = time.monotonic()
            baseline_output = self.system.query(q_text, mode="standard_forced")
            result.baseline_elapsed_seconds = time.monotonic() - t0
            result.baseline_answer = baseline_output.get("answer", "")
            baseline_documents = self._extract_doc_texts(baseline_output)
        except Exception as exc:
            logger.warning("[%s] 基线执行异常: %s", qid, exc)
            result.notes += f"基线异常: {exc}; "

        # --- 关键词覆盖率 ---
        result.answer_keyword_coverage = self._keyword_coverage(result.dr_answer, key_points)
        result.reasoning_path_completeness = self._path_completeness(
            result.dr_reasoning_path, question.get("reasoning_path", "")
        )
        result.dr_success = result.answer_keyword_coverage >= self.SUCCESS_THRESHOLD
        result.baseline_success = (
            self._keyword_coverage(result.baseline_answer, key_points) >= self.SUCCESS_THRESHOLD
        )

        # --- LLM-as-Judge 准确率 ---
        if self.enable_llm_eval and self._accuracy_evaluator and ground_truth:
            self._run_accuracy_eval(result, qid, q_text, ground_truth, hop_count)

        # --- 幻觉检测 ---
        if self.enable_llm_eval and self._hallucination_detector:
            self._run_hallucination_eval(
                result, qid, q_text, dr_documents, baseline_documents
            )

        return result

    @staticmethod
    def _extract_doc_texts(output: Dict[str, Any]) -> List[str]:
        """从查询输出中提取纯文本文档列表（供幻觉检测使用）"""
        docs = output.get("documents", [])
        texts: List[str] = []
        for doc in docs:
            if isinstance(doc, dict):
                texts.append(doc.get("content", ""))
            elif isinstance(doc, str):
                texts.append(doc)
        return [t for t in texts if t]

    def _run_accuracy_eval(
        self,
        result: SingleResult,
        qid: str,
        question: str,
        ground_truth: str,
        hop_count: int,
    ) -> None:
        """运行 LLM-as-Judge 准确率评测（DeepResearch 和基线各一次）"""
        difficulty = "complex" if hop_count >= 3 else "medium"

        # DeepResearch 准确率
        if result.dr_answer:
            try:
                dr_acc = self._accuracy_evaluator.evaluate_single(
                    question=question,
                    ground_truth=ground_truth,
                    generated_answer=result.dr_answer,
                    question_id=qid,
                    difficulty=difficulty,
                    hop_count=hop_count,
                    retrieval_strategy="deep_research",
                )
                result.dr_accuracy_score = dr_acc.score
                result.dr_accuracy_correct = dr_acc.correctness
                result.dr_relevance_score = dr_acc.relevance_score
                result.dr_completeness_score = dr_acc.completeness_score
                result.dr_factual_score = dr_acc.factual_score
            except Exception as exc:
                logger.warning("[%s] DR 准确率评测异常: %s", qid, exc)

        # 基线准确率
        if result.baseline_answer:
            try:
                bl_acc = self._accuracy_evaluator.evaluate_single(
                    question=question,
                    ground_truth=ground_truth,
                    generated_answer=result.baseline_answer,
                    question_id=qid,
                    difficulty=difficulty,
                    hop_count=hop_count,
                    retrieval_strategy="standard_forced",
                )
                result.baseline_accuracy_score = bl_acc.score
                result.baseline_accuracy_correct = bl_acc.correctness
            except Exception as exc:
                logger.warning("[%s] 基线准确率评测异常: %s", qid, exc)

    def _run_hallucination_eval(
        self,
        result: SingleResult,
        qid: str,
        question: str,
        dr_documents: List[str],
        baseline_documents: List[str],
    ) -> None:
        """运行幻觉检测（DeepResearch 和基线各一次）"""
        # DeepResearch 幻觉检测
        if result.dr_answer:
            try:
                dr_hal = self._hallucination_detector.detect_single(
                    question=question,
                    generated_answer=result.dr_answer,
                    retrieved_documents=dr_documents,
                    question_id=qid,
                )
                result.dr_has_hallucination = dr_hal.has_hallucination
                result.dr_hallucination_count = dr_hal.hallucination_count
                result.dr_hallucination_rate = dr_hal.hallucination_rate
            except Exception as exc:
                logger.warning("[%s] DR 幻觉检测异常: %s", qid, exc)

        # 基线幻觉检测
        if result.baseline_answer:
            try:
                bl_hal = self._hallucination_detector.detect_single(
                    question=question,
                    generated_answer=result.baseline_answer,
                    retrieved_documents=baseline_documents,
                    question_id=qid,
                )
                result.baseline_has_hallucination = bl_hal.has_hallucination
                result.baseline_hallucination_count = bl_hal.hallucination_count
                result.baseline_hallucination_rate = bl_hal.hallucination_rate
            except Exception as exc:
                logger.warning("[%s] 基线幻觉检测异常: %s", qid, exc)

    @staticmethod
    def _keyword_coverage(answer: str, key_points: List[str]) -> float:
        """计算答案对关键词的覆盖率"""
        if not key_points or not answer:
            return 0.0
        hits = sum(1 for kp in key_points if kp in answer)
        return hits / len(key_points)

    @staticmethod
    def _path_completeness(
        actual_path: List[str],
        expected_path_str: str,
    ) -> float:
        """
        计算推理链完整度

        使用简化评估：actual_path 步骤数 / expected 步骤数
        （expected_path_str 格式如 "A → B → C"）
        """
        if not expected_path_str:
            return 1.0 if actual_path else 0.0
        expected_steps = len(expected_path_str.split("→"))
        if expected_steps == 0:
            return 0.0
        actual_steps = min(len(actual_path), expected_steps)
        return actual_steps / expected_steps

    def _aggregate(
        self,
        eval_id: str,
        dataset_version: str,
        results: List[SingleResult],
    ) -> EvaluationReport:
        """汇总评测结果，计算各项指标"""
        hop2 = [r for r in results if r.hop_count == 2]
        hop3 = [r for r in results if r.hop_count == 3]

        def safe_mean(lst: List[float]) -> float:
            return sum(lst) / len(lst) if lst else 0.0

        # 基础指标（关键词覆盖）
        hop2_dr_success = safe_mean([1.0 if r.dr_success else 0.0 for r in hop2])
        hop2_bl_success = safe_mean([1.0 if r.baseline_success else 0.0 for r in hop2])
        hop3_dr_success = safe_mean([1.0 if r.dr_success else 0.0 for r in hop3])
        hop3_bl_success = safe_mean([1.0 if r.baseline_success else 0.0 for r in hop3])

        # 准确率（LLM-as-Judge）
        overall_dr_acc = safe_mean([r.dr_accuracy_score for r in results])
        overall_bl_acc = safe_mean([r.baseline_accuracy_score for r in results])
        hop2_dr_acc = safe_mean([r.dr_accuracy_score for r in hop2])
        hop2_bl_acc = safe_mean([r.baseline_accuracy_score for r in hop2])
        hop3_dr_acc = safe_mean([r.dr_accuracy_score for r in hop3])
        hop3_bl_acc = safe_mean([r.baseline_accuracy_score for r in hop3])

        # 幻觉率
        overall_dr_hal = safe_mean([r.dr_hallucination_rate for r in results])
        overall_bl_hal = safe_mean([r.baseline_hallucination_rate for r in results])
        hop2_dr_hal = safe_mean([r.dr_hallucination_rate for r in hop2])
        hop2_bl_hal = safe_mean([r.baseline_hallucination_rate for r in hop2])
        hop3_dr_hal = safe_mean([r.dr_hallucination_rate for r in hop3])
        hop3_bl_hal = safe_mean([r.baseline_hallucination_rate for r in hop3])

        return EvaluationReport(
            eval_id=eval_id,
            created_at=datetime.now().isoformat(),
            dataset_version=dataset_version,
            total_questions=len(results),
            # 关键词成功率
            hop2_dr_success_rate=hop2_dr_success,
            hop2_baseline_success_rate=hop2_bl_success,
            hop3_dr_success_rate=hop3_dr_success,
            hop3_baseline_success_rate=hop3_bl_success,
            overall_dr_success_rate=safe_mean([1.0 if r.dr_success else 0.0 for r in results]),
            overall_baseline_success_rate=safe_mean([1.0 if r.baseline_success else 0.0 for r in results]),
            # 深度研究固有指标
            avg_research_cycles=safe_mean([float(r.dr_research_cycles) for r in results]),
            avg_coverage_score=safe_mean([r.dr_coverage_score for r in results]),
            avg_reasoning_path_completeness=safe_mean([r.reasoning_path_completeness for r in results]),
            avg_dr_elapsed_seconds=safe_mean([r.dr_elapsed_seconds for r in results]),
            avg_baseline_elapsed_seconds=safe_mean([r.baseline_elapsed_seconds for r in results]),
            # LLM 准确率
            llm_eval_enabled=self.enable_llm_eval,
            overall_dr_accuracy=overall_dr_acc,
            overall_baseline_accuracy=overall_bl_acc,
            accuracy_improvement=overall_dr_acc - overall_bl_acc,
            hop2_dr_accuracy=hop2_dr_acc,
            hop2_baseline_accuracy=hop2_bl_acc,
            hop3_dr_accuracy=hop3_dr_acc,
            hop3_baseline_accuracy=hop3_bl_acc,
            avg_dr_relevance=safe_mean([r.dr_relevance_score for r in results]),
            avg_dr_completeness=safe_mean([r.dr_completeness_score for r in results]),
            avg_dr_factual=safe_mean([r.dr_factual_score for r in results]),
            # 幻觉率
            overall_dr_hallucination_rate=overall_dr_hal,
            overall_baseline_hallucination_rate=overall_bl_hal,
            hallucination_reduction=overall_bl_hal - overall_dr_hal,
            hop2_dr_hallucination_rate=hop2_dr_hal,
            hop2_baseline_hallucination_rate=hop2_bl_hal,
            hop3_dr_hallucination_rate=hop3_dr_hal,
            hop3_baseline_hallucination_rate=hop3_bl_hal,
            results=results,
        )

    def _save_report(self, eval_id: str, report: EvaluationReport) -> None:
        """保存评测报告为 JSON"""
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        output_path = RESULTS_DIR / f"deepresearch_{eval_id}.json"

        # 将 dataclass 转为可序列化字典
        data = asdict(report)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info("评测报告已保存: %s", output_path)

    @staticmethod
    def _print_summary(report: EvaluationReport) -> None:
        """打印评测摘要"""
        sep = "=" * 65
        print(f"\n{sep}")
        print("DeepResearch 评测报告摘要")
        print(sep)
        print(f"评测ID       : {report.eval_id}")
        print(f"评测时间     : {report.created_at}")
        print(f"题目总数     : {report.total_questions}")
        print(f"LLM精评      : {'已启用' if report.llm_eval_enabled else '未启用（仅关键词）'}")

        print()
        print("【多跳推理成功率（关键词覆盖）】")
        print(f"  2跳 - DeepResearch : {report.hop2_dr_success_rate:.1%}  (目标 ≥ 85%)")
        print(f"  2跳 - 标准检索基线 : {report.hop2_baseline_success_rate:.1%}")
        print(f"  3跳 - DeepResearch : {report.hop3_dr_success_rate:.1%}  (目标 ≥ 70%)")
        print(f"  3跳 - 标准检索基线 : {report.hop3_baseline_success_rate:.1%}")

        if report.llm_eval_enabled:
            print()
            print("【准确率对比（LLM-as-Judge，0-1分）】")
            improvement_sign = "+" if report.accuracy_improvement >= 0 else ""
            print(
                f"  整体 - DeepResearch : {report.overall_dr_accuracy:.3f}  "
                f"基线: {report.overall_baseline_accuracy:.3f}  "
                f"提升: {improvement_sign}{report.accuracy_improvement:.3f}"
            )
            print(
                f"  2跳  - DeepResearch : {report.hop2_dr_accuracy:.3f}  "
                f"基线: {report.hop2_baseline_accuracy:.3f}"
            )
            print(
                f"  3跳  - DeepResearch : {report.hop3_dr_accuracy:.3f}  "
                f"基线: {report.hop3_baseline_accuracy:.3f}"
            )
            print(f"  DR 相关性均值  : {report.avg_dr_relevance:.3f}")
            print(f"  DR 完整性均值  : {report.avg_dr_completeness:.3f}")
            print(f"  DR 事实准确均值: {report.avg_dr_factual:.3f}")

            print()
            print("【幻觉率对比（越低越好）】")
            reduction_sign = "+" if report.hallucination_reduction >= 0 else ""
            print(
                f"  整体 - DeepResearch : {report.overall_dr_hallucination_rate:.1%}  "
                f"基线: {report.overall_baseline_hallucination_rate:.1%}  "
                f"降低: {reduction_sign}{report.hallucination_reduction:.1%}"
            )
            print(
                f"  2跳  - DeepResearch : {report.hop2_dr_hallucination_rate:.1%}  "
                f"基线: {report.hop2_baseline_hallucination_rate:.1%}"
            )
            print(
                f"  3跳  - DeepResearch : {report.hop3_dr_hallucination_rate:.1%}  "
                f"基线: {report.hop3_baseline_hallucination_rate:.1%}"
            )

        print()
        print("【深度研究指标】")
        print(f"  平均研究轮次       : {report.avg_research_cycles:.2f}")
        print(f"  平均覆盖度评分     : {report.avg_coverage_score:.3f}")
        print(f"  推理链完整度       : {report.avg_reasoning_path_completeness:.1%}  (目标 ≥ 80%)")

        print()
        print("【响应时间对比】")
        print(f"  DeepResearch 平均  : {report.avg_dr_elapsed_seconds:.2f}s")
        print(f"  标准检索基线平均   : {report.avg_baseline_elapsed_seconds:.2f}s")
        print(f"{sep}\n")


# =============================================================================
# 主程序入口
# =============================================================================

def main() -> None:
    """运行 DeepResearch 评测"""
    import argparse

    parser = argparse.ArgumentParser(description="DeepResearch 模块评测（含准确率/幻觉率对比）")
    parser.add_argument("--max-questions", type=int, default=None, help="最多评测题数（调试用）")
    parser.add_argument("--dataset", type=str, default=None, help="自定义测试集路径")
    parser.add_argument(
        "--no-llm-eval",
        action="store_true",
        default=False,
        help="禁用 LLM-as-Judge 准确率和幻觉率评测（只做关键词覆盖）",
    )
    parser.add_argument("--api-key", type=str, default="", help="DashScope API 密钥（可选，优先级高于环境变量）")
    args = parser.parse_args()

    # 延迟导入（避免启动时加载所有依赖）
    try:
        from config import LegalRAGConfig
        from main_graph import LegalRAGGraphApp

        config = LegalRAGConfig()
        system = LegalRAGGraphApp(config)
        system.initialize()

        dataset_path = Path(args.dataset) if args.dataset else None
        evaluator = DeepResearchEvaluator(
            legal_rag_system=system,
            dataset_path=dataset_path,
            max_questions=args.max_questions,
            enable_llm_eval=not args.no_llm_eval,
            api_key=args.api_key,
        )
        evaluator.run()
    except ImportError as exc:
        logger.error("导入系统失败，请确认依赖已安装: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
