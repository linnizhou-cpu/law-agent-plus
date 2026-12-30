"""
Legal RAG 系统评测主脚本

整合所有评测模块，执行完整的评测流程：
1. 加载测试数据集
2. 运行 Legal RAG 系统和 Naive RAG 基线
3. 计算各项指标
4. 生成评测报告

Author: Legal RAG Team
Date: 2025-01-05
"""

import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import LegalRAGConfig
from main import LegalRAGSystem
from evaluation.baselines.naive_rag import NaiveRAG, NaiveRAGConfig
from evaluation.config import EvaluationConfig
from evaluation.metrics.accuracy_evaluator import AccuracyEvaluator
from evaluation.metrics.hallucination_detector import HallucinationDetector
from evaluation.metrics.intent_evaluator import IntentEvaluator
from evaluation.metrics.performance_profiler import PerformanceProfiler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """单条评测结果"""
    question_id: str
    question: str
    ground_truth: str
    
    # Legal RAG 结果
    legal_rag_answer: str = ""
    legal_rag_time_ms: float = 0.0
    legal_rag_tokens: int = 0
    legal_rag_strategy: str = ""
    
    # Naive RAG 结果
    naive_rag_answer: str = ""
    naive_rag_time_ms: float = 0.0
    naive_rag_tokens: int = 0
    
    # 评测指标
    legal_rag_accuracy: float = 0.0
    naive_rag_accuracy: float = 0.0
    legal_rag_hallucination: bool = False
    naive_rag_hallucination: bool = False
    
    # 元数据
    category: str = ""
    difficulty: str = ""


@dataclass
class AggregatedMetrics:
    """聚合评测指标"""
    # 准确率
    legal_rag_accuracy: float = 0.0
    naive_rag_accuracy: float = 0.0
    accuracy_improvement: float = 0.0
    
    # 幻觉率
    legal_rag_hallucination_rate: float = 0.0
    naive_rag_hallucination_rate: float = 0.0
    hallucination_reduction: float = 0.0
    
    # 意图识别
    intent_accuracy: float = 0.0
    strategy_accuracy: float = 0.0
    
    # 性能
    legal_rag_avg_time_ms: float = 0.0
    naive_rag_avg_time_ms: float = 0.0
    time_difference_ms: float = 0.0
    
    # Token 消耗
    legal_rag_avg_tokens: float = 0.0
    naive_rag_avg_tokens: float = 0.0
    token_reduction_percent: float = 0.0
    
    # 按类别统计
    accuracy_by_category: dict = field(default_factory=dict)
    accuracy_by_difficulty: dict = field(default_factory=dict)
    
    # 样本数
    total_samples: int = 0
    successful_samples: int = 0


class EvaluationRunner:
    """评测运行器"""
    
    def __init__(self, config: EvaluationConfig | None = None) -> None:
        """
        初始化评测运行器
        
        Args:
            config: 评测配置，为 None 时使用默认配置
        """
        self.config = config or EvaluationConfig()
        self.legal_rag: LegalRAGSystem | None = None
        self.naive_rag: NaiveRAG | None = None
        self.accuracy_evaluator: AccuracyEvaluator | None = None
        self.hallucination_detector: HallucinationDetector | None = None
        self.intent_evaluator: IntentEvaluator | None = None
        self.performance_profiler = PerformanceProfiler()
        
        self.results: list[EvaluationResult] = []
        self.intent_results: list[dict] = []
    
    def _load_api_key(self) -> str:
        """
        从配置文件加载 API 密钥
        
        Returns:
            str: API 密钥
        """
        import os
        
        # 先尝试环境变量
        api_key = os.environ.get("DASHSCOPE_API_KEY", "")
        if api_key:
            return api_key
        
        # 从配置文件加载
        config_path = PROJECT_ROOT.parent / "api_keys.json"
        if config_path.exists():
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
                # 尝试多个可能的键名
                api_key = (
                    config.get("aliyun-bailian", "") or
                    config.get("dashscope_api_key", "") or
                    config.get("DASHSCOPE_API_KEY", "")
                )
        
        if not api_key:
            logger.warning("未找到 API 密钥，请检查 api_keys.json 或设置 DASHSCOPE_API_KEY 环境变量")
        
        return api_key
    
    def initialize(self) -> bool:
        """
        初始化所有系统组件
        
        Returns:
            bool: 是否初始化成功
        """
        try:
            logger.info("=" * 60)
            logger.info("初始化评测系统...")
            logger.info("=" * 60)
            
            # 初始化 Legal RAG 系统
            logger.info("正在初始化 Legal RAG 系统...")
            legal_config = LegalRAGConfig()
            self.legal_rag = LegalRAGSystem(legal_config)
            if not self.legal_rag.initialize():
                raise RuntimeError("Legal RAG 初始化失败")
            logger.info("✓ Legal RAG 系统初始化成功")
            
            # 加载 API 密钥
            api_key = self._load_api_key()
            
            # 初始化 Naive RAG 基线
            logger.info("正在初始化 Naive RAG 基线系统...")
            naive_config = NaiveRAGConfig(
                milvus_host=legal_config.milvus_host,
                milvus_port=legal_config.milvus_port,
                collection_name=legal_config.milvus_collection_name,
                embedding_model=legal_config.embedding_model,
                llm_base_url=legal_config.llm_base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1",
                llm_api_key=api_key,
                llm_model=legal_config.llm_model,
                top_k=legal_config.vector_top_k
            )
            self.naive_rag = NaiveRAG(naive_config)
            if not self.naive_rag.initialize():
                raise RuntimeError("Naive RAG 初始化失败")
            logger.info("✓ Naive RAG 基线系统初始化成功")
            
            # 初始化评测器
            logger.info("正在初始化评测模块...")
            api_key = self._load_api_key()
            self.accuracy_evaluator = AccuracyEvaluator(api_key=api_key)
            self.hallucination_detector = HallucinationDetector(api_key=api_key)
            self.intent_evaluator = IntentEvaluator(self.config)
            logger.info("✓ 评测模块初始化成功")
            
            logger.info("=" * 60)
            logger.info("评测系统初始化完成")
            logger.info("=" * 60)
            return True
            
        except Exception as e:
            logger.error(f"初始化失败: {e}")
            return False
    
    def load_dataset(self, dataset_path: str) -> list[dict]:
        """
        加载测试数据集
        
        Args:
            dataset_path: 数据集路径
            
        Returns:
            list[dict]: 测试数据列表
        """
        path = Path(dataset_path)
        if not path.exists():
            logger.warning(f"数据集不存在: {dataset_path}")
            return []
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        return data.get("data", [])
    
    def run_qa_evaluation(
        self, 
        dataset_name: str,
        dataset_path: str,
        max_samples: int | None = None
    ) -> None:
        """
        运行问答评测
        
        Args:
            dataset_name: 数据集名称
            dataset_path: 数据集路径
            max_samples: 最大样本数，None 表示全部
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"开始评测: {dataset_name}")
        logger.info(f"{'='*60}")
        
        # 加载数据
        test_data = self.load_dataset(dataset_path)
        if not test_data:
            logger.warning(f"数据集为空: {dataset_path}")
            return
        
        if max_samples:
            test_data = test_data[:max_samples]
        
        logger.info(f"加载 {len(test_data)} 条测试数据")
        
        # 遍历测试数据
        for i, item in enumerate(test_data, 1):
            question_id = item.get("id", f"q_{i}")
            question = item.get("question", "")
            ground_truth = item.get("ground_truth", "")
            category = item.get("category", dataset_name)
            difficulty = item.get("difficulty", "medium")
            
            logger.info(f"\n[{i}/{len(test_data)}] {question_id}: {question[:50]}...")
            
            result = EvaluationResult(
                question_id=question_id,
                question=question,
                ground_truth=ground_truth,
                category=category,
                difficulty=difficulty
            )
            
            try:
                # 运行 Legal RAG
                legal_start = time.time()
                legal_response = self.legal_rag.query(question)
                legal_time = (time.time() - legal_start) * 1000
                
                result.legal_rag_answer = legal_response.get("answer", "")
                result.legal_rag_time_ms = legal_time
                result.legal_rag_tokens = legal_response.get("usage", {}).get(
                    "total_tokens", 0
                )
                result.legal_rag_strategy = legal_response.get("strategy", "")
                
                # 记录性能数据
                self.performance_profiler.record_token_usage(
                    prompt_tokens=legal_response.get("usage", {}).get("prompt_tokens", 0),
                    completion_tokens=legal_response.get("usage", {}).get("completion_tokens", 0)
                )
                
                logger.info(f"  Legal RAG: {legal_time:.0f}ms, {result.legal_rag_tokens} tokens")
                
            except Exception as e:
                logger.error(f"  Legal RAG 查询失败: {e}")
                result.legal_rag_answer = f"[ERROR] {e}"
            
            try:
                # 运行 Naive RAG
                naive_start = time.time()
                naive_response = self.naive_rag.query(question)
                naive_time = (time.time() - naive_start) * 1000
                
                result.naive_rag_answer = naive_response.answer
                result.naive_rag_time_ms = naive_time
                result.naive_rag_tokens = naive_response.total_tokens
                
                # 记录性能数据
                self.performance_profiler.record_token_usage(
                    prompt_tokens=naive_response.input_tokens,
                    completion_tokens=naive_response.output_tokens
                )
                
                logger.info(f"  Naive RAG: {naive_time:.0f}ms, {result.naive_rag_tokens} tokens")
                
            except Exception as e:
                logger.error(f"  Naive RAG 查询失败: {e}")
                result.naive_rag_answer = f"[ERROR] {e}"
            
            # 评估准确率
            if self.accuracy_evaluator and ground_truth:
                try:
                    legal_acc = self.accuracy_evaluator.evaluate_single(
                        question=question,
                        generated_answer=result.legal_rag_answer,
                        ground_truth=ground_truth,
                        question_id=question_id
                    )
                    result.legal_rag_accuracy = legal_acc.score
                    
                    naive_acc = self.accuracy_evaluator.evaluate_single(
                        question=question,
                        generated_answer=result.naive_rag_answer,
                        ground_truth=ground_truth,
                        question_id=question_id
                    )
                    result.naive_rag_accuracy = naive_acc.score
                    
                    logger.info(
                        f"  准确率: Legal={legal_acc.score:.2f}, "
                        f"Naive={naive_acc.score:.2f}"
                    )
                except Exception as e:
                    logger.error(f"  准确率评估失败: {e}")
            
            # 检测幻觉
            if self.hallucination_detector:
                try:
                    legal_hall = self.hallucination_detector.detect_single(
                        question=question,
                        generated_answer=result.legal_rag_answer,
                        retrieved_documents=[ground_truth],
                        question_id=question_id
                    )
                    result.legal_rag_hallucination = legal_hall.has_hallucination
                    
                    naive_hall = self.hallucination_detector.detect_single(
                        question=question,
                        generated_answer=result.naive_rag_answer,
                        retrieved_documents=[ground_truth],
                        question_id=question_id
                    )
                    result.naive_rag_hallucination = naive_hall.has_hallucination
                    
                    logger.info(
                        f"  幻觉: Legal={legal_hall.has_hallucination}, "
                        f"Naive={naive_hall.has_hallucination}"
                    )
                except Exception as e:
                    logger.error(f"  幻觉检测失败: {e}")
            
            self.results.append(result)
            
            # 避免 API 限流
            time.sleep(0.5)
    
    def run_intent_evaluation(
        self,
        dataset_path: str,
        max_samples: int | None = None
    ) -> None:
        """
        运行意图识别评测
        
        Args:
            dataset_path: 意图标注数据集路径
            max_samples: 最大样本数
        """
        logger.info(f"\n{'='*60}")
        logger.info("开始意图识别评测")
        logger.info(f"{'='*60}")
        
        # 加载数据
        test_data = self.load_dataset(dataset_path)
        if not test_data:
            logger.warning(f"数据集为空: {dataset_path}")
            return
        
        if max_samples:
            test_data = test_data[:max_samples]
        
        logger.info(f"加载 {len(test_data)} 条意图标注数据")
        
        if not self.intent_evaluator:
            logger.error("意图评测器未初始化")
            return
        
        # 获取路由器
        router = self.legal_rag.query_router if self.legal_rag else None
        if not router:
            logger.error("查询路由器未初始化")
            return
        
        # 收集预测结果
        predictions = []
        for item in test_data:
            query = item.get("query", "")
            true_category = item.get("true_category", "")
            true_strategy = item.get("true_strategy", "")
            
            try:
                # 调用路由器分析 (使用 analyze_query 方法)
                analysis = router.analyze_query(query)
                # 从 LegalQueryAnalysis 对象获取属性
                pred_category = analysis.query_category.value if hasattr(analysis.query_category, 'value') else str(analysis.query_category)
                pred_strategy = analysis.recommended_strategy.value if hasattr(analysis.recommended_strategy, 'value') else str(analysis.recommended_strategy)
                
                predictions.append({
                    "query": query,
                    "true_category": true_category,
                    "pred_category": pred_category,
                    "true_strategy": true_strategy,
                    "pred_strategy": pred_strategy
                })
                
            except Exception as e:
                logger.error(f"路由分析失败: {e}")
                predictions.append({
                    "query": query,
                    "true_category": true_category,
                    "pred_category": "error",
                    "true_strategy": true_strategy,
                    "pred_strategy": "error"
                })
        
        # 计算意图识别指标
        self.intent_results = predictions
        
        # 计算准确率
        category_correct = sum(
            1 for p in predictions 
            if p["true_category"] == p["pred_category"]
        )
        strategy_correct = sum(
            1 for p in predictions 
            if p["true_strategy"] == p["pred_strategy"]
        )
        
        total = len(predictions)
        category_acc = category_correct / total if total > 0 else 0
        strategy_acc = strategy_correct / total if total > 0 else 0
        
        logger.info(f"意图分类准确率: {category_acc:.2%} ({category_correct}/{total})")
        logger.info(f"策略选择准确率: {strategy_acc:.2%} ({strategy_correct}/{total})")
    
    def calculate_metrics(self) -> AggregatedMetrics:
        """
        计算聚合指标
        
        Returns:
            AggregatedMetrics: 聚合后的评测指标
        """
        metrics = AggregatedMetrics()
        
        if not self.results:
            return metrics
        
        valid_results = [r for r in self.results if not r.legal_rag_answer.startswith("[ERROR]")]
        metrics.total_samples = len(self.results)
        metrics.successful_samples = len(valid_results)
        
        if not valid_results:
            return metrics
        
        # 准确率
        legal_accuracies = [r.legal_rag_accuracy for r in valid_results]
        naive_accuracies = [r.naive_rag_accuracy for r in valid_results]
        
        metrics.legal_rag_accuracy = sum(legal_accuracies) / len(legal_accuracies)
        metrics.naive_rag_accuracy = sum(naive_accuracies) / len(naive_accuracies)
        metrics.accuracy_improvement = (
            (metrics.legal_rag_accuracy - metrics.naive_rag_accuracy) 
            / metrics.naive_rag_accuracy * 100
            if metrics.naive_rag_accuracy > 0 else 0
        )
        
        # 幻觉率
        legal_hall_count = sum(1 for r in valid_results if r.legal_rag_hallucination)
        naive_hall_count = sum(1 for r in valid_results if r.naive_rag_hallucination)
        
        metrics.legal_rag_hallucination_rate = legal_hall_count / len(valid_results)
        metrics.naive_rag_hallucination_rate = naive_hall_count / len(valid_results)
        metrics.hallucination_reduction = (
            (metrics.naive_rag_hallucination_rate - metrics.legal_rag_hallucination_rate)
            / metrics.naive_rag_hallucination_rate * 100
            if metrics.naive_rag_hallucination_rate > 0 else 0
        )
        
        # 意图识别
        if self.intent_results:
            total = len(self.intent_results)
            cat_correct = sum(
                1 for p in self.intent_results 
                if p["true_category"] == p["pred_category"]
            )
            strat_correct = sum(
                1 for p in self.intent_results 
                if p["true_strategy"] == p["pred_strategy"]
            )
            metrics.intent_accuracy = cat_correct / total
            metrics.strategy_accuracy = strat_correct / total
        
        # 性能
        legal_times = [r.legal_rag_time_ms for r in valid_results]
        naive_times = [r.naive_rag_time_ms for r in valid_results]
        
        metrics.legal_rag_avg_time_ms = sum(legal_times) / len(legal_times)
        metrics.naive_rag_avg_time_ms = sum(naive_times) / len(naive_times)
        metrics.time_difference_ms = (
            metrics.naive_rag_avg_time_ms - metrics.legal_rag_avg_time_ms
        )
        
        # Token 消耗
        legal_tokens = [r.legal_rag_tokens for r in valid_results]
        naive_tokens = [r.naive_rag_tokens for r in valid_results]
        
        metrics.legal_rag_avg_tokens = sum(legal_tokens) / len(legal_tokens)
        metrics.naive_rag_avg_tokens = sum(naive_tokens) / len(naive_tokens)
        metrics.token_reduction_percent = (
            (metrics.naive_rag_avg_tokens - metrics.legal_rag_avg_tokens)
            / metrics.naive_rag_avg_tokens * 100
            if metrics.naive_rag_avg_tokens > 0 else 0
        )
        
        # 按类别统计
        categories = set(r.category for r in valid_results)
        for cat in categories:
            cat_results = [r for r in valid_results if r.category == cat]
            if cat_results:
                cat_acc = sum(r.legal_rag_accuracy for r in cat_results) / len(cat_results)
                metrics.accuracy_by_category[cat] = cat_acc
        
        # 按难度统计
        difficulties = set(r.difficulty for r in valid_results)
        for diff in difficulties:
            diff_results = [r for r in valid_results if r.difficulty == diff]
            if diff_results:
                diff_acc = sum(r.legal_rag_accuracy for r in diff_results) / len(diff_results)
                metrics.accuracy_by_difficulty[diff] = diff_acc
        
        return metrics
    
    def run_full_evaluation(
        self,
        max_samples_per_dataset: int | None = None
    ) -> AggregatedMetrics:
        """
        运行完整评测流程
        
        Args:
            max_samples_per_dataset: 每个数据集的最大样本数
            
        Returns:
            AggregatedMetrics: 聚合评测指标
        """
        datasets_dir = Path(self.config.datasets_dir)
        
        # 运行问答评测
        qa_datasets = [
            ("provision_qa", datasets_dir / "provision_qa.json"),
            ("case_qa", datasets_dir / "case_qa.json"),
            ("multi_hop_qa", datasets_dir / "multi_hop_qa.json"),
        ]
        
        for name, path in qa_datasets:
            if path.exists():
                self.run_qa_evaluation(
                    dataset_name=name,
                    dataset_path=str(path),
                    max_samples=max_samples_per_dataset
                )
        
        # 运行意图评测
        intent_path = datasets_dir / "intent_labels.json"
        if intent_path.exists():
            self.run_intent_evaluation(
                dataset_path=str(intent_path),
                max_samples=max_samples_per_dataset
            )
        
        # 计算聚合指标
        metrics = self.calculate_metrics()
        
        return metrics
    
    def save_results(self, output_dir: str | None = None) -> str:
        """
        保存评测结果
        
        Args:
            output_dir: 输出目录
            
        Returns:
            str: 结果文件路径
        """
        output_path = Path(output_dir or self.config.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存详细结果
        details_file = output_path / f"evaluation_details_{timestamp}.json"
        with open(details_file, "w", encoding="utf-8") as f:
            json.dump(
                [asdict(r) for r in self.results],
                f,
                ensure_ascii=False,
                indent=2
            )
        
        # 保存聚合指标
        metrics = self.calculate_metrics()
        metrics_file = output_path / f"evaluation_metrics_{timestamp}.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(asdict(metrics), f, ensure_ascii=False, indent=2)
        
        # 保存意图评测结果
        if self.intent_results:
            intent_file = output_path / f"intent_results_{timestamp}.json"
            with open(intent_file, "w", encoding="utf-8") as f:
                json.dump(self.intent_results, f, ensure_ascii=False, indent=2)
        
        # 保存性能报告（使用已收集的数据）
        perf_report = {
            "summary": {
                "legal_rag_avg_ms": sum(r.legal_rag_time_ms for r in self.results) / max(len(self.results), 1),
                "naive_rag_avg_ms": sum(r.naive_rag_time_ms for r in self.results) / max(len(self.results), 1),
                "legal_rag_avg_tokens": sum(r.legal_rag_tokens for r in self.results) / max(len(self.results), 1),
                "naive_rag_avg_tokens": sum(r.naive_rag_tokens for r in self.results) / max(len(self.results), 1),
            },
            "details": [asdict(r) for r in self.results]
        }
        perf_file = output_path / f"performance_report_{timestamp}.json"
        with open(perf_file, "w", encoding="utf-8") as f:
            json.dump(perf_report, f, ensure_ascii=False, indent=2)
        
        logger.info(f"评测结果已保存到: {output_path}")
        return str(metrics_file)
    
    def cleanup(self) -> None:
        """清理资源"""
        if self.naive_rag:
            self.naive_rag.close()
        logger.info("评测系统资源已清理")


def main() -> None:
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Legal RAG 系统评测")
    parser.add_argument(
        "--max-samples", 
        type=int, 
        default=None,
        help="每个数据集的最大样本数"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="输出目录"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="快速评测模式（每个数据集仅5条）"
    )
    args = parser.parse_args()
    
    # 配置
    config = EvaluationConfig()
    
    # 初始化运行器
    runner = EvaluationRunner(config)
    
    try:
        # 初始化系统
        if not runner.initialize():
            logger.error("系统初始化失败，退出")
            sys.exit(1)
        
        # 确定样本数
        max_samples = args.max_samples
        if args.quick:
            max_samples = 5
            logger.info("快速评测模式：每个数据集仅评测 5 条")
        
        # 运行评测
        metrics = runner.run_full_evaluation(max_samples_per_dataset=max_samples)
        
        # 打印结果摘要
        print("\n" + "=" * 60)
        print("评测结果摘要")
        print("=" * 60)
        print(f"总样本数: {metrics.total_samples}")
        print(f"成功样本数: {metrics.successful_samples}")
        print()
        print("【准确率】")
        print(f"  Legal RAG: {metrics.legal_rag_accuracy:.2%}")
        print(f"  Naive RAG: {metrics.naive_rag_accuracy:.2%}")
        print(f"  提升: {metrics.accuracy_improvement:+.1f}%")
        print()
        print("【幻觉率】")
        print(f"  Legal RAG: {metrics.legal_rag_hallucination_rate:.2%}")
        print(f"  Naive RAG: {metrics.naive_rag_hallucination_rate:.2%}")
        print(f"  降低: {metrics.hallucination_reduction:.1f}%")
        print()
        print("【意图识别】")
        print(f"  分类准确率: {metrics.intent_accuracy:.2%}")
        print(f"  策略准确率: {metrics.strategy_accuracy:.2%}")
        print()
        print("【性能】")
        print(f"  Legal RAG 平均耗时: {metrics.legal_rag_avg_time_ms:.0f}ms")
        print(f"  Naive RAG 平均耗时: {metrics.naive_rag_avg_time_ms:.0f}ms")
        print(f"  耗时差异: {metrics.time_difference_ms:+.0f}ms")
        print()
        print("【Token 消耗】")
        print(f"  Legal RAG 平均: {metrics.legal_rag_avg_tokens:.0f}")
        print(f"  Naive RAG 平均: {metrics.naive_rag_avg_tokens:.0f}")
        print(f"  节省: {metrics.token_reduction_percent:.1f}%")
        print("=" * 60)
        
        # 保存结果
        runner.save_results(args.output_dir)
        
    except KeyboardInterrupt:
        logger.info("评测被用户中断")
    except Exception as e:
        logger.error(f"评测过程出错: {e}")
        raise
    finally:
        runner.cleanup()


if __name__ == "__main__":
    main()
