#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepResearch 模块单元测试

使用 Mock 对象独立验证各组件逻辑，无需 Milvus / Neo4j / LLM 服务。

测试覆盖：
1. DeepResearchPlanner    — 任务规划 + LLM解析 + 回退策略
2. SubAgentRunner         — 并行执行 + 依赖调度 + 错误处理
3. CoverageEvaluator      — 覆盖度评估 + 启发式兜底
4. KnowledgeSynthesizer   — 结果合并 + 去重 + LLM合成
5. ResearchCoordinator    — 迭代循环 + 覆盖度驱动 + max_cycles限制
6. DeepResearchMemory     — 缓存读写 + TTL过期 + 推理路径记录
7. state/legal_state      — 新增 DeepResearch 字段
8. workflows/conditional_routing — 新增路由逻辑

作者: Anthony
日期: 2026-04
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from deepresearch.planner import DeepResearchPlanner, ResearchTask, ResearchPlan
from deepresearch.sub_agent_runner import SubAgentRunner, ResearchResult, build_default_executor_map
from deepresearch.coverage_evaluator import CoverageEvaluator, CoverageReport
from deepresearch.knowledge_synthesizer import KnowledgeSynthesizer, SynthesizedKnowledge
from deepresearch.research_coordinator import ResearchCoordinator, ResearchSession
from memory.memory_manager import DeepResearchMemory
from state.legal_state import create_initial_state, LegalRAGState
from workflows.conditional_routing import route_from_analysis, route_from_deep_research


# =============================================================================
# 辅助工厂函数
# =============================================================================

def _make_llm_client(json_response: str) -> MagicMock:
    """构造一个返回固定 JSON 的 Mock LLM 客户端"""
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = json_response
    client.chat.completions.create.return_value.choices = [choice]
    return client


def _make_result(
    task_id: str = "task_1",
    task_type: str = ResearchTask.TYPE_PROVISION_LOOKUP,
    query: str = "测试查询",
    docs: int = 3,
    success: bool = True,
) -> ResearchResult:
    """构造一个测试用 ResearchResult"""
    documents = [
        {"text": f"文档{i}内容 - 民法典第{i}条", "doc_type": "provision", "score": 0.9 - i * 0.1}
        for i in range(docs)
    ]
    return ResearchResult(
        task_id=task_id,
        task_type=task_type,
        query=query,
        documents=documents,
        provisions=documents if task_type == ResearchTask.TYPE_PROVISION_LOOKUP else [],
        success=success,
    )


# =============================================================================
# 1. DeepResearchPlanner 测试
# =============================================================================

class TestDeepResearchPlanner(unittest.TestCase):
    """DeepResearchPlanner 单元测试"""

    def _make_planner(self, task_json: str) -> DeepResearchPlanner:
        return DeepResearchPlanner(
            llm_client=_make_llm_client(f"```json\n{task_json}\n```"),
            max_tasks=5,
        )

    def test_plan_returns_research_plan(self):
        """plan() 应返回包含子任务的 ResearchPlan"""
        task_json = json.dumps([
            {
                "task_id": "task_1",
                "task_type": "provision_lookup",
                "description": "检索隐私权相关法条",
                "query": "民法典隐私权",
                "priority": 1,
                "depends_on": [],
                "expected_output": "法条列表",
            }
        ])
        planner = self._make_planner(task_json)
        plan = planner.plan(query="什么是隐私权", hop_count=2)

        self.assertIsInstance(plan, ResearchPlan)
        self.assertEqual(len(plan.tasks), 1)
        self.assertEqual(plan.tasks[0].task_id, "task_1")
        self.assertEqual(plan.tasks[0].task_type, "provision_lookup")

    def test_plan_respects_max_tasks(self):
        """超过 max_tasks 的子任务应被截断"""
        tasks = [
            {"task_id": f"t{i}", "task_type": "provision_lookup",
             "description": f"任务{i}", "query": f"查询{i}",
             "priority": i, "depends_on": [], "expected_output": ""}
            for i in range(10)
        ]
        planner = DeepResearchPlanner(
            llm_client=_make_llm_client(f"```json\n{json.dumps(tasks)}\n```"),
            max_tasks=3,
        )
        plan = planner.plan("测试", hop_count=2)
        self.assertLessEqual(len(plan.tasks), 3)

    def test_fallback_plan_when_llm_fails(self):
        """LLM 解析失败时应使用回退策略生成默认任务"""
        client = MagicMock()
        client.chat.completions.create.side_effect = Exception("API不可用")
        planner = DeepResearchPlanner(llm_client=client)

        plan = planner.plan("合同纠纷问题", hop_count=1)
        self.assertGreater(len(plan.tasks), 0)
        # 回退策略至少包含一个 provision_lookup
        types = [t.task_type for t in plan.tasks]
        self.assertIn(ResearchTask.TYPE_PROVISION_LOOKUP, types)

    def test_fallback_adds_graph_hop_for_hop2(self):
        """hop_count >= 2 时回退策略应包含 graph_hop"""
        client = MagicMock()
        client.chat.completions.create.side_effect = Exception("失败")
        planner = DeepResearchPlanner(llm_client=client)
        plan = planner.plan("多跳法律问题", hop_count=2)

        types = [t.task_type for t in plan.tasks]
        self.assertIn(ResearchTask.TYPE_GRAPH_HOP, types)

    def test_parse_tasks_without_code_block(self):
        """_parse_tasks 应能处理不带代码块的纯 JSON 输出"""
        raw_json = json.dumps([
            {"task_id": "t1", "task_type": "case_search", "description": "案例检索",
             "query": "离婚案例", "priority": 1, "depends_on": [], "expected_output": "案例"}
        ])
        planner = DeepResearchPlanner(llm_client=_make_llm_client(raw_json))
        plan = planner.plan("离婚案件流程", hop_count=1)
        self.assertEqual(plan.tasks[0].task_type, "case_search")


# =============================================================================
# 2. SubAgentRunner 测试
# =============================================================================

class TestSubAgentRunner(unittest.TestCase):
    """SubAgentRunner 单元测试"""

    def _make_runner(self, docs_per_task: int = 3, fail_tasks: set = None) -> SubAgentRunner:
        """构造带简单同步执行器的 Runner"""
        fail_tasks = fail_tasks or set()

        def executor(task: ResearchTask) -> ResearchResult:
            if task.task_id in fail_tasks:
                raise ValueError(f"模拟任务失败: {task.task_id}")
            return _make_result(task_id=task.task_id, docs=docs_per_task)

        return SubAgentRunner(
            executor_map={
                ResearchTask.TYPE_PROVISION_LOOKUP: executor,
                ResearchTask.TYPE_CASE_SEARCH: executor,
                ResearchTask.TYPE_GRAPH_HOP: executor,
                ResearchTask.TYPE_CONCEPT_REASONING: executor,
                ResearchTask.TYPE_CROSS_REFERENCE: executor,
            },
            max_parallel=2,
        )

    def test_run_parallel_sync_returns_all_results(self):
        """所有任务应有返回结果"""
        runner = self._make_runner()
        tasks = [
            ResearchTask("t1", ResearchTask.TYPE_PROVISION_LOOKUP, "法条检索", "查询1"),
            ResearchTask("t2", ResearchTask.TYPE_CASE_SEARCH, "案例检索", "查询2"),
        ]
        results = runner.run_parallel_sync(tasks)
        self.assertEqual(len(results), 2)
        result_ids = {r.task_id for r in results}
        self.assertIn("t1", result_ids)
        self.assertIn("t2", result_ids)

    def test_failed_task_returns_error_result(self):
        """失败的任务应返回 success=False 的 ResearchResult（不抛异常）"""
        runner = self._make_runner(fail_tasks={"t_fail"})
        tasks = [ResearchTask("t_fail", ResearchTask.TYPE_PROVISION_LOOKUP, "失败任务", "查询")]
        results = runner.run_parallel_sync(tasks)
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].success)
        self.assertIn("模拟任务失败", results[0].error_message)

    def test_dependency_ordering(self):
        """有依赖的任务应在前置任务完成后执行"""
        execution_order = []

        def executor(task: ResearchTask) -> ResearchResult:
            execution_order.append(task.task_id)
            return _make_result(task_id=task.task_id)

        runner = SubAgentRunner(
            executor_map={ResearchTask.TYPE_PROVISION_LOOKUP: executor},
            max_parallel=1,
        )
        tasks = [
            ResearchTask("t1", ResearchTask.TYPE_PROVISION_LOOKUP, "先行任务", "查询1", priority=1),
            ResearchTask("t2", ResearchTask.TYPE_PROVISION_LOOKUP, "依赖任务", "查询2", priority=2, depends_on=["t1"]),
        ]
        runner.run_parallel_sync(tasks)
        # t1 必须先于 t2 执行
        self.assertLess(execution_order.index("t1"), execution_order.index("t2"))

    def test_mixed_success_and_failure(self):
        """成功和失败的任务应共存于结果中"""
        runner = self._make_runner(fail_tasks={"t2"})
        tasks = [
            ResearchTask("t1", ResearchTask.TYPE_PROVISION_LOOKUP, "成功任务", "查询1"),
            ResearchTask("t2", ResearchTask.TYPE_CASE_SEARCH, "失败任务", "查询2"),
        ]
        results = runner.run_parallel_sync(tasks)
        successes = [r for r in results if r.success]
        failures = [r for r in results if not r.success]
        self.assertEqual(len(successes), 1)
        self.assertEqual(len(failures), 1)

    def test_build_default_executor_map_keys(self):
        """build_default_executor_map 应包含所有 5 种任务类型"""
        emap = build_default_executor_map(
            vector_index=None,
            graph_retrieval=None,
            llm_client=None,
        )
        expected_keys = {
            ResearchTask.TYPE_PROVISION_LOOKUP,
            ResearchTask.TYPE_CASE_SEARCH,
            ResearchTask.TYPE_GRAPH_HOP,
            ResearchTask.TYPE_CONCEPT_REASONING,
            ResearchTask.TYPE_CROSS_REFERENCE,
        }
        self.assertEqual(set(emap.keys()), expected_keys)

    def test_executor_handles_none_modules_gracefully(self):
        """vector_index/graph_retrieval 为 None 时不应崩溃"""
        emap = build_default_executor_map(
            vector_index=None,
            graph_retrieval=None,
            llm_client=None,
        )
        runner = SubAgentRunner(executor_map=emap, max_parallel=1)
        tasks = [
            ResearchTask("t1", ResearchTask.TYPE_PROVISION_LOOKUP, "测试", "查询"),
            ResearchTask("t2", ResearchTask.TYPE_GRAPH_HOP, "测试", "查询"),
        ]
        results = runner.run_parallel_sync(tasks)
        # 不应抛出异常，两个任务均应返回 failure result
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertFalse(r.success)


# =============================================================================
# 3. CoverageEvaluator 测试
# =============================================================================

class TestCoverageEvaluator(unittest.TestCase):
    """CoverageEvaluator 单元测试"""

    def test_heuristic_coverage_with_good_results(self):
        """有充足结果时启发式评估应给出较高覆盖度"""
        evaluator = CoverageEvaluator(
            llm_client=MagicMock(side_effect=Exception("不调用LLM")),
        )
        results = [
            _make_result("t1", docs=4),
            _make_result("t2", docs=3),
            _make_result("t3", docs=2),
        ]
        # 直接调用启发式方法
        report = evaluator._heuristic_coverage(results)
        self.assertGreater(report.coverage_score, 0.5)
        self.assertIsInstance(report.need_more_research, bool)

    def test_heuristic_coverage_with_empty_results(self):
        """没有成功结果时覆盖度应较低"""
        evaluator = CoverageEvaluator(llm_client=MagicMock())
        results = [
            ResearchResult("t1", "provision_lookup", "q", success=False, error_message="err")
        ]
        report = evaluator._heuristic_coverage(results)
        self.assertLess(report.coverage_score, 0.5)

    def test_llm_coverage_report_parsing(self):
        """正确的 LLM JSON 输出应被正确解析"""
        json_resp = json.dumps({
            "coverage_score": 0.85,
            "covered_aspects": ["隐私权定义", "侵权方式"],
            "missing_aspects": ["赔偿计算"],
            "need_more_research": False,
            "supplement_queries": [],
        })
        evaluator = CoverageEvaluator(
            llm_client=_make_llm_client(f"```json\n{json_resp}\n```"),
        )
        results = [_make_result("t1", docs=5)]
        report = evaluator.evaluate(
            query="隐私权侵权问题",
            results=results,
        )
        self.assertAlmostEqual(report.coverage_score, 0.85, places=2)
        self.assertFalse(report.need_more_research)
        self.assertIn("隐私权定义", report.covered_aspects)

    def test_sufficient_threshold(self):
        """覆盖度低于阈值时 need_more_research 应为 True"""
        json_resp = json.dumps({
            "coverage_score": 0.5,
            "covered_aspects": [],
            "missing_aspects": ["关键方面"],
            "need_more_research": True,
            "supplement_queries": ["补充查询1"],
        })
        evaluator = CoverageEvaluator(
            llm_client=_make_llm_client(f"```json\n{json_resp}\n```"),
            sufficient_threshold=0.9,
        )
        report = evaluator.evaluate("测试查询", [_make_result("t1")])
        self.assertTrue(report.need_more_research)

    def test_llm_failure_falls_back_to_heuristic(self):
        """LLM 调用失败时应回退到启发式评估"""
        client = MagicMock()
        client.chat.completions.create.side_effect = Exception("API错误")
        evaluator = CoverageEvaluator(llm_client=client)
        results = [_make_result("t1", docs=6), _make_result("t2", docs=4)]
        report = evaluator.evaluate("测试查询", results)
        # 不应抛出异常，应返回合理的覆盖度
        self.assertIsInstance(report, CoverageReport)
        self.assertGreaterEqual(report.coverage_score, 0.0)
        self.assertLessEqual(report.coverage_score, 1.0)


# =============================================================================
# 4. KnowledgeSynthesizer 测试
# =============================================================================

class TestKnowledgeSynthesizer(unittest.TestCase):
    """KnowledgeSynthesizer 单元测试"""

    def _make_synthesizer(self) -> KnowledgeSynthesizer:
        synth_resp = json.dumps({
            "provisions": [{"article": "第1032条", "content": "隐私权", "relevance": "直接相关", "source": "task_1"}],
            "cases": [{"case_id": "case_001", "summary": "隐私侵权案", "relevance": "相关", "source": "task_2"}],
            "key_concepts": ["隐私权", "人格权"],
            "legal_principles": ["人格尊严保护原则"],
            "contradictions": [],
            "reasoning_outline": ["确认隐私权范围", "判断侵权行为", "确定赔偿责任"],
        })
        chain_resp = json.dumps({
            "reasoning_steps": [
                {"step": 1, "purpose": "确认隐私权范围", "evidence": ["第1032条"], "conclusion": "隐私权包含私密信息"},
                {"step": 2, "purpose": "判断侵权行为", "evidence": ["第1033条"], "conclusion": "构成侵权"},
            ],
            "final_conclusion": "应承担侵权责任",
            "confidence": 0.9,
            "uncertainties": [],
        })

        # 轮流返回两个不同响应
        client = MagicMock()
        responses = [synth_resp, chain_resp]
        call_count = {"n": 0}

        def side_effect(**kwargs):
            n = call_count["n"]
            call_count["n"] += 1
            resp = MagicMock()
            resp.choices = [MagicMock()]
            resp.choices[0].message.content = responses[n % len(responses)]
            return resp

        client.chat.completions.create.side_effect = side_effect
        return KnowledgeSynthesizer(llm_client=client)

    def test_synthesize_returns_knowledge(self):
        """synthesize() 应返回 SynthesizedKnowledge 对象"""
        synth = self._make_synthesizer()
        results = [
            _make_result("t1", ResearchTask.TYPE_PROVISION_LOOKUP, docs=3),
            _make_result("t2", ResearchTask.TYPE_CASE_SEARCH, docs=2),
        ]
        knowledge = synth.synthesize(results, "隐私权侵权问题")
        self.assertIsInstance(knowledge, SynthesizedKnowledge)
        self.assertIsInstance(knowledge.provisions, list)
        self.assertIsInstance(knowledge.cases, list)
        self.assertIsInstance(knowledge.reasoning_chain, list)

    def test_dedup_removes_duplicate_documents(self):
        """相同文本前缀的文档应被去重"""
        synth = KnowledgeSynthesizer(llm_client=MagicMock())
        dup_doc = {"text": "民法典第1032条规定了隐私权的基本内涵", "doc_type": "provision", "score": 0.9}
        results = [
            ResearchResult("t1", "provision_lookup", "q", documents=[dup_doc, dup_doc]),
            ResearchResult("t2", "case_search", "q", documents=[dup_doc]),
        ]
        merged = synth._merge_and_dedup(results)
        # 3个相同文档去重后只剩1个
        self.assertEqual(len(merged), 1)

    def test_llm_failure_returns_basic_knowledge(self):
        """LLM 失败时应降级返回基础合成结果（不抛异常）"""
        client = MagicMock()
        client.chat.completions.create.side_effect = Exception("API不可用")
        synth = KnowledgeSynthesizer(llm_client=client)
        results = [_make_result("t1", docs=3)]
        knowledge = synth.synthesize(results, "测试查询")
        # 不应抛出，应返回包含原始文档的知识对象
        self.assertIsInstance(knowledge, SynthesizedKnowledge)
        self.assertGreater(len(knowledge.all_documents), 0)


# =============================================================================
# 5. ResearchCoordinator 测试
# =============================================================================

class TestResearchCoordinator(unittest.TestCase):
    """ResearchCoordinator 单元测试"""

    def _make_coordinator(
        self,
        coverage_score: float = 0.95,
        need_more: bool = False,
        max_cycles: int = 3,
    ) -> ResearchCoordinator:
        """构造带 Mock 组件的协调器"""
        # Mock Planner
        planner = MagicMock(spec=DeepResearchPlanner)
        planner.plan.return_value = ResearchPlan(
            original_query="测试查询",
            tasks=[
                ResearchTask("t1", ResearchTask.TYPE_PROVISION_LOOKUP, "法条检索", "查询", priority=1),
                ResearchTask("t2", ResearchTask.TYPE_CASE_SEARCH, "案例检索", "查询", priority=1),
            ],
            hop_count=2,
        )

        # Mock Runner
        runner = MagicMock(spec=SubAgentRunner)
        runner.run_parallel_sync.return_value = [
            _make_result("t1", docs=4),
            _make_result("t2", docs=3),
        ]

        # Mock Evaluator
        evaluator = MagicMock(spec=CoverageEvaluator)
        evaluator.evaluate.return_value = CoverageReport(
            coverage_score=coverage_score,
            covered_aspects=["已覆盖方面"],
            missing_aspects=[] if not need_more else ["未覆盖方面"],
            need_more_research=need_more,
            supplement_queries=["补充查询1"] if need_more else [],
        )

        # Mock Synthesizer
        synthesizer = MagicMock(spec=KnowledgeSynthesizer)
        synthesizer.synthesize.return_value = SynthesizedKnowledge(
            provisions=[{"article": "第1条", "content": "测试", "relevance": "相关", "source": "t1"}],
            reasoning_chain=["步骤1：确认适用法条", "步骤2：判断是否构成侵权"],
        )

        return ResearchCoordinator(
            planner=planner,
            runner=runner,
            evaluator=evaluator,
            synthesizer=synthesizer,
            max_cycles=max_cycles,
        )

    def test_run_returns_research_session(self):
        """run() 应返回 ResearchSession"""
        coordinator = self._make_coordinator(coverage_score=0.95)
        session = coordinator.run("隐私权侵权问题", hop_count=2)
        self.assertIsInstance(session, ResearchSession)
        self.assertIsNotNone(session.final_knowledge)

    def test_stops_when_coverage_sufficient(self):
        """覆盖度充分时应在第1轮后停止"""
        coordinator = self._make_coordinator(coverage_score=0.95, need_more=False)
        session = coordinator.run("测试查询", hop_count=2)
        self.assertEqual(session.stopped_reason, "sufficient_coverage")
        self.assertEqual(session.total_cycles, 1)

    def test_iterates_when_coverage_insufficient(self):
        """覆盖度不足时应继续迭代"""
        coordinator = self._make_coordinator(coverage_score=0.5, need_more=True, max_cycles=3)
        session = coordinator.run("测试查询", hop_count=2)
        # 因为每轮都返回 need_more=True，应迭代到 max_cycles
        self.assertGreater(session.total_cycles, 1)

    def test_respects_max_cycles(self):
        """无论覆盖度如何，都不应超过 max_cycles"""
        coordinator = self._make_coordinator(coverage_score=0.3, need_more=True, max_cycles=2)
        session = coordinator.run("测试查询", hop_count=2)
        self.assertLessEqual(session.total_cycles, 2)
        self.assertEqual(session.stopped_reason, "max_cycles")

    def test_final_knowledge_is_synthesized(self):
        """run() 结束后应调用 synthesizer.synthesize()"""
        coordinator = self._make_coordinator()
        session = coordinator.run("测试查询", hop_count=2)
        self.assertIsNotNone(session.final_knowledge)
        self.assertGreater(len(session.final_knowledge.reasoning_chain), 0)

    def test_all_results_accumulated(self):
        """多轮迭代的结果应累积到 session.all_results"""
        coordinator = self._make_coordinator(coverage_score=0.5, need_more=True, max_cycles=2)
        session = coordinator.run("测试查询", hop_count=2)
        # 每轮返回 2 个结果
        self.assertGreater(len(session.all_results), 2)


# =============================================================================
# 6. DeepResearchMemory 测试
# =============================================================================

class TestDeepResearchMemory(unittest.TestCase):
    """DeepResearchMemory 单元测试"""

    def setUp(self):
        """使用临时目录"""
        self.temp_dir = tempfile.mkdtemp()
        self.memory = DeepResearchMemory(cache_dir=Path(self.temp_dir))

    def test_cache_and_retrieve_result(self):
        """缓存结果后应能正确取回"""
        query = "民法典隐私权侵权赔偿问题"
        result_data = {"answer": "应承担侵权责任", "provisions": ["第1032条"]}
        qhash = DeepResearchMemory.make_query_hash(query)

        self.memory.cache_research_result(qhash, result_data)
        retrieved = self.memory.get_cached_result(qhash)

        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["answer"], "应承担侵权责任")

    def test_cache_miss_returns_none(self):
        """不存在的键应返回 None"""
        result = self.memory.get_cached_result("nonexistent_hash")
        self.assertIsNone(result)

    def test_record_and_get_reasoning_paths(self):
        """记录推理路径后应能取回成功路径"""
        self.memory.record_reasoning_path(
            query="合同纠纷赔偿问题",
            path=["确认合同成立", "判断违约行为", "计算赔偿"],
            success=True,
            coverage_score=0.92,
        )
        self.memory.record_reasoning_path(
            query="另一个问题",
            path=["步骤A"],
            success=False,
            coverage_score=0.4,
        )
        successful = self.memory.get_successful_paths()
        self.assertEqual(len(successful), 1)
        self.assertEqual(len(successful[0]["path"]), 3)

    def test_user_preferences_update_and_retrieve(self):
        """用户偏好应能保存和取回"""
        self.memory.update_user_preference("user_001", "prefer_case_citation", True)
        self.memory.update_user_preference("user_001", "detail_level", "high")

        prefs = self.memory.get_user_preferences("user_001")
        self.assertTrue(prefs["prefer_case_citation"])
        self.assertEqual(prefs["detail_level"], "high")

    def test_unknown_user_returns_empty_prefs(self):
        """未知用户返回空字典"""
        prefs = self.memory.get_user_preferences("no_such_user")
        self.assertEqual(prefs, {})

    def test_make_query_hash_is_deterministic(self):
        """相同查询应生成相同 hash"""
        q = "   民法典隐私权   "
        h1 = DeepResearchMemory.make_query_hash(q)
        h2 = DeepResearchMemory.make_query_hash(q)
        self.assertEqual(h1, h2)

    def test_cache_lru_limit(self):
        """超过 MAX_CACHE_ENTRIES 时应删除最旧的条目"""
        memory = DeepResearchMemory(cache_dir=Path(self.temp_dir) / "lru_test")
        memory.MAX_CACHE_ENTRIES = 5  # 临时调小限制

        for i in range(7):
            memory.cache_research_result(f"hash_{i:04d}", {"index": i})
            # 模拟时间戳递增（通过 sort 保证 lru 淘汰最旧的）

        # 直接读取缓存文件中的条目数
        cache_data = memory._load_json(memory._result_cache_file)
        self.assertLessEqual(len(cache_data), 6)  # <= MAX+1（淘汰后）


# =============================================================================
# 7. state/legal_state DeepResearch 字段测试
# =============================================================================

class TestLegalStateDeepResearchFields(unittest.TestCase):
    """验证 LegalRAGState 包含正确的 DeepResearch 新增字段"""

    def test_initial_state_has_deepresearch_fields(self):
        """create_initial_state 应初始化所有 DeepResearch 字段"""
        state = create_initial_state("测试查询")
        self.assertIn("research_mode", state)
        self.assertIn("research_tasks", state)
        self.assertIn("research_cycles", state)
        self.assertIn("research_results", state)
        self.assertIn("coverage_score", state)
        self.assertIn("reasoning_path", state)
        self.assertIn("synthesized_knowledge", state)

    def test_default_research_mode_is_standard(self):
        """默认 research_mode 应为 'standard'"""
        state = create_initial_state("查询")
        self.assertEqual(state["research_mode"], "standard")

    def test_default_research_cycles_is_zero(self):
        """默认 research_cycles 应为 0"""
        state = create_initial_state("查询")
        self.assertEqual(state["research_cycles"], 0)

    def test_default_none_fields(self):
        """默认 synthesized_knowledge / reasoning_path 应为 None"""
        state = create_initial_state("查询")
        self.assertIsNone(state["synthesized_knowledge"])
        self.assertIsNone(state["reasoning_path"])


# =============================================================================
# 8. workflows/conditional_routing DeepResearch 路由测试
# =============================================================================

class TestConditionalRoutingDeepResearch(unittest.TestCase):
    """验证 route_from_analysis 和 route_from_deep_research 逻辑"""

    def _make_state(self, **kwargs) -> LegalRAGState:
        state = create_initial_state("测试查询")
        state.update(kwargs)
        return state

    def test_simple_query_routes_to_retrieval(self):
        """hop_count <= 1 且 complexity < 0.7 时应路由到 retrieval"""
        state = self._make_state(
            query_analysis={"complexity": 0.3, "hop_count": 1},
            research_mode="standard",
        )
        result = route_from_analysis(state)
        self.assertEqual(result, "retrieval")

    def test_complex_query_routes_to_deep_research(self):
        """hop_count >= 2 时应路由到 deep_research_planner"""
        state = self._make_state(
            query_analysis={"complexity": 0.8, "hop_count": 2},
            research_mode="standard",
        )
        result = route_from_analysis(state)
        self.assertEqual(result, "deep_research_planner")

    def test_forced_deep_research_mode(self):
        """research_mode='deep_research' 时无论复杂度均应路由到深度研究"""
        state = self._make_state(
            query_analysis={"complexity": 0.2, "hop_count": 1},
            research_mode="deep_research",
        )
        result = route_from_analysis(state)
        self.assertEqual(result, "deep_research_planner")

    def test_high_complexity_routes_to_deep_research(self):
        """complexity >= 0.7 时应路由到深度研究（即使 hop_count=1）"""
        state = self._make_state(
            query_analysis={"complexity": 0.75, "hop_count": 1},
            research_mode="standard",
        )
        result = route_from_analysis(state)
        self.assertEqual(result, "deep_research_planner")

    def test_no_query_analysis_routes_to_supervisor(self):
        """没有 query_analysis 时应路由到 supervisor"""
        state = self._make_state(query_analysis=None)
        result = route_from_analysis(state)
        self.assertEqual(result, "supervisor")

    def test_deep_research_with_knowledge_routes_to_generation(self):
        """有 synthesized_knowledge 时应路由到 generation"""
        state = self._make_state(
            synthesized_knowledge={"key_concepts": ["隐私权"]},
        )
        result = route_from_deep_research(state)
        self.assertEqual(result, "generation")

    def test_deep_research_with_error_routes_to_supervisor(self):
        """有错误时应路由回 supervisor"""
        state = self._make_state(
            error="深度研究失败",
            synthesized_knowledge=None,
        )
        result = route_from_deep_research(state)
        self.assertEqual(result, "supervisor")

    def test_deep_research_fallback_to_documents(self):
        """无 synthesized_knowledge 但有 documents 时应路由到 generation"""
        state = self._make_state(
            synthesized_knowledge=None,
            documents=[{"text": "法条内容", "doc_type": "provision"}],
        )
        result = route_from_deep_research(state)
        self.assertEqual(result, "generation")

    def test_deep_research_no_result_routes_to_supervisor(self):
        """无知识无文档时应路由到 supervisor"""
        state = self._make_state(
            synthesized_knowledge=None,
            documents=[],
        )
        result = route_from_deep_research(state)
        self.assertEqual(result, "supervisor")


# =============================================================================
# 运行入口
# =============================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
