#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Agentic 案件研判工作流测试
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflows.agentic_case_graph import AgenticCaseGraph


class FakeRetrievalAgent:
    """测试用检索器，模拟真实 GraphRAG / Hybrid 检索返回"""

    def search_hybrid(self, query, top_k=8):
        return [
            {
                "text": "《民法典》第577条规定，当事人一方不履行合同义务应承担违约责任。",
                "doc_type": "provision",
                "score": 0.95,
                "node_id": "民法典第577条",
                "metadata": {
                    "title": "民法典第577条",
                    "article_number": 577,
                },
            },
            {
                "text": "装修合同纠纷类案：停工且经催告仍不履行，可支持解除合同及损害赔偿。",
                "doc_type": "case",
                "score": 0.88,
                "node_id": "case_demo_1",
                "metadata": {
                    "title": "装修合同停工类案",
                },
            },
        ]


class TestAgenticCaseGraph(unittest.TestCase):
    """测试 Plan -> Act -> Verify 案件研判闭环"""

    def test_labor_case_plans_and_executes_dynamic_tools(self):
        result = AgenticCaseGraph().analyze(
            case_description=(
                "我在公司工作三年，没有签劳动合同，2026年1月10日被口头辞退，"
                "公司只发了部分工资，我想知道能不能要赔偿。"
            ),
            case_type="劳动争议",
            case_elements={
                "key_events": ["工作三年", "未签劳动合同", "口头辞退", "少发工资"],
                "evidence": ["工资流水", "考勤记录", "微信聊天记录显示口头辞退"],
            },
            legal_issues=["未签劳动合同", "违法解除", "拖欠工资"],
        )

        task_types = {task["task_type"] for task in result["case_plan"]}
        self.assertIn("claim_analysis", task_types)
        self.assertIn("evidence_gap", task_types)
        self.assertIn("limitation_check", task_types)
        self.assertIn("damages_estimate", task_types)

        self.assertGreater(len(result["claims"]), 0)
        self.assertIn("evidence_gaps", result)
        self.assertIn("limitation_analysis", result)
        self.assertIn("damages_analysis", result)
        self.assertIn("case_verification", result)

        outputs = [item["agent_name"] for item in result["agent_outputs"]]
        self.assertEqual(outputs[0], "case_builder")
        self.assertIn("case_planner", outputs)
        self.assertIn("tool_executor", outputs)
        self.assertIn("citation_verifier", outputs)
        self.assertIn("case_verifier", outputs)

    def test_contract_case_plans_legal_research_and_damages(self):
        result = AgenticCaseGraph().analyze(
            case_description=(
                "我签了装修合同，已经付款8万，对方只做了一半就停工，"
                "微信里一直拖延，我想解除合同并要求赔偿。"
            ),
            case_type="装修合同纠纷",
            case_elements={
                "key_events": ["签订装修合同", "付款8万", "施工一半后停工", "微信沟通拖延"],
                "evidence": ["装修合同", "银行付款记录8万元", "微信聊天记录", "现场照片"],
            },
            legal_issues=["解除合同", "违约损害赔偿"],
        )

        task_types = {task["task_type"] for task in result["case_plan"]}
        self.assertIn("legal_research", task_types)
        self.assertIn("damages_estimate", task_types)
        self.assertIn("legal_research_summary", result)
        self.assertTrue(result["legal_research_summary"]["legal_basis"])
        self.assertEqual(result["legal_research_summary"]["mode"], "template_fallback")
        self.assertIn("citation_report", result)
        self.assertTrue(result["citation_report"]["needs_human_review"])
        self.assertEqual(result["citation_report"]["verified_citations"], 0)

    def test_legal_research_uses_injected_retrieval_agent(self):
        result = AgenticCaseGraph(retrieval_agent=FakeRetrievalAgent()).analyze(
            case_description=(
                "我签了装修合同，已经付款8万，对方只做了一半就停工，"
                "微信里一直拖延，我想解除合同并要求赔偿。"
            ),
            case_type="装修合同纠纷",
            case_elements={
                "key_events": ["签订装修合同", "付款8万", "施工一半后停工", "微信沟通拖延"],
                "evidence": ["装修合同", "银行付款记录8万元", "微信聊天记录", "现场照片"],
            },
            legal_issues=["解除合同", "违约损害赔偿"],
        )

        research = result["legal_research_summary"]
        self.assertEqual(research["mode"], "retrieval")
        self.assertEqual(len(research["documents"]), 2)
        self.assertIn("民法典第577条", research["legal_basis"])
        self.assertEqual(len(research["relevant_cases"]), 1)

        report = result["citation_report"]
        self.assertEqual(report["mode"], "retrieval")
        self.assertGreater(report["verified_citations"], 0)
        self.assertGreater(report["unverified_citations"], 0)
        self.assertGreater(report["citation_precision"], 0)
        self.assertLess(report["citation_precision"], 1)


if __name__ == "__main__":
    unittest.main()
