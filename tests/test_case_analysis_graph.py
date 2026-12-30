#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件研判轻量 LangGraph 测试
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from workflows.case_analysis_graph import CaseAnalysisGraph


class TestCaseAnalysisGraph(unittest.TestCase):
    """测试案件研判图的端到端状态流转"""

    def test_labor_case_graph_outputs_claims_and_gaps(self):
        graph = CaseAnalysisGraph()
        result = graph.analyze(
            case_description=(
                "我在公司工作三年，没有签劳动合同，最近被口头辞退，"
                "公司只发了部分工资，我想知道能不能要赔偿。"
            ),
            case_type="劳动争议",
            case_elements={
                "key_events": ["工作三年", "未签劳动合同", "口头辞退", "少发工资"],
                "evidence": ["工资流水", "考勤记录", "微信聊天记录显示口头辞退"],
            },
            legal_issues=["未签劳动合同", "违法解除", "拖欠工资"],
        )

        self.assertTrue(result["is_complete"])
        self.assertIn("case_file", result)
        self.assertIn("claims", result)
        self.assertIn("evidence_gaps", result)

        claim_types = {claim["claim_type"] for claim in result["claims"]}
        self.assertIn("未签劳动合同二倍工资", claim_types)
        self.assertIn("违法解除劳动合同赔偿金", claim_types)
        self.assertNotIn("工伤认定", claim_types)

        outputs = result.get("agent_outputs", [])
        self.assertEqual(
            [item["agent_name"] for item in outputs],
            ["case_builder", "claim_element", "evidence_gap"],
        )

    def test_contract_case_graph_outputs_recommendations(self):
        graph = CaseAnalysisGraph()
        result = graph.analyze(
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

        self.assertTrue(result["is_complete"])
        self.assertGreater(len(result["claims"]), 0)
        self.assertIn("recommendations", result)
        self.assertIn("summary", result["evidence_gaps"])


if __name__ == "__main__":
    unittest.main()
