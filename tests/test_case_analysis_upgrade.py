#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案件研判升级模块测试

覆盖案件模型、请求权构成要件分析和证据缺口分析。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.claim_element_agent import ClaimElementAnalyzer
from agents.evidence_gap_agent import EvidenceGapAnalyzer
from case_models import ElementStatus, build_case_file


class TestCaseAnalysisUpgrade(unittest.TestCase):
    """测试案件级升级能力"""

    def test_labor_claim_analysis(self):
        """劳动争议案情应识别多个请求权并分析要件"""
        description = (
            "我在公司工作三年，没有签劳动合同，最近被口头辞退，"
            "公司只发了部分工资，我想知道能不能要赔偿。"
        )
        case_file = build_case_file(
            case_description=description,
            case_type="劳动争议",
            case_elements={
                "key_events": ["入职后持续工作三年", "未签劳动合同", "最近被口头辞退", "只发了部分工资"],
                "evidence": ["工资流水", "考勤记录", "微信聊天记录显示口头辞退"],
            },
            legal_issues=["未签劳动合同", "违法解除", "拖欠工资"],
        )

        claims = ClaimElementAnalyzer().analyze_case(case_file)
        claim_types = {claim.claim_type for claim in claims}

        self.assertIn("未签劳动合同二倍工资", claim_types)
        self.assertIn("违法解除劳动合同赔偿金", claim_types)
        self.assertIn("拖欠工资", claim_types)
        self.assertNotIn("工伤认定", claim_types)
        self.assertTrue(any(claim.elements for claim in claims))

        illegal_termination = next(
            claim for claim in claims
            if claim.claim_type == "违法解除劳动合同赔偿金"
        )
        statuses = {element.status for element in illegal_termination.elements}
        self.assertIn(ElementStatus.PARTIAL, statuses)

    def test_contract_claim_analysis(self):
        """合同纠纷案情应识别解除合同和违约赔偿请求"""
        description = (
            "我签了装修合同，已经付款8万，对方只做了一半就停工，"
            "微信里一直拖延，我想解除合同并要求赔偿。"
        )
        case_file = build_case_file(
            case_description=description,
            case_type="装修合同纠纷",
            case_elements={
                "key_events": ["签订装修合同", "付款8万", "施工一半后停工", "微信沟通拖延"],
                "evidence": ["装修合同", "银行付款记录8万元", "微信聊天记录", "现场照片"],
            },
            legal_issues=["解除合同", "违约损害赔偿"],
        )

        claims = ClaimElementAnalyzer().analyze_case(case_file)
        claim_types = {claim.claim_type for claim in claims}

        self.assertIn("解除合同", claim_types)
        self.assertIn("违约损害赔偿", claim_types)

        for claim in claims:
            self.assertIn(claim.risk_level.value, {"low", "medium", "high", "critical"})
            self.assertGreater(len(claim.legal_basis), 0)

    def test_evidence_gap_analysis(self):
        """证据缺口分析应基于部分满足或缺失要件生成补证建议"""
        description = "员工上下班途中发生交通事故，对方全责，公司是否要承担工伤责任？"
        case_file = build_case_file(
            case_description=description,
            case_type="工伤",
            case_elements={
                "key_events": ["员工上下班途中发生交通事故", "对方全责"],
                "evidence": ["交通事故责任认定书"],
            },
            legal_issues=["工伤认定"],
        )

        claims = ClaimElementAnalyzer().analyze_case(case_file)
        result = EvidenceGapAnalyzer().analyze(claims, case_file.evidence_items)

        self.assertGreater(len(result["gaps"]), 0)
        self.assertGreater(len(result["recommendations"]), 0)
        self.assertIn("证据缺口", result["summary"])


if __name__ == "__main__":
    unittest.main()
