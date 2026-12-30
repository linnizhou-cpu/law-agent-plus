#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Phase 3 工具测试

测试诉讼时效计算器和赔偿金额估算器的正确性。

作者: Anthony
日期: 2025-03
"""

import unittest
import sys
import os
from datetime import date, timedelta

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.limitation_calculator import LimitationCalculator, LimitationStatus
from tools.damages_calculator import DamagesCalculator


class TestLimitationCalculator(unittest.TestCase):
    """诉讼时效计算器测试"""

    def setUp(self):
        self.calculator = LimitationCalculator()

    def test_general_limitation(self):
        """测试普通诉讼时效（3年）"""
        result = self.calculator.calculate(
            case_type="普通民事纠纷",
            damage_date="2024-06-01"  # 使用较近日期确保未过期
        )

        self.assertEqual(result.limitation_years, 3)
        self.assertEqual(result.legal_basis, "民法典第188条")
        self.assertIn(result.status, [LimitationStatus.VALID, LimitationStatus.EXPIRING_SOON])

    def test_labor_dispute_limitation(self):
        """测试劳动争议时效（1年）"""
        result = self.calculator.calculate(
            case_type="劳动争议",
            damage_date="2024-01-01"
        )

        self.assertEqual(result.limitation_years, 1)
        self.assertIn("劳动争议调解仲裁法", result.legal_basis)

    def test_expired_limitation(self):
        """测试已过时效的情况"""
        # 5年前的纠纷（超过普通3年时效）
        result = self.calculator.calculate(
            case_type="合同纠纷",
            damage_date="2019-01-01"
        )

        self.assertEqual(result.status, LimitationStatus.EXPIRED)
        self.assertTrue(result.is_expired)
        self.assertLess(result.days_remaining, 0)

    def test_suspension(self):
        """测试时效中止"""
        result = self.calculator.calculate(
            case_type="合同纠纷",
            damage_date="2023-01-01",
            suspension_periods=[
                {"start": "2023-06-01", "end": "2023-09-01", "reason": "不可抗力"}
            ]
        )

        # 时效应延长92天（6月1日到9月1日）
        self.assertIsNotNone(result.deadline_date)
        # 验证计算追踪中包含中止信息
        self.assertTrue(any("中止" in trace for trace in result.calculation_trace))

    def test_interruption(self):
        """测试时效中断"""
        result = self.calculator.calculate(
            case_type="合同纠纷",
            damage_date="2023-01-01",
            interruption_dates=["2024-06-01"]
        )

        # 中断后从2024-06-01重新计算
        self.assertIsNotNone(result.deadline_date)
        expected_deadline = date(2024, 6, 1) + timedelta(days=int(3 * 365.25))
        # 允许1天误差
        self.assertLessEqual(abs((result.deadline_date - expected_deadline).days), 1)

    def test_supported_types(self):
        """测试支持的纠纷类型"""
        types = self.calculator.get_supported_case_types()

        self.assertIn("合同纠纷", types)
        self.assertIn("劳动争议", types)
        self.assertIn("交通事故", types)

    def test_case_type_info(self):
        """测试获取纠纷类型信息"""
        info = self.calculator.get_case_type_info("劳动争议")

        self.assertEqual(info["period_years"], 1)
        self.assertIn("劳动争议调解仲裁法", info["legal_basis"])

    def test_confidence_calculation(self):
        """测试可信度计算"""
        # 完整信息
        result_full = self.calculator.calculate(
            case_type="合同纠纷",
            damage_date="2024-01-01",
            knowledge_date="2024-01-01"
        )

        # 不完整信息（无具体日期）
        result_partial = self.calculator.calculate(
            case_type="合同纠纷"
        )

        self.assertGreater(result_full.confidence, result_partial.confidence)

    def test_calculation_trace(self):
        """测试计算追踪"""
        result = self.calculator.calculate(
            case_type="合同纠纷",
            damage_date="2024-01-01"
        )

        # 追踪应包含关键步骤
        trace_str = " ".join(result.calculation_trace)
        self.assertIn("识别纠纷类型", trace_str)
        self.assertIn("截止日", trace_str)


class TestDamagesCalculator(unittest.TestCase):
    """赔偿金额估算器测试"""

    def setUp(self):
        self.calculator = DamagesCalculator()

    def test_personal_injury_basic(self):
        """测试基础人身损害赔偿"""
        result = self.calculator.calculate_personal_injury(
            medical_expenses=50000,
            lost_work_days=60,
            monthly_income=9000,
            hospitalization_days=15,
            region="beijing"
        )

        self.assertEqual(result.damage_type, "人身损害赔偿")
        self.assertGreater(result.total_amount, 50000)  # 至少包含医疗费

        # 检查包含的项目
        item_names = [item.name for item in result.items]
        self.assertIn("医疗费", item_names)
        self.assertIn("误工费", item_names)
        self.assertIn("住院伙食补助费", item_names)

    def test_personal_injury_with_disability(self):
        """测试带伤残的人身损害赔偿"""
        result = self.calculator.calculate_personal_injury(
            medical_expenses=100000,
            lost_work_days=180,
            monthly_income=8000,
            disability_level="九级",
            region="shanghai"
        )

        # 应包含残疾赔偿金
        item_names = [item.name for item in result.items]
        self.assertIn("残疾赔偿金", item_names)

        # 总金额应显著高于医疗费
        self.assertGreater(result.total_amount, 200000)

    def test_labor_dispute_economic_compensation(self):
        """测试经济补偿金计算"""
        result = self.calculator.calculate_labor_dispute(
            work_years=5,
            average_monthly_wage=10000,
            dispute_type="economic_compensation"
        )

        # 经济补偿金 = 月工资 × 工作年限
        expected = 10000 * 5
        self.assertEqual(result.total_amount, expected)

    def test_labor_dispute_illegal_termination(self):
        """测试违法解除赔偿金计算"""
        result = self.calculator.calculate_labor_dispute(
            work_years=3,
            average_monthly_wage=8000,
            dispute_type="illegal_termination"
        )

        # 违法解除 = 经济补偿金 × 2
        expected = 8000 * 3 * 2
        self.assertEqual(result.total_amount, expected)

    def test_labor_dispute_high_income_limit(self):
        """测试高收入限制"""
        # 月工资30000，超过平均工资3倍
        result = self.calculator.calculate_labor_dispute(
            work_years=15,
            average_monthly_wage=30000,
            dispute_type="economic_compensation",
            region="beijing"
        )

        # 北京平均工资约13000，3倍为39000，30000未超限
        # 但工作年限15年，高收入者最高12年
        # 由于30000 < 39000，不触发高收入限制，但年限超过12年部分不计算
        # 此处验证计算合理性
        self.assertGreater(result.total_amount, 0)

    def test_labor_dispute_overtime(self):
        """测试加班费计算"""
        result = self.calculator.calculate_labor_dispute(
            work_years=2,
            average_monthly_wage=6000,
            overtime_hours={
                "workday": 40,    # 40小时工作日加班
                "weekend": 16,    # 16小时周末加班
                "holiday": 8      # 8小时节假日加班
            }
        )

        # 应包含加班费项目
        item_names = [item.name for item in result.items]
        self.assertIn("工作日加班费", item_names)
        self.assertIn("周末加班费", item_names)
        self.assertIn("法定节假日加班费", item_names)

    def test_traffic_accident_with_liability(self):
        """测试交通事故赔偿（含责任比例）"""
        result = self.calculator.calculate_traffic_accident(
            liability_ratio=0.7,  # 主责
            medical_expenses=30000,
            lost_work_days=30,
            monthly_income=6000,
            vehicle_damage=5000,
            region="guangzhou"
        )

        self.assertEqual(result.damage_type, "交通事故赔偿")

        # 验证责任比例应用
        # 总额应约为各项之和 × 0.7
        self.assertGreater(result.total_amount, 0)

    def test_contract_breach_liquidated_damages(self):
        """测试合同违约金计算"""
        result = self.calculator.calculate_contract_breach(
            contract_amount=100000,
            breach_type="liquidated_damages",
            liquidated_damages_rate=0.2  # 20%违约金
        )

        expected = 100000 * 0.2
        self.assertEqual(result.total_amount, expected)

    def test_contract_breach_deposit(self):
        """测试定金双倍返还"""
        result = self.calculator.calculate_contract_breach(
            contract_amount=500000,
            breach_type="deposit",
            deposit_amount=50000
        )

        # 定金双倍返还 = 50000 × 2
        expected = 50000 * 2
        self.assertEqual(result.total_amount, expected)

    def test_contract_breach_excessive_deposit(self):
        """测试超额定金（超过20%部分无效）"""
        result = self.calculator.calculate_contract_breach(
            contract_amount=100000,
            breach_type="deposit",
            deposit_amount=30000  # 超过20%（20000）
        )

        # 有效定金为20000，双倍返还40000
        expected = 20000 * 2
        self.assertEqual(result.total_amount, expected)

        # 应有风险提示
        self.assertTrue(any("超过" in risk for risk in result.risk_factors))

    def test_regional_standards(self):
        """测试地区标准差异"""
        # 北京
        result_bj = self.calculator.calculate_personal_injury(
            hospitalization_days=10,
            region="beijing"
        )

        # 默认地区
        result_default = self.calculator.calculate_personal_injury(
            hospitalization_days=10,
            region="default"
        )

        # 北京的住院伙食补助应高于默认
        # 北京100元/天，默认50元/天
        self.assertGreater(result_bj.total_amount, result_default.total_amount)

    def test_confidence_levels(self):
        """测试可信度评估"""
        # 完整信息
        result_high = self.calculator.calculate_personal_injury(
            medical_expenses=50000,
            lost_work_days=60,
            monthly_income=8000,
            disability_level="十级"
        )

        # 不完整信息
        result_low = self.calculator.calculate_personal_injury(
            medical_expenses=50000
        )

        self.assertGreater(result_high.confidence, result_low.confidence)

    def test_disclaimers(self):
        """测试免责声明"""
        result = self.calculator.calculate_personal_injury(
            medical_expenses=10000
        )

        # 应包含免责声明
        self.assertTrue(len(result.disclaimers) > 0)
        self.assertTrue(any("参考" in d for d in result.disclaimers))

    def test_calculation_trace(self):
        """测试计算追踪"""
        result = self.calculator.calculate_labor_dispute(
            work_years=5,
            average_monthly_wage=10000,
            dispute_type="economic_compensation"
        )

        # 追踪应包含关键计算步骤
        trace_str = " ".join(result.calculation_trace)
        self.assertIn("工作年限", trace_str)
        self.assertIn("平均工资", trace_str)


class TestIntegration(unittest.TestCase):
    """集成测试"""

    def test_limitation_and_damages_together(self):
        """测试时效和赔偿计算器协同使用"""
        limitation_calc = LimitationCalculator()
        damages_calc = DamagesCalculator()

        # 场景：2023年的交通事故，主责，有伤残
        limitation_result = limitation_calc.calculate(
            case_type="交通事故",
            damage_date="2023-06-15",
            reference_date="2024-06-15"
        )

        damages_result = damages_calc.calculate_traffic_accident(
            liability_ratio=0.7,
            medical_expenses=80000,
            lost_work_days=120,
            monthly_income=10000,
            disability_level="八级",
            region="beijing"
        )

        # 验证时效有效
        self.assertIn(limitation_result.status, [LimitationStatus.VALID, LimitationStatus.EXPIRING_SOON])

        # 验证赔偿金额合理
        self.assertGreater(damages_result.total_amount, 100000)

        # 验证都有法律依据
        self.assertTrue(len(limitation_result.legal_basis) > 0)
        for item in damages_result.items:
            self.assertTrue(len(item.legal_basis) > 0)


def run_tests():
    """运行所有测试"""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    suite.addTests(loader.loadTestsFromTestCase(TestLimitationCalculator))
    suite.addTests(loader.loadTestsFromTestCase(TestDamagesCalculator))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    return result


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 3 工具测试")
    print("=" * 60)
    print()

    result = run_tests()

    print()
    print("=" * 60)
    print(f"测试结果: {result.testsRun}个测试")
    print(f"成功: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"失败: {len(result.failures)}")
    print(f"错误: {len(result.errors)}")
    print("=" * 60)

    sys.exit(0 if result.wasSuccessful() else 1)
