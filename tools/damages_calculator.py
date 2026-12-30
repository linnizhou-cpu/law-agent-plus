#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
赔偿金额估算器

基于《民法典》、最高法院司法解释等法律法规，估算各类案件的赔偿金额。

功能：
1. 人身损害赔偿计算
2. 交通事故赔偿计算
3. 劳动争议赔偿计算
4. 合同违约赔偿估算
5. 消费者权益保护赔偿计算

作者: Anthony
日期: 2025-03
"""

import json
import os
from datetime import date
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class DamageType(Enum):
    """赔偿类型"""
    PERSONAL_INJURY = "personal_injury"      # 人身损害
    TRAFFIC_ACCIDENT = "traffic_accident"    # 交通事故
    LABOR_DISPUTE = "labor_dispute"          # 劳动争议
    CONTRACT_BREACH = "contract_breach"      # 合同违约
    CONSUMER = "consumer"                    # 消费者权益


@dataclass
class DamagesItem:
    """单项赔偿"""
    name: str                    # 项目名称
    amount: float               # 金额
    formula: str                # 计算公式
    legal_basis: str           # 法律依据
    confidence: float          # 可信度
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "amount": self.amount,
            "formula": self.formula,
            "legal_basis": self.legal_basis,
            "confidence": self.confidence,
            "notes": self.notes
        }


@dataclass
class DamagesResult:
    """赔偿计算结果"""
    # 基础信息
    damage_type: str                    # 赔偿类型
    region: str                         # 地区

    # 赔偿项目明细
    items: List[DamagesItem]           # 各项赔偿明细
    total_amount: float                # 总金额
    total_range: Tuple[float, float]   # 金额范围

    # 计算过程
    calculation_trace: List[str]       # 计算追踪
    assumptions: List[str]             # 假设条件
    missing_info: List[str]            # 缺失信息

    # 可信度与风险
    confidence: float                  # 整体可信度
    disclaimers: List[str]             # 免责声明
    risk_factors: List[str]            # 风险因素

    def to_dict(self) -> Dict[str, Any]:
        return {
            "damage_type": self.damage_type,
            "region": self.region,
            "items": [item.to_dict() for item in self.items],
            "total_amount": self.total_amount,
            "total_range": list(self.total_range),
            "calculation_trace": self.calculation_trace,
            "assumptions": self.assumptions,
            "missing_info": self.missing_info,
            "confidence": self.confidence,
            "disclaimers": self.disclaimers,
            "risk_factors": self.risk_factors
        }


class DamagesCalculator:
    """
    赔偿金额估算器

    使用方法：
    ```python
    calculator = DamagesCalculator()

    # 人身损害赔偿
    result = calculator.calculate_personal_injury(
        medical_expenses=50000,
        lost_work_days=60,
        monthly_income=8000,
        hospitalization_days=15,
        region="beijing"
    )

    # 劳动争议赔偿
    result = calculator.calculate_labor_dispute(
        work_years=5,
        average_monthly_wage=10000,
        dispute_type="illegal_termination"
    )
    ```
    """

    DATA_VERSION = "1.0.0"

    def __init__(self, data_path: Optional[str] = None):
        """
        初始化计算器

        Args:
            data_path: 法律数据文件路径
        """
        if data_path is None:
            data_path = os.path.join(
                os.path.dirname(__file__),
                "legal_standards",
                "damages_standards.json"
            )

        self.data_path = data_path
        self.legal_data = self._load_legal_data()

    def _load_legal_data(self) -> Dict[str, Any]:
        """加载法律数据"""
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            raise RuntimeError(f"加载赔偿标准数据失败: {e}")

    def calculate_personal_injury(
        self,
        medical_expenses: float = 0,
        lost_work_days: int = 0,
        monthly_income: Optional[float] = None,
        hospitalization_days: int = 0,
        nursing_days: int = 0,
        disability_level: Optional[str] = None,
        age: Optional[int] = None,
        region: str = "default",
        **kwargs
    ) -> DamagesResult:
        """
        计算人身损害赔偿

        Args:
            medical_expenses: 医疗费
            lost_work_days: 误工天数
            monthly_income: 月收入
            hospitalization_days: 住院天数
            nursing_days: 护理天数
            disability_level: 伤残等级（一级到十级）
            age: 受害人年龄
            region: 地区
            **kwargs: 其他参数（交通费、营养费等）

        Returns:
            DamagesResult: 计算结果
        """
        trace = []
        assumptions = []
        missing_info = []
        items = []
        risk_factors = []

        trace.append(f"使用赔偿标准版本: {self.legal_data.get('version', 'unknown')}")
        trace.append(f"计算地区: {region}")

        # 获取地区标准
        regional_data = self._get_regional_standards(region)

        # 1. 医疗费
        if medical_expenses > 0:
            items.append(DamagesItem(
                name="医疗费",
                amount=medical_expenses,
                formula=f"实际发生: {medical_expenses}元",
                legal_basis="民法典第1179条",
                confidence=0.95,
                notes=["需提供医疗费收据、病历等证据"]
            ))
            trace.append(f"医疗费: {medical_expenses}元")

        # 2. 误工费
        if lost_work_days > 0:
            daily_income = self._calculate_daily_income(monthly_income, regional_data, assumptions)
            lost_wages = daily_income * lost_work_days

            items.append(DamagesItem(
                name="误工费",
                amount=lost_wages,
                formula=f"日收入{daily_income:.0f}元 × {lost_work_days}天",
                legal_basis="最高法人身损害赔偿司法解释第20条",
                confidence=0.8 if monthly_income else 0.6,
                notes=["需提供收入证明、误工证明"]
            ))
            trace.append(f"误工费: {lost_wages:.0f}元")

        # 3. 护理费
        if nursing_days > 0:
            daily_nursing_rate = self._get_nursing_rate(region)
            nursing_fee = daily_nursing_rate * nursing_days

            items.append(DamagesItem(
                name="护理费",
                amount=nursing_fee,
                formula=f"日护理费{daily_nursing_rate}元 × {nursing_days}天",
                legal_basis="最高法人身损害赔偿司法解释第21条",
                confidence=0.7,
                notes=["需医嘱或鉴定意见确定护理期限"]
            ))
            trace.append(f"护理费: {nursing_fee}元")

        # 4. 住院伙食补助费
        if hospitalization_days > 0:
            daily_food_rate = self._get_food_subsidy_rate(region)
            food_subsidy = daily_food_rate * hospitalization_days

            items.append(DamagesItem(
                name="住院伙食补助费",
                amount=food_subsidy,
                formula=f"日补助{daily_food_rate}元 × {hospitalization_days}天",
                legal_basis="最高法人身损害赔偿司法解释第23条",
                confidence=0.85,
                notes=[]
            ))
            trace.append(f"住院伙食补助费: {food_subsidy}元")

        # 5. 交通费（估算）
        if kwargs.get("transportation_fee"):
            transport = kwargs["transportation_fee"]
        elif medical_expenses > 0:
            # 按医疗费比例估算
            transport = min(medical_expenses * 0.1, 2000)
            assumptions.append(f"交通费按医疗费10%估算: {transport:.0f}元")
        else:
            transport = 0

        if transport > 0:
            items.append(DamagesItem(
                name="交通费",
                amount=transport,
                formula="实际发生或按医疗费10%估算",
                legal_basis="最高法人身损害赔偿司法解释第22条",
                confidence=0.6,
                notes=["需提供交通费票据"]
            ))
            trace.append(f"交通费: {transport:.0f}元")

        # 6. 营养费
        nutrition_days = kwargs.get("nutrition_days", 0)
        if nutrition_days > 0:
            daily_nutrition = self._get_nutrition_rate(region)
            nutrition_fee = daily_nutrition * nutrition_days

            items.append(DamagesItem(
                name="营养费",
                amount=nutrition_fee,
                formula=f"日标准{daily_nutrition}元 × {nutrition_days}天",
                legal_basis="最高法人身损害赔偿司法解释第24条",
                confidence=0.7,
                notes=["需医嘱或鉴定意见"]
            ))
            trace.append(f"营养费: {nutrition_fee}元")

        # 7. 残疾赔偿金
        if disability_level:
            disability_compensation = self._calculate_disability_compensation(
                disability_level=disability_level,
                age=age,
                regional_data=regional_data,
                trace=trace,
                assumptions=assumptions
            )

            if disability_compensation > 0:
                coefficients = self.legal_data["damages_standards"]["personal_injury"]["items"][6]["disability_coefficients"]
                coef = coefficients.get(disability_level, 0.1)

                items.append(DamagesItem(
                    name="残疾赔偿金",
                    amount=disability_compensation,
                    formula=f"人均可支配收入 × 20年 × {coef}系数",
                    legal_basis="民法典及人身损害赔偿司法解释",
                    confidence=0.85,
                    notes=["2022年起城乡统一按城镇标准"]
                ))

        # 计算总计
        total = sum(item.amount for item in items)
        total_range = (total * 0.8, total * 1.2)  # ±20%波动范围

        # 评估可信度
        confidence = self._calculate_confidence(
            has_all_required=bool(medical_expenses and lost_work_days),
            has_assumptions=bool(assumptions),
            has_disability=bool(disability_level)
        )

        # 风险因素
        if not monthly_income:
            risk_factors.append("收入不明，误工费可能被调整")
        if disability_level and not kwargs.get("disability_certificate"):
            risk_factors.append("伤残等级需司法鉴定确认")

        # 免责声明
        disclaimers = [
            "本计算结果仅供参考，不构成法律意见",
            "实际赔偿金额以法院判决或调解为准",
            "建议咨询专业律师获取准确评估"
        ]

        return DamagesResult(
            damage_type="人身损害赔偿",
            region=region,
            items=items,
            total_amount=total,
            total_range=total_range,
            calculation_trace=trace,
            assumptions=assumptions,
            missing_info=missing_info,
            confidence=confidence,
            disclaimers=disclaimers,
            risk_factors=risk_factors
        )

    def calculate_labor_dispute(
        self,
        work_years: float,
        average_monthly_wage: float,
        dispute_type: str = "economic_compensation",
        unpaid_wages: float = 0,
        overtime_hours: Dict[str, float] = None,
        unused_annual_leave: int = 0,
        region: str = "default",
        **kwargs
    ) -> DamagesResult:
        """
        计算劳动争议赔偿

        Args:
            work_years: 工作年限
            average_monthly_wage: 离职前12个月平均工资
            dispute_type: 争议类型
                - economic_compensation: 经济补偿金
                - illegal_termination: 违法解除赔偿金
                - no_contract: 未签合同双倍工资
            unpaid_wages: 欠发工资
            overtime_hours: 加班小时 {"workday": 10, "weekend": 5, "holiday": 0}
            unused_annual_leave: 未休年假天数
            region: 地区

        Returns:
            DamagesResult: 计算结果
        """
        trace = []
        assumptions = []
        missing_info = []
        items = []
        risk_factors = []

        trace.append(f"劳动争议赔偿计算")
        trace.append(f"工作年限: {work_years}年")
        trace.append(f"平均工资: {average_monthly_wage}元/月")

        # 获取地区平均工资（用于高收入限制判断）
        regional_data = self._get_regional_standards(region)
        local_avg_wage = regional_data.get("average_wage", 9500)

        # 1. 欠发工资
        if unpaid_wages > 0:
            items.append(DamagesItem(
                name="欠发工资",
                amount=unpaid_wages,
                formula="实际欠发金额",
                legal_basis="劳动法第50条",
                confidence=0.95,
                notes=[]
            ))
            trace.append(f"欠发工资: {unpaid_wages}元")

        # 2. 经济补偿金/赔偿金
        if dispute_type in ["economic_compensation", "illegal_termination"]:
            # 检查是否为高收入
            monthly_limit = local_avg_wage * 3
            calc_wage = min(average_monthly_wage, monthly_limit)
            max_years = 12

            # 计算年限
            actual_years = min(work_years, max_years) if average_monthly_wage > monthly_limit else work_years

            # 经济补偿金
            if dispute_type == "economic_compensation":
                compensation = calc_wage * actual_years
                formula_desc = f"月工资{calc_wage:.0f}元 × {actual_years}年"

                items.append(DamagesItem(
                    name="经济补偿金",
                    amount=compensation,
                    formula=formula_desc,
                    legal_basis="劳动合同法第46、47条",
                    confidence=0.9,
                    notes=["高收入者按当地平均工资3倍计算，最高12年"] if average_monthly_wage > monthly_limit else []
                ))
                trace.append(f"经济补偿金: {compensation:.0f}元")

            # 违法解除赔偿金
            elif dispute_type == "illegal_termination":
                compensation = calc_wage * actual_years * 2
                formula_desc = f"月工资{calc_wage:.0f}元 × {actual_years}年 × 2"

                items.append(DamagesItem(
                    name="违法解除赔偿金",
                    amount=compensation,
                    formula=formula_desc,
                    legal_basis="劳动合同法第87条",
                    confidence=0.85,
                    notes=["违法解除需支付双倍经济补偿金"]
                ))
                trace.append(f"违法解除赔偿金: {compensation:.0f}元")

        # 3. 未签合同双倍工资
        if dispute_type == "no_contract":
            double_wage = average_monthly_wage * 11
            items.append(DamagesItem(
                name="未签合同双倍工资",
                amount=double_wage,
                formula=f"月工资{average_monthly_wage}元 × 11个月",
                legal_basis="劳动合同法第82条",
                confidence=0.85,
                notes=["入职超过一个月不满一年未签合同适用"]
            ))
            trace.append(f"未签合同双倍工资: {double_wage}元")

        # 4. 加班费
        if overtime_hours:
            hourly_rate = average_monthly_wage / 21.75 / 8
            total_overtime = 0

            # 工作日加班
            if overtime_hours.get("workday", 0) > 0:
                amount = hourly_rate * 1.5 * overtime_hours["workday"]
                total_overtime += amount
                items.append(DamagesItem(
                    name="工作日加班费",
                    amount=amount,
                    formula=f"时薪{hourly_rate:.1f}元 × 1.5 × {overtime_hours['workday']}小时",
                    legal_basis="劳动法第44条",
                    confidence=0.7,
                    notes=["需提供加班证据"]
                ))

            # 周末加班
            if overtime_hours.get("weekend", 0) > 0:
                amount = hourly_rate * 2.0 * overtime_hours["weekend"]
                total_overtime += amount
                items.append(DamagesItem(
                    name="周末加班费",
                    amount=amount,
                    formula=f"时薪{hourly_rate:.1f}元 × 2.0 × {overtime_hours['weekend']}小时",
                    legal_basis="劳动法第44条",
                    confidence=0.7,
                    notes=["需提供加班证据"]
                ))

            # 法定节假日加班
            if overtime_hours.get("holiday", 0) > 0:
                amount = hourly_rate * 3.0 * overtime_hours["holiday"]
                total_overtime += amount
                items.append(DamagesItem(
                    name="法定节假日加班费",
                    amount=amount,
                    formula=f"时薪{hourly_rate:.1f}元 × 3.0 × {overtime_hours['holiday']}小时",
                    legal_basis="劳动法第44条",
                    confidence=0.7,
                    notes=["需提供加班证据"]
                ))

            trace.append(f"加班费合计: {total_overtime:.0f}元")

        # 5. 未休年假工资
        if unused_annual_leave > 0:
            daily_wage = average_monthly_wage / 21.75
            leave_compensation = daily_wage * 3 * unused_annual_leave  # 300%，含正常工资

            items.append(DamagesItem(
                name="未休年休假工资",
                amount=leave_compensation,
                formula=f"日工资{daily_wage:.0f}元 × 300% × {unused_annual_leave}天",
                legal_basis="职工带薪年休假条例第5条",
                confidence=0.8,
                notes=["需证明未安排年假"]
            ))
            trace.append(f"未休年假工资: {leave_compensation:.0f}元")

        # 计算总计
        total = sum(item.amount for item in items)
        total_range = (total * 0.7, total * 1.3)

        confidence = self._calculate_confidence(
            has_all_required=bool(work_years and average_monthly_wage),
            has_assumptions=bool(assumptions),
            has_disability=False
        )

        disclaimers = [
            "本计算结果仅供参考，不构成法律意见",
            "劳动仲裁结果可能与计算有差异",
            "建议咨询劳动法专业律师"
        ]

        return DamagesResult(
            damage_type="劳动争议赔偿",
            region=region,
            items=items,
            total_amount=total,
            total_range=total_range,
            calculation_trace=trace,
            assumptions=assumptions,
            missing_info=missing_info,
            confidence=confidence,
            disclaimers=disclaimers,
            risk_factors=risk_factors
        )

    def calculate_traffic_accident(
        self,
        liability_ratio: float,
        medical_expenses: float = 0,
        lost_work_days: int = 0,
        monthly_income: Optional[float] = None,
        hospitalization_days: int = 0,
        disability_level: Optional[str] = None,
        vehicle_damage: float = 0,
        region: str = "default",
        **kwargs
    ) -> DamagesResult:
        """
        计算交通事故赔偿

        Args:
            liability_ratio: 责任比例 (0-1)
            medical_expenses: 医疗费
            lost_work_days: 误工天数
            monthly_income: 月收入
            hospitalization_days: 住院天数
            disability_level: 伤残等级
            vehicle_damage: 车辆损失
            region: 地区

        Returns:
            DamagesResult: 计算结果
        """
        trace = []
        assumptions = []
        items = []
        risk_factors = []

        trace.append(f"交通事故赔偿计算")
        trace.append(f"责任比例: {liability_ratio * 100:.0f}%")

        # 先按人身损害计算全部金额
        personal_injury_result = self.calculate_personal_injury(
            medical_expenses=medical_expenses,
            lost_work_days=lost_work_days,
            monthly_income=monthly_income,
            hospitalization_days=hospitalization_days,
            nursing_days=kwargs.get("nursing_days", hospitalization_days),
            disability_level=disability_level,
            region=region,
            **kwargs
        )

        # 添加人身损害项目
        for item in personal_injury_result.items:
            items.append(item)
            trace.append(f"{item.name}: {item.amount:.0f}元")

        # 车辆损失
        if vehicle_damage > 0:
            items.append(DamagesItem(
                name="车辆损失",
                amount=vehicle_damage,
                formula="实际维修费用",
                legal_basis="民法典第1184条",
                confidence=0.85,
                notes=["需提供维修发票或定损报告"]
            ))
            trace.append(f"车辆损失: {vehicle_damage}元")

        # 计算总额（应用责任比例）
        total_before_ratio = sum(item.amount for item in items)
        total = total_before_ratio * liability_ratio

        trace.append(f"赔偿总额（责任比例前）: {total_before_ratio:.0f}元")
        trace.append(f"赔偿总额（责任比例后）: {total:.0f}元")

        total_range = (total * 0.7, total * 1.3)

        # 交强险提示
        insurance_limit = self.legal_data["damages_standards"]["traffic_accident"]["special_rules"]["insurance_coverage"]["compulsory_insurance_limit"]

        risk_factors.append(f"交强险医疗费限额: {insurance_limit['medical']}元")
        risk_factors.append(f"交强险死亡伤残限额: {insurance_limit['death_injury']}元")

        confidence = self._calculate_confidence(
            has_all_required=bool(medical_expenses),
            has_assumptions=bool(assumptions),
            has_disability=bool(disability_level)
        )

        disclaimers = [
            "本计算未扣除交强险已赔付部分",
            "实际赔偿需考虑保险赔付情况",
            "建议咨询交通事故专业律师"
        ]

        return DamagesResult(
            damage_type="交通事故赔偿",
            region=region,
            items=items,
            total_amount=total,
            total_range=total_range,
            calculation_trace=trace,
            assumptions=assumptions,
            missing_info=personal_injury_result.missing_info,
            confidence=confidence,
            disclaimers=disclaimers,
            risk_factors=risk_factors
        )

    def calculate_contract_breach(
        self,
        contract_amount: float,
        breach_type: str = "liquidated_damages",
        actual_loss: Optional[float] = None,
        liquidated_damages_rate: Optional[float] = None,
        deposit_amount: Optional[float] = None,
        delay_days: int = 0,
        **kwargs
    ) -> DamagesResult:
        """
        计算合同违约赔偿

        Args:
            contract_amount: 合同标的额
            breach_type: 违约类型
                - liquidated_damages: 违约金
                - actual_loss: 实际损失
                - deposit: 定金
            actual_loss: 实际损失金额
            liquidated_damages_rate: 约定违约金比例
            deposit_amount: 定金金额
            delay_days: 延期天数

        Returns:
            DamagesResult: 计算结果
        """
        trace = []
        assumptions = []
        items = []
        risk_factors = []

        trace.append(f"合同违约赔偿计算")
        trace.append(f"合同标的: {contract_amount}元")

        # 1. 违约金
        if breach_type == "liquidated_damages":
            if liquidated_damages_rate:
                damages = contract_amount * liquidated_damages_rate
                formula = f"合同标的 × {liquidated_damages_rate * 100}%"
            elif delay_days > 0:
                # 按LPR计算逾期违约金
                lpr_rate = 0.035  # 假设LPR为3.5%
                damages = contract_amount * lpr_rate / 365 * delay_days
                formula = f"合同标的 × LPR ÷ 365 × {delay_days}天"
                assumptions.append(f"假设LPR为{lpr_rate * 100}%")
            else:
                # 默认按30%计算
                damages = contract_amount * 0.3
                formula = "合同标的 × 30%（参考标准）"
                assumptions.append("违约金按合同标的30%估算")

            items.append(DamagesItem(
                name="违约金",
                amount=damages,
                formula=formula,
                legal_basis="民法典第585条",
                confidence=0.6,
                notes=["约定的违约金过高或过低可请求调整"]
            ))
            trace.append(f"违约金: {damages:.0f}元")

        # 2. 实际损失
        if breach_type == "actual_loss" and actual_loss:
            items.append(DamagesItem(
                name="实际损失",
                amount=actual_loss,
                formula="实际发生损失",
                legal_basis="民法典第584条",
                confidence=0.8,
                notes=["需提供损失证据"]
            ))
            trace.append(f"实际损失: {actual_loss}元")

        # 3. 定金
        if breach_type == "deposit" and deposit_amount:
            # 检查定金是否超过20%
            max_deposit = contract_amount * 0.2
            if deposit_amount > max_deposit:
                risk_factors.append(f"定金超过合同标的20%（上限{max_deposit:.0f}元）")
                effective_deposit = max_deposit
            else:
                effective_deposit = deposit_amount

            # 双倍返还
            damages = effective_deposit * 2

            items.append(DamagesItem(
                name="定金双倍返还",
                amount=damages,
                formula=f"定金{effective_deposit:.0f}元 × 2",
                legal_basis="民法典第587条",
                confidence=0.85,
                notes=["收受定金方违约需双倍返还"]
            ))
            trace.append(f"定金双倍返还: {damages:.0f}元")

        total = sum(item.amount for item in items)
        total_range = (total * 0.5, total * 1.5)  # 合同纠纷波动较大

        confidence = self._calculate_confidence(
            has_all_required=bool(contract_amount),
            has_assumptions=bool(assumptions),
            has_disability=False
        ) * 0.8  # 合同纠纷不确定性更高

        disclaimers = [
            "合同纠纷赔偿金额不确定性较大",
            "法院可能根据实际情况调整违约金",
            "建议通过协商或诉讼确定具体金额"
        ]

        return DamagesResult(
            damage_type="合同违约赔偿",
            region="default",
            items=items,
            total_amount=total,
            total_range=total_range,
            calculation_trace=trace,
            assumptions=assumptions,
            missing_info=[],
            confidence=confidence,
            disclaimers=disclaimers,
            risk_factors=risk_factors
        )

    # 辅助方法
    def _get_regional_standards(self, region: str) -> Dict[str, float]:
        """获取地区标准数据"""
        regional = self.legal_data.get("regional_standards", {})

        # 标准化地区名
        region_key = region.lower().replace("市", "")

        return {
            "per_capita_income": regional.get("per_capita_disposable_income", {}).get(region_key, 52000),
            "per_capita_consumption": regional.get("per_capita_consumption", {}).get(region_key, 32000),
            "average_wage": regional.get("average_wage", {}).get(region_key, 9500)
        }

    def _calculate_daily_income(
        self,
        monthly_income: Optional[float],
        regional_data: Dict,
        assumptions: List[str]
    ) -> float:
        """计算日收入"""
        if monthly_income:
            return monthly_income / 21.75

        # 使用地区平均工资
        avg_wage = regional_data.get("average_wage", 9500)
        assumptions.append(f"收入不明，按地区平均工资{avg_wage}元/月估算")
        return avg_wage / 21.75

    def _get_nursing_rate(self, region: str) -> float:
        """获取护理费日标准"""
        standards = self.legal_data["damages_standards"]["personal_injury"]["items"][2].get("default_daily_rate", {})
        region_key = region.lower().replace("市", "")
        return standards.get(region_key, standards.get("default", 150))

    def _get_food_subsidy_rate(self, region: str) -> float:
        """获取住院伙食补助日标准"""
        standards = self.legal_data["damages_standards"]["personal_injury"]["items"][5].get("daily_standards", {})
        region_key = region.lower().replace("市", "")
        return standards.get(region_key, standards.get("default", 50))

    def _get_nutrition_rate(self, region: str) -> float:
        """获取营养费日标准"""
        standards = self.legal_data["damages_standards"]["personal_injury"]["items"][6].get("daily_standards", {})
        region_key = region.lower().replace("市", "")
        return standards.get(region_key, standards.get("default", 30))

    def _calculate_disability_compensation(
        self,
        disability_level: str,
        age: Optional[int],
        regional_data: Dict,
        trace: List[str],
        assumptions: List[str]
    ) -> float:
        """计算残疾赔偿金"""
        coefficients = self.legal_data["damages_standards"]["personal_injury"]["items"][6]["disability_coefficients"]
        coef = coefficients.get(disability_level, 0.1)

        # 基础年限
        years = 20

        # 年龄调整
        if age:
            if age >= 75:
                years = 5
            elif age >= 60:
                years = max(5, 20 - (age - 60))
            trace.append(f"受害人年龄{age}岁，计算年限{years}年")

        # 计算基数（人均可支配收入）
        base_income = regional_data.get("per_capita_income", 52000)

        compensation = base_income * years * coef
        trace.append(f"残疾赔偿金: {base_income} × {years}年 × {coef} = {compensation:.0f}元")

        return compensation

    def _calculate_confidence(
        self,
        has_all_required: bool,
        has_assumptions: bool,
        has_disability: bool
    ) -> float:
        """计算可信度"""
        confidence = 0.5

        if has_all_required:
            confidence += 0.3

        if not has_assumptions:
            confidence += 0.1

        if has_disability:
            confidence += 0.1

        return min(max(confidence, 0.3), 0.9)


# 便捷函数
def calculate_personal_injury_damages(**kwargs) -> Dict[str, Any]:
    """人身损害赔偿便捷计算"""
    calculator = DamagesCalculator()
    result = calculator.calculate_personal_injury(**kwargs)
    return result.to_dict()


def calculate_labor_damages(**kwargs) -> Dict[str, Any]:
    """劳动争议赔偿便捷计算"""
    calculator = DamagesCalculator()
    result = calculator.calculate_labor_dispute(**kwargs)
    return result.to_dict()


# 命令行入口
if __name__ == "__main__":
    print("=" * 60)
    print("赔偿金额估算器")
    print("=" * 60)

    calculator = DamagesCalculator()

    # 示例1: 人身损害
    print("\n【示例1】人身损害赔偿")
    print("-" * 40)
    result = calculator.calculate_personal_injury(
        medical_expenses=50000,
        lost_work_days=60,
        monthly_income=8000,
        hospitalization_days=15,
        nursing_days=30,
        region="beijing"
    )

    print(f"赔偿项目:")
    for item in result.items:
        print(f"  - {item.name}: {item.amount:.0f}元")
    print(f"\n总计: {result.total_amount:.0f}元")
    print(f"范围: {result.total_range[0]:.0f} - {result.total_range[1]:.0f}元")
    print(f"可信度: {result.confidence:.0%}")

    # 示例2: 劳动争议
    print("\n【示例2】劳动争议赔偿")
    print("-" * 40)
    result = calculator.calculate_labor_dispute(
        work_years=5,
        average_monthly_wage=10000,
        dispute_type="illegal_termination"
    )

    print(f"赔偿项目:")
    for item in result.items:
        print(f"  - {item.name}: {item.amount:.0f}元")
    print(f"\n总计: {result.total_amount:.0f}元")
    print(f"可信度: {result.confidence:.0%}")

    # 示例3: 交通事故
    print("\n【示例3】交通事故赔偿")
    print("-" * 40)
    result = calculator.calculate_traffic_accident(
        liability_ratio=0.7,
        medical_expenses=30000,
        lost_work_days=30,
        monthly_income=6000,
        hospitalization_days=10,
        vehicle_damage=5000,
        region="shanghai"
    )

    print(f"赔偿项目:")
    for item in result.items:
        print(f"  - {item.name}: {item.amount:.0f}元")
    print(f"\n总计（责任比例后）: {result.total_amount:.0f}元")

    print("\n" + "=" * 60)
