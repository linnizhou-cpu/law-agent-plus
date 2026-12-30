#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
诉讼时效计算器

基于《中华人民共和国民法典》等法律法规，计算民事权利的诉讼时效。

功能：
1. 根据纠纷类型自动识别诉讼时效
2. 计算时效起止日期
3. 判断是否已过时效
4. 提供计算依据和法律条文
5. 支持时效中止/中断的考量

作者: Anthony
日期: 2025-03
"""

import json
import os
from datetime import datetime, date, timedelta
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class LimitationStatus(Enum):
    """时效状态"""
    VALID = "valid"           # 在时效期内
    EXPIRED = "expired"       # 已过时效
    EXPIRING_SOON = "expiring_soon"  # 即将过期（6个月内）
    SUSPENDED = "suspended"   # 时效中止
    UNKNOWN = "unknown"       # 无法判断


@dataclass
class LimitationResult:
    """时效计算结果"""
    # 基础信息
    case_type: str                      # 纠纷类型
    limitation_years: float             # 时效年数
    legal_basis: str                    # 法律依据

    # 日期信息
    start_date: Optional[date]          # 起算日
    deadline_date: Optional[date]       # 截止日
    days_remaining: Optional[int]       # 剩余天数

    # 状态信息
    status: LimitationStatus            # 时效状态
    is_expired: bool                    # 是否已过期

    # 计算过程
    calculation_trace: List[str]        # 计算追踪
    assumptions: List[str]              # 假设条件

    # 可信度
    confidence: float                   # 结果可信度 (0-1)
    disclaimers: List[str]              # 免责声明

    # 其他
    notes: List[str] = field(default_factory=list)  # 备注

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "case_type": self.case_type,
            "limitation_years": self.limitation_years,
            "legal_basis": self.legal_basis,
            "start_date": self.start_date.isoformat() if self.start_date else None,
            "deadline_date": self.deadline_date.isoformat() if self.deadline_date else None,
            "days_remaining": self.days_remaining,
            "status": self.status.value,
            "is_expired": self.is_expired,
            "calculation_trace": self.calculation_trace,
            "assumptions": self.assumptions,
            "confidence": self.confidence,
            "disclaimers": self.disclaimers,
            "notes": self.notes
        }


class LimitationCalculator:
    """
    诉讼时效计算器

    使用方法：
    ```python
    calculator = LimitationCalculator()

    # 基本计算
    result = calculator.calculate(
        case_type="合同纠纷",
        damage_date="2023-01-15"
    )

    # 带中止/中断的计算
    result = calculator.calculate(
        case_type="劳动争议",
        damage_date="2023-06-01",
        suspension_periods=[
            {"start": "2023-08-01", "end": "2023-10-01", "reason": "不可抗力"}
        ],
        interruption_dates=["2024-01-15"]
    )
    ```
    """

    # 数据版本信息
    DATA_VERSION = "1.0.0"

    def __init__(self, data_path: Optional[str] = None):
        """
        初始化计算器

        Args:
            data_path: 法律数据文件路径，默认使用内置数据
        """
        if data_path is None:
            data_path = os.path.join(
                os.path.dirname(__file__),
                "legal_standards",
                "statute_of_limitations.json"
            )

        self.data_path = data_path
        self.legal_data = self._load_legal_data()

    def _load_legal_data(self) -> Dict[str, Any]:
        """加载法律数据"""
        try:
            with open(self.data_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            raise RuntimeError(f"加载法律数据失败: {e}")

    def calculate(
        self,
        case_type: str,
        damage_date: Optional[str] = None,
        knowledge_date: Optional[str] = None,
        suspension_periods: Optional[List[Dict]] = None,
        interruption_dates: Optional[List[str]] = None,
        reference_date: Optional[str] = None
    ) -> LimitationResult:
        """
        计算诉讼时效

        Args:
            case_type: 纠纷类型（如"合同纠纷"、"劳动争议"等）
            damage_date: 权利受损日期（格式：YYYY-MM-DD）
            knowledge_date: 知道或应当知道权利受损的日期
            suspension_periods: 时效中止期间列表
            interruption_dates: 时效中断日期列表
            reference_date: 参照日期（默认为今天）

        Returns:
            LimitationResult: 计算结果
        """
        # 初始化计算追踪
        trace = []
        assumptions = []
        disclaimers = []
        notes = []

        # 添加数据版本信息
        trace.append(f"使用法律数据版本: {self.legal_data.get('version', 'unknown')}")
        trace.append(f"数据最后更新: {self.legal_data.get('last_updated', 'unknown')}")

        # 获取参考日期
        ref_date = self._parse_date(reference_date) if reference_date else date.today()
        trace.append(f"参照日期: {ref_date}")

        # 1. 识别纠纷类型和时效规则
        limitation_rule = self._identify_limitation_rule(case_type, trace)

        # 2. 确定起算日
        start_date = self._determine_start_date(
            damage_date=damage_date,
            knowledge_date=knowledge_date,
            rule=limitation_rule,
            trace=trace,
            assumptions=assumptions
        )

        # 3. 计算基础截止日
        base_deadline = self._calculate_base_deadline(
            start_date=start_date,
            years=limitation_rule["period_years"],
            trace=trace
        )

        # 4. 处理时效中止
        effective_deadline = base_deadline
        if suspension_periods:
            effective_deadline = self._apply_suspensions(
                base_deadline=base_deadline,
                start_date=start_date,
                suspension_periods=suspension_periods,
                trace=trace
            )

        # 5. 处理时效中断
        if interruption_dates:
            effective_deadline = self._apply_interruptions(
                original_start=start_date,
                interruption_dates=interruption_dates,
                years=limitation_rule["period_years"],
                trace=trace
            )

        # 6. 计算剩余天数和状态
        days_remaining = None
        status = LimitationStatus.UNKNOWN
        is_expired = False

        if effective_deadline:
            days_remaining = (effective_deadline - ref_date).days

            if days_remaining < 0:
                status = LimitationStatus.EXPIRED
                is_expired = True
                trace.append(f"时效已过期 {abs(days_remaining)} 天")
            elif days_remaining <= 180:  # 6个月内
                status = LimitationStatus.EXPIRING_SOON
                trace.append(f"时效即将在 {days_remaining} 天后过期")
            else:
                status = LimitationStatus.VALID
                trace.append(f"时效有效，剩余 {days_remaining} 天")

        # 7. 检查最长时效
        if damage_date:
            damage_dt = self._parse_date(damage_date)
            max_years = self.legal_data["statute_of_limitations"]["general"].get("max_period_years", 20)
            max_deadline = damage_dt + timedelta(days=max_years * 365)

            if ref_date > max_deadline:
                status = LimitationStatus.EXPIRED
                is_expired = True
                notes.append(f"已超过最长保护期{max_years}年，自权利受损日起算")

        # 8. 计算可信度
        confidence = self._calculate_confidence(
            has_exact_start=start_date is not None,
            has_suspensions=bool(suspension_periods),
            has_interruptions=bool(interruption_dates),
            rule_match_score=limitation_rule.get("match_score", 1.0)
        )

        # 9. 添加免责声明
        disclaimers.extend([
            "本计算结果仅供参考，不构成法律意见",
            "具体时效以法院认定为准",
            "建议咨询专业律师获取准确法律建议"
        ])

        if assumptions:
            disclaimers.append(f"计算基于以下假设：{', '.join(assumptions)}")

        return LimitationResult(
            case_type=limitation_rule.get("type", case_type),
            limitation_years=limitation_rule["period_years"],
            legal_basis=limitation_rule["legal_basis"],
            start_date=start_date,
            deadline_date=effective_deadline,
            days_remaining=days_remaining,
            status=status,
            is_expired=is_expired,
            calculation_trace=trace,
            assumptions=assumptions,
            confidence=confidence,
            disclaimers=disclaimers,
            notes=notes
        )

    def _identify_limitation_rule(
        self,
        case_type: str,
        trace: List[str]
    ) -> Dict[str, Any]:
        """识别适用的时效规则"""
        trace.append(f"识别纠纷类型: {case_type}")

        # 获取特殊类型列表
        special_types = self.legal_data["statute_of_limitations"]["special_types"]
        general_rule = self.legal_data["statute_of_limitations"]["general"]

        # 尝试匹配特殊类型
        for rule in special_types:
            if rule["type"] == case_type:
                trace.append(f"匹配到特殊时效规则: {rule['type']}")
                return {**rule, "match_score": 1.0}

            # 关键词匹配
            keywords = rule.get("keywords", [])
            for keyword in keywords:
                if keyword in case_type:
                    trace.append(f"通过关键词'{keyword}'匹配到: {rule['type']}")
                    return {**rule, "match_score": 0.8}

        # 使用普通时效
        trace.append(f"使用普通诉讼时效: {general_rule['period_years']}年")
        return {
            "type": case_type,
            "period_years": general_rule["period_years"],
            "legal_basis": general_rule["legal_basis"],
            "match_score": 0.6
        }

    def _determine_start_date(
        self,
        damage_date: Optional[str],
        knowledge_date: Optional[str],
        rule: Dict[str, Any],
        trace: List[str],
        assumptions: List[str]
    ) -> Optional[date]:
        """确定时效起算日"""
        # 优先使用知情日
        if knowledge_date:
            start_date = self._parse_date(knowledge_date)
            trace.append(f"使用知情日作为起算日: {start_date}")
            return start_date

        # 使用权利受损日
        if damage_date:
            start_date = self._parse_date(damage_date)
            trace.append(f"使用权利受损日作为起算日: {start_date}")
            assumptions.append("假设知情日=权利受损日")
            return start_date

        trace.append("未提供起算日，无法计算截止日")
        return None

    def _calculate_base_deadline(
        self,
        start_date: Optional[date],
        years: float,
        trace: List[str]
    ) -> Optional[date]:
        """计算基础截止日"""
        if not start_date:
            return None

        # 使用365.25天来近似一年（考虑闰年）
        days = int(years * 365.25)
        deadline = start_date + timedelta(days=days)

        trace.append(f"基础时效: {years}年 = {days}天")
        trace.append(f"基础截止日: {deadline}")

        return deadline

    def _apply_suspensions(
        self,
        base_deadline: date,
        start_date: date,
        suspension_periods: List[Dict],
        trace: List[str]
    ) -> date:
        """应用时效中止"""
        total_suspension_days = 0

        for period in suspension_periods:
            susp_start = self._parse_date(period["start"])
            susp_end = self._parse_date(period["end"])
            reason = period.get("reason", "未知原因")

            # 计算中止期间
            susp_days = (susp_end - susp_start).days
            total_suspension_days += susp_days

            trace.append(f"时效中止: {susp_start} 至 {susp_end} ({susp_days}天), 原因: {reason}")

        # 延长截止日
        new_deadline = base_deadline + timedelta(days=total_suspension_days)
        trace.append(f"因中止延长截止日: {base_deadline} -> {new_deadline}")

        return new_deadline

    def _apply_interruptions(
        self,
        original_start: date,
        interruption_dates: List[str],
        years: float,
        trace: List[str]
    ) -> date:
        """应用时效中断"""
        # 找到最后一次中断日
        last_interruption = None
        for int_date_str in sorted(interruption_dates):
            int_date = self._parse_date(int_date_str)
            if last_interruption is None or int_date > last_interruption:
                last_interruption = int_date

        if last_interruption:
            trace.append(f"时效中断，从最后中断日重新计算: {last_interruption}")
            return self._calculate_base_deadline(last_interruption, years, trace) or date.today()

        return self._calculate_base_deadline(original_start, years, trace) or date.today()

    def _parse_date(self, date_str: str) -> date:
        """解析日期字符串"""
        if isinstance(date_str, date):
            return date_str

        # 尝试多种格式
        formats = ["%Y-%m-%d", "%Y/%m/%d", "%Y年%m月%d日"]
        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt).date()
            except ValueError:
                continue

        raise ValueError(f"无法解析日期: {date_str}")

    def _calculate_confidence(
        self,
        has_exact_start: bool,
        has_suspensions: bool,
        has_interruptions: bool,
        rule_match_score: float
    ) -> float:
        """计算结果可信度"""
        confidence = 0.5  # 基础可信度

        # 精确起算日加分
        if has_exact_start:
            confidence += 0.2

        # 规则匹配度
        confidence += rule_match_score * 0.2

        # 复杂情况减分
        if has_suspensions:
            confidence -= 0.1
        if has_interruptions:
            confidence -= 0.1

        return min(max(confidence, 0.1), 0.95)  # 限制在0.1-0.95之间

    def get_supported_case_types(self) -> List[str]:
        """获取支持的纠纷类型列表"""
        special_types = self.legal_data["statute_of_limitations"]["special_types"]
        return [rule["type"] for rule in special_types]

    def get_case_type_info(self, case_type: str) -> Dict[str, Any]:
        """获取特定纠纷类型的时效信息"""
        special_types = self.legal_data["statute_of_limitations"]["special_types"]

        for rule in special_types:
            if rule["type"] == case_type:
                return {
                    "type": rule["type"],
                    "period_years": rule["period_years"],
                    "legal_basis": rule["legal_basis"],
                    "start_event": rule.get("start_event", ""),
                    "note": rule.get("note", "")
                }

        # 返回普通时效
        general = self.legal_data["statute_of_limitations"]["general"]
        return {
            "type": case_type,
            "period_years": general["period_years"],
            "legal_basis": general["legal_basis"],
            "start_event": general["start_rule"],
            "note": ""
        }


# 便捷函数
def calculate_limitation(
    case_type: str,
    damage_date: Optional[str] = None,
    knowledge_date: Optional[str] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    计算诉讼时效的便捷函数

    Args:
        case_type: 纠纷类型
        damage_date: 权利受损日期
        knowledge_date: 知情日期
        **kwargs: 其他参数（中止/中断等）

    Returns:
        计算结果字典
    """
    calculator = LimitationCalculator()
    result = calculator.calculate(
        case_type=case_type,
        damage_date=damage_date,
        knowledge_date=knowledge_date,
        **kwargs
    )
    return result.to_dict()


# 命令行入口
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("诉讼时效计算器")
    print("=" * 60)

    calculator = LimitationCalculator()

    # 显示支持的类型
    print("\n支持的纠纷类型:")
    for i, case_type in enumerate(calculator.get_supported_case_types(), 1):
        info = calculator.get_case_type_info(case_type)
        print(f"  {i}. {case_type} - {info['period_years']}年 ({info['legal_basis']})")

    # 示例计算
    print("\n" + "=" * 60)
    print("示例计算:")
    print("=" * 60)

    examples = [
        {
            "case_type": "合同纠纷",
            "damage_date": "2023-01-15",
            "description": "2023年1月15日发生的合同违约"
        },
        {
            "case_type": "劳动争议",
            "damage_date": "2024-01-01",
            "description": "2024年1月1日发生的工资争议"
        },
        {
            "case_type": "交通事故",
            "damage_date": "2022-06-15",
            "description": "2022年6月15日的交通事故（测试过期）"
        }
    ]

    for ex in examples:
        print(f"\n案例: {ex['description']}")
        result = calculator.calculate(
            case_type=ex["case_type"],
            damage_date=ex["damage_date"]
        )

        print(f"  纠纷类型: {result.case_type}")
        print(f"  时效期限: {result.limitation_years}年")
        print(f"  法律依据: {result.legal_basis}")
        print(f"  起算日期: {result.start_date}")
        print(f"  截止日期: {result.deadline_date}")
        print(f"  剩余天数: {result.days_remaining}")
        print(f"  状态: {result.status.value}")
        print(f"  可信度: {result.confidence:.0%}")

    print("\n" + "=" * 60)
