#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文书模板管理器

提供法律文书模板的加载、管理和填充功能。

作者: Anthony
日期: 2025-03
"""

import os
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
import json


@dataclass
class DocumentTemplate:
    """文书模板定义"""
    template_id: str                      # 模板ID
    name: str                             # 模板名称
    description: str                      # 模板描述
    category: str                         # 分类
    required_fields: List[str]            # 必填字段
    optional_fields: List[str] = field(default_factory=list)  # 可选字段
    template_content: str = ""            # 模板内容
    legal_basis: List[str] = field(default_factory=list)      # 法律依据
    format_rules: Dict[str, Any] = field(default_factory=dict) # 格式规则


class TemplateRegistry:
    """
    模板注册中心

    存储所有可用的文书模板
    """

    # 内置模板定义
    TEMPLATES: Dict[str, DocumentTemplate] = {
        # 离婚协议书
        "divorce_agreement": DocumentTemplate(
            template_id="divorce_agreement",
            name="离婚协议书",
            description="夫妻双方自愿离婚时签订的协议书",
            category="婚姻家庭",
            required_fields=[
                "party_a_name",           # 甲方姓名
                "party_a_id",             # 甲方身份证号
                "party_a_address",        # 甲方住址
                "party_b_name",           # 乙方姓名
                "party_b_id",             # 乙方身份证号
                "party_b_address",        # 乙方住址
                "marriage_date",          # 结婚日期
                "divorce_reason",         # 离婚原因
            ],
            optional_fields=[
                "children_info",          # 子女信息
                "property_division",      # 财产分割
                "debt_handling",          # 债务处理
                "alimony",                # 抚养费
                "other_agreements",       # 其他约定
            ],
            template_content="""
离婚协议书

甲方（男方）：{party_a_name}
身份证号码：{party_a_id}
住址：{party_a_address}

乙方（女方）：{party_b_name}
身份证号码：{party_b_id}
住址：{party_b_address}

甲乙双方于{marriage_date}登记结婚。现因{divorce_reason}，双方自愿离婚。
经双方协商一致，达成如下协议：

一、子女抚养
{children_info}

二、财产分割
{property_division}

三、债务处理
{debt_handling}

四、其他约定
{other_agreements}

本协议一式三份，甲乙双方各执一份，婚姻登记机关存档一份。

甲方（签名）：________________  日期：________年____月____日

乙方（签名）：________________  日期：________年____月____日
""",
            legal_basis=["民法典第1076条", "民法典第1087条"]
        ),

        # 民事起诉状
        "civil_complaint": DocumentTemplate(
            template_id="civil_complaint",
            name="民事起诉状",
            description="民事案件起诉时提交给法院的诉讼文书",
            category="诉讼文书",
            required_fields=[
                "plaintiff_name",         # 原告姓名
                "plaintiff_id",           # 原告身份证号
                "plaintiff_address",      # 原告住址
                "plaintiff_phone",        # 原告电话
                "defendant_name",         # 被告姓名
                "defendant_address",      # 被告住址
                "case_type",              # 案由
                "claims",                 # 诉讼请求
                "facts_and_reasons",      # 事实与理由
            ],
            optional_fields=[
                "evidence_list",          # 证据清单
                "legal_basis",            # 法律依据
            ],
            template_content="""
民事起诉状

原告：{plaintiff_name}
身份证号码：{plaintiff_id}
住址：{plaintiff_address}
联系电话：{plaintiff_phone}

被告：{defendant_name}
住址：{defendant_address}

案由：{case_type}

诉讼请求：
{claims}

事实与理由：
{facts_and_reasons}

证据清单：
{evidence_list}

此致
________人民法院

                                    起诉人（签名）：________________
                                    日期：________年____月____日

附：
1. 本起诉状副本____份
2. 证据材料____份
""",
            legal_basis=["民事诉讼法第121条"]
        ),

        # 遗嘱
        "will": DocumentTemplate(
            template_id="will",
            name="自书遗嘱",
            description="立遗嘱人亲笔书写的遗嘱",
            category="继承",
            required_fields=[
                "testator_name",          # 立遗嘱人姓名
                "testator_id",            # 立遗嘱人身份证号
                "will_content",           # 遗嘱内容
            ],
            optional_fields=[
                "executor_name",          # 执行人姓名
                "witnesses",              # 见证人
            ],
            template_content="""
自书遗嘱

立遗嘱人：{testator_name}
身份证号码：{testator_id}

本人{testator_name}，现头脑清醒，具有完全民事行为能力。为妥善处理本人身后的财产，特立遗嘱如下：

{will_content}

本遗嘱一式____份，具有同等法律效力。

遗嘱执行人：{executor_name}

                                    立遗嘱人（亲笔签名）：________________
                                    日期：________年____月____日

见证人（签名）：
________________        ________________
日期：________年____月____日
""",
            legal_basis=["民法典第1134条"]
        ),

        # 授权委托书
        "power_of_attorney": DocumentTemplate(
            template_id="power_of_attorney",
            name="授权委托书",
            description="授权他人代理法律事务的文书",
            category="委托代理",
            required_fields=[
                "principal_name",         # 委托人姓名
                "principal_id",           # 委托人身份证号
                "agent_name",             # 受托人姓名
                "agent_id",               # 受托人身份证号
                "authorization_scope",    # 授权范围
            ],
            optional_fields=[
                "authorization_period",   # 授权期限
                "specific_matters",       # 具体事项
            ],
            template_content="""
授权委托书

委托人：{principal_name}
身份证号码：{principal_id}

受托人：{agent_name}
身份证号码：{agent_id}

现委托上述受托人作为我的代理人，代理事项如下：

{authorization_scope}

授权期限：{authorization_period}

受托人在上述代理权限内签署的一切文件，本人均予承认。

                                    委托人（签名）：________________
                                    日期：________年____月____日
""",
            legal_basis=["民法典第165条"]
        ),

        # 合同（通用模板）
        "contract": DocumentTemplate(
            template_id="contract",
            name="合同",
            description="通用合同模板",
            category="合同",
            required_fields=[
                "party_a_name",           # 甲方名称
                "party_b_name",           # 乙方名称
                "contract_content",       # 合同内容
            ],
            optional_fields=[
                "party_a_representative", # 甲方代表
                "party_b_representative", # 乙方代表
                "contract_period",        # 合同期限
                "payment_terms",          # 付款条款
                "breach_clause",          # 违约条款
            ],
            template_content="""
合同

甲方：{party_a_name}
代表：{party_a_representative}

乙方：{party_b_name}
代表：{party_b_representative}

甲乙双方本着平等互利的原则，经友好协商，就相关事宜达成如下协议：

第一条 合同内容
{contract_content}

第二条 合同期限
{contract_period}

第三条 付款条款
{payment_terms}

第四条 违约责任
{breach_clause}

第五条 争议解决
本合同在履行过程中发生争议，双方应友好协商解决；协商不成的，任何一方可向甲方所在地人民法院提起诉讼。

第六条 其他
本合同一式两份，甲乙双方各执一份，具有同等法律效力。

甲方（盖章）：________________  日期：________年____月____日
乙方（盖章）：________________  日期：________年____月____日
""",
            legal_basis=["民法典第465条"]
        ),
    }

    @classmethod
    def get_template(cls, template_id: str) -> Optional[DocumentTemplate]:
        """获取指定模板"""
        return cls.TEMPLATES.get(template_id)

    @classmethod
    def list_templates(cls, category: Optional[str] = None) -> List[DocumentTemplate]:
        """列出所有模板"""
        templates = list(cls.TEMPLATES.values())
        if category:
            templates = [t for t in templates if t.category == category]
        return templates

    @classmethod
    def list_categories(cls) -> List[str]:
        """列出所有分类"""
        return list(set(t.category for t in cls.TEMPLATES.values()))


class DocumentTemplateManager:
    """
    文书模板管理器

    提供模板的加载、填充、验证等功能
    """

    def __init__(self, custom_template_dir: Optional[str] = None):
        """
        初始化模板管理器

        Args:
            custom_template_dir: 自定义模板目录
        """
        self.custom_template_dir = custom_template_dir
        self.registry = TemplateRegistry

    def get_template(self, template_id: str) -> Optional[DocumentTemplate]:
        """
        获取模板

        Args:
            template_id: 模板ID

        Returns:
            模板对象
        """
        return self.registry.get_template(template_id)

    def list_templates(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        列出所有模板

        Args:
            category: 分类过滤

        Returns:
            模板列表
        """
        templates = self.registry.list_templates(category)
        return [
            {
                "id": t.template_id,
                "name": t.name,
                "description": t.description,
                "category": t.category,
                "required_fields": t.required_fields,
                "optional_fields": t.optional_fields
            }
            for t in templates
        ]

    def list_categories(self) -> List[str]:
        """列出所有分类"""
        return self.registry.list_categories()

    def fill_template(
        self,
        template_id: str,
        field_values: Dict[str, Any]
    ) -> str:
        """
        填充模板

        Args:
            template_id: 模板ID
            field_values: 字段值字典

        Returns:
            填充后的文档内容
        """
        template = self.get_template(template_id)
        if not template:
            raise ValueError(f"模板不存在: {template_id}")

        # 准备填充值
        fill_values = {}
        for field in template.required_fields + template.optional_fields:
            value = field_values.get(field, "")
            # 处理空值
            if not value:
                value = "（待填写）"
            fill_values[field] = value

        # 填充模板
        content = template.template_content
        for field, value in fill_values.items():
            placeholder = "{" + field + "}"
            content = content.replace(placeholder, str(value))

        return content

    def validate_fields(
        self,
        template_id: str,
        field_values: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        验证字段

        Args:
            template_id: 模板ID
            field_values: 字段值字典

        Returns:
            验证结果
        """
        template = self.get_template(template_id)
        if not template:
            return {
                "valid": False,
                "error": f"模板不存在: {template_id}",
                "missing_fields": []
            }

        # 检查必填字段
        missing_fields = []
        for field in template.required_fields:
            if field not in field_values or not field_values[field]:
                missing_fields.append(field)

        if missing_fields:
            return {
                "valid": False,
                "error": "缺少必填字段",
                "missing_fields": missing_fields
            }

        return {
            "valid": True,
            "missing_fields": []
        }

    def get_field_description(self, field_name: str) -> str:
        """获取字段描述"""
        field_descriptions = {
            "party_a_name": "甲方姓名",
            "party_a_id": "甲方身份证号",
            "party_a_address": "甲方住址",
            "party_b_name": "乙方姓名",
            "party_b_id": "乙方身份证号",
            "party_b_address": "乙方住址",
            "plaintiff_name": "原告姓名",
            "plaintiff_id": "原告身份证号",
            "plaintiff_address": "原告住址",
            "plaintiff_phone": "原告联系电话",
            "defendant_name": "被告姓名",
            "defendant_address": "被告住址",
            "marriage_date": "结婚日期",
            "divorce_reason": "离婚原因",
            "children_info": "子女抚养安排",
            "property_division": "财产分割方案",
            "debt_handling": "债务处理方式",
            "claims": "诉讼请求",
            "facts_and_reasons": "事实与理由",
            "case_type": "案由",
            "testator_name": "立遗嘱人姓名",
            "testator_id": "立遗嘱人身份证号",
            "will_content": "遗嘱内容",
            "principal_name": "委托人姓名",
            "principal_id": "委托人身份证号",
            "agent_name": "受托人姓名",
            "agent_id": "受托人身份证号",
            "authorization_scope": "授权范围",
            "contract_content": "合同主要内容",
        }
        return field_descriptions.get(field_name, field_name)


# 单例实例
_template_manager: Optional[DocumentTemplateManager] = None


def get_template_manager() -> DocumentTemplateManager:
    """获取模板管理器单例"""
    global _template_manager
    if _template_manager is None:
        _template_manager = DocumentTemplateManager()
    return _template_manager
