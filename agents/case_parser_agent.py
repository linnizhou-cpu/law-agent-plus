#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
案情解析 Agent

负责解析案情描述，提取关键要素，识别法律争议焦点。

作者: Anthony
日期: 2025-03
"""

from typing import Dict, Any, List, Optional
from openai import OpenAI
import json
import re

from state.legal_state import (
    CaseAnalysisState,
    merge_state,
    add_agent_output
)
from agents.prompts.case_analysis_prompts import (
    CASE_TYPE_IDENTIFICATION_PROMPT,
    ELEMENT_EXTRACTION_PROMPT,
    LEGAL_ISSUE_IDENTIFICATION_PROMPT,
    CASE_TYPE_RULES
)


class CaseParserAgent:
    """
    案情解析 Agent

    职责：
    1. 识别案件类型
    2. 提取案件要素（当事人、时间线、关键事件）
    3. 识别法律争议焦点
    """

    def __init__(
        self,
        llm_client: OpenAI,
        llm_model: str = "qwen-plus"
    ):
        """
        初始化案情解析 Agent

        Args:
            llm_client: OpenAI客户端
            llm_model: 使用的LLM模型
        """
        self.llm_client = llm_client
        self.llm_model = llm_model

    def run(self, state: CaseAnalysisState) -> CaseAnalysisState:
        """
        执行案情解析

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 更新当前Agent
        state = merge_state(state, {"current_agent": "case_parser"})

        # 获取案情描述
        case_description = state.get("case_description", "")

        # 1. 识别案件类型
        case_type = self._identify_case_type(case_description)

        # 2. 提取案件要素
        case_elements = self._extract_elements(case_description, case_type)

        # 3. 识别法律争议焦点
        legal_issues = self._identify_legal_issues(case_description, case_type, case_elements)

        # 更新状态
        state = merge_state(state, {
            "case_type": case_type,
            "case_elements": case_elements,
            "legal_issues": legal_issues,
            "next_agent": "provision_retrieval"
        })

        state = add_agent_output(
            state,
            agent_name="case_parser",
            action="parse_case",
            result=f"案件类型: {case_type}, 争议焦点: {len(legal_issues)}个"
        )

        return state

    def _identify_case_type(self, case_description: str) -> str:
        """
        识别案件类型

        Args:
            case_description: 案情描述

        Returns:
            案件类型
        """
        # 先用规则快速匹配
        for case_type, keywords in CASE_TYPE_RULES.items():
            for keyword in keywords:
                if keyword in case_description:
                    return case_type

        # 规则匹配失败，使用LLM
        prompt = CASE_TYPE_IDENTIFICATION_PROMPT.format(
            case_description=case_description
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=200
            )

            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)

            if json_match:
                result = json.loads(json_match.group())
                return result.get("case_type", "其他民事纠纷")

        except Exception as e:
            print(f"案件类型识别失败: {e}")

        return "其他民事纠纷"

    def _extract_elements(self, case_description: str, case_type: str) -> Dict[str, Any]:
        """
        提取案件要素

        Args:
            case_description: 案情描述
            case_type: 案件类型

        Returns:
            案件要素字典
        """
        prompt = ELEMENT_EXTRACTION_PROMPT.format(
            case_description=case_description,
            case_type=case_type
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=800
            )

            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)

            if json_match:
                result = json.loads(json_match.group())
                return {
                    "parties": result.get("parties", []),
                    "timeline": result.get("timeline", []),
                    "key_events": result.get("key_events", []),
                    "disputed_points": result.get("disputed_points", []),
                    "evidence": result.get("evidence", []),
                    "amounts": result.get("amounts", {})
                }

        except Exception as e:
            print(f"要素提取失败: {e}")

        return {
            "parties": [],
            "timeline": [],
            "key_events": [],
            "disputed_points": [],
            "evidence": [],
            "amounts": {}
        }

    def _identify_legal_issues(
        self,
        case_description: str,
        case_type: str,
        case_elements: Dict[str, Any]
    ) -> List[str]:
        """
        识别法律争议焦点

        Args:
            case_description: 案情描述
            case_type: 案件类型
            case_elements: 案件要素

        Returns:
            法律争议焦点列表
        """
        prompt = LEGAL_ISSUE_IDENTIFICATION_PROMPT.format(
            case_description=case_description,
            case_type=case_type,
            case_elements=json.dumps(case_elements, ensure_ascii=False)
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )

            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)

            if json_match:
                result = json.loads(json_match.group())
                return result.get("legal_issues", [])

        except Exception as e:
            print(f"争议焦点识别失败: {e}")

        return []
