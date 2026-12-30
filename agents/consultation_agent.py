#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律咨询 Agent

负责法律咨询工作流中的信息收集和问题生成。
支持多轮对话，逐步收集用户信息，直到可以给出专业法律建议。

作者: Anthony
日期: 2025-03
"""

from typing import Dict, Any, List, Optional
from openai import OpenAI
import json
import re

from state.legal_state import (
    ConsultationState,
    merge_state,
    add_agent_output,
    add_message
)
from agents.prompts.consultation_prompts import (
    INFO_COLLECTION_PROMPT,
    QUESTION_GENERATION_PROMPT,
    CONSULTATION_TYPE_RULES,
    REQUIRED_INFO_TEMPLATES
)


class ConsultationAgent:
    """
    法律咨询 Agent

    职责：
    1. 识别咨询类型
    2. 收集用户信息
    3. 生成追问问题
    4. 评估信息完整度

    工作流程：
    collecting -> analyzing -> advising
    """

    def __init__(
        self,
        llm_client: OpenAI,
        llm_model: str = "qwen-plus"
    ):
        """
        初始化咨询 Agent

        Args:
            llm_client: OpenAI客户端
            llm_model: 使用的LLM模型
        """
        self.llm_client = llm_client
        self.llm_model = llm_model

    def run(self, state: ConsultationState) -> ConsultationState:
        """
        执行咨询逻辑

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 更新当前Agent
        state = merge_state(state, {"current_agent": "consultation"})

        # 获取当前阶段
        stage = state.get("consultation_stage", "collecting")

        if stage == "collecting":
            return self._collect_info(state)
        elif stage == "analyzing":
            return self._prepare_for_analysis(state)
        else:
            return self._finalize(state)

    def _collect_info(self, state: ConsultationState) -> ConsultationState:
        """
        收集用户信息

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 获取用户最新输入
        messages = state.get("messages", [])
        user_input = ""
        if messages:
            last_msg = messages[-1]
            if last_msg.get("role") == "user":
                user_input = last_msg.get("content", "")

        # 获取已收集的信息和需要的信息
        collected_info = state.get("collected_info", {})
        consultation_type = state.get("consultation_type", "general")
        required_info = state.get("required_info", [])

        # 使用LLM分析用户输入并提取信息
        extraction_result = self._extract_info_with_llm(
            user_input=user_input,
            consultation_type=consultation_type,
            collected_info=collected_info,
            required_info=required_info
        )

        # 更新已收集的信息
        new_collected = {**collected_info, **extraction_result.get("extracted_info", {})}
        completeness = extraction_result.get("info_completeness", 0.0)
        next_action = extraction_result.get("next_action", "continue")

        # 判断下一步
        if next_action == "analyze" or completeness >= 0.7:
            # 信息足够，进入分析阶段
            state = merge_state(state, {
                "collected_info": new_collected,
                "info_completeness": completeness,
                "consultation_stage": "analyzing",
                "next_agent": "retrieval"
            })

            state = add_agent_output(
                state,
                agent_name="consultation",
                action="complete_collection",
                result=f"信息收集完成，完整度: {completeness:.1%}"
            )
        else:
            # 继续收集信息
            next_question = extraction_result.get("next_question", "")

            if not next_question:
                next_question = self._generate_question(
                    consultation_type=consultation_type,
                    collected_info=new_collected,
                    missing_info=self._get_missing_info(new_collected, required_info)
                )

            state = merge_state(state, {
                "collected_info": new_collected,
                "info_completeness": completeness,
                "current_question": next_question,
                "next_agent": "consultation"  # 继续咨询循环
            })

            # 记录问题历史
            question_history = list(state.get("question_history", []))
            question_history.append({
                "question": next_question,
                "stage": "collecting"
            })
            state = merge_state(state, {"question_history": question_history})

            state = add_agent_output(
                state,
                agent_name="consultation",
                action="ask_question",
                result=f"提问: {next_question[:50]}..."
            )

        return state

    def _prepare_for_analysis(self, state: ConsultationState) -> ConsultationState:
        """
        准备进入分析阶段

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 更新阶段并准备进入检索
        state = merge_state(state, {
            "consultation_stage": "advising",
            "next_agent": "retrieval"
        })

        state = add_agent_output(
            state,
            agent_name="consultation",
            action="prepare_analysis",
            result="准备进入检索阶段"
        )

        return state

    def _finalize(self, state: ConsultationState) -> ConsultationState:
        """
        完成咨询

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        state = merge_state(state, {
            "is_complete": True,
            "next_agent": "end"
        })

        return state

    def _extract_info_with_llm(
        self,
        user_input: str,
        consultation_type: str,
        collected_info: Dict[str, Any],
        required_info: List[str]
    ) -> Dict[str, Any]:
        """
        使用LLM从用户输入中提取信息

        Args:
            user_input: 用户输入
            consultation_type: 咨询类型
            collected_info: 已收集的信息
            required_info: 需要收集的信息

        Returns:
            提取结果
        """
        prompt = INFO_COLLECTION_PROMPT.format(
            consultation_type=consultation_type,
            collected_info=json.dumps(collected_info, ensure_ascii=False),
            required_info=json.dumps(required_info, ensure_ascii=False),
            user_input=user_input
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
                return result

        except Exception as e:
            print(f"信息提取失败: {e}")

        return {
            "extracted_info": {},
            "info_completeness": 0.0,
            "next_action": "continue",
            "next_question": ""
        }

    def _generate_question(
        self,
        consultation_type: str,
        collected_info: Dict[str, Any],
        missing_info: List[str]
    ) -> str:
        """
        生成追问问题

        Args:
            consultation_type: 咨询类型
            collected_info: 已收集的信息
            missing_info: 缺失的信息

        Returns:
            追问问题
        """
        if not missing_info:
            return ""

        prompt = QUESTION_GENERATION_PROMPT.format(
            consultation_type=consultation_type,
            collected_info=json.dumps(collected_info, ensure_ascii=False),
            missing_info=missing_info[0]  # 一次只问一个
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=100
            )

            return response.choices[0].message.content.strip()

        except Exception as e:
            print(f"问题生成失败: {e}")
            return f"请问您能告诉我更多关于{missing_info[0]}的信息吗？"

    def _get_missing_info(
        self,
        collected_info: Dict[str, Any],
        required_info: List[str]
    ) -> List[str]:
        """
        获取还缺失的信息

        Args:
            collected_info: 已收集的信息
            required_info: 需要收集的信息

        Returns:
            缺失的信息列表
        """
        missing = []
        for info in required_info:
            if info not in collected_info or not collected_info[info]:
                missing.append(info)
        return missing

    def identify_consultation_type(self, query: str) -> str:
        """
        识别咨询类型

        Args:
            query: 用户查询

        Returns:
            咨询类型
        """
        for ctype, keywords in CONSULTATION_TYPE_RULES.items():
            for keyword in keywords:
                if keyword in query:
                    return ctype
        return "general"

    def get_required_info(self, consultation_type: str) -> List[str]:
        """
        获取该咨询类型需要收集的信息

        Args:
            consultation_type: 咨询类型

        Returns:
            需要收集的信息列表
        """
        return REQUIRED_INFO_TEMPLATES.get(consultation_type, REQUIRED_INFO_TEMPLATES["general"])
