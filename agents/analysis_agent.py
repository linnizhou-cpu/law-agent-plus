#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analysis Agent - 分析Agent

负责分析用户查询，提取实体，判断查询意图和复杂度。
为后续的检索和生成提供决策依据。

作者: Anthony
日期: 2025-03
"""

from typing import Dict, Any, List, Optional
from openai import OpenAI
import json
import re
import time

from state.legal_state import LegalRAGState, merge_state, add_agent_output
from agents.prompts.analysis_prompts import (
    ANALYSIS_SYSTEM_PROMPT,
    QUERY_ANALYSIS_PROMPT
)
from state.legal_state import get_conversation_context


class AnalysisAgent:
    """
    分析Agent (Analysis)

    职责：
    1. 分析用户查询的意图和类别
    2. 提取法律实体（法条号、案由、法律名称等）
    3. 判断查询复杂度和是否需要推理
    4. 推荐最佳检索策略

    查询类别：
    - provision_query: 法条查询
    - case_query: 案例查询
    - legal_advice: 法律咨询
    - reasoning: 法律推理
    """

    def __init__(
        self,
        llm_client: OpenAI,
        llm_model: str = "qwen-plus"
    ):
        """
        初始化Analysis Agent

        Args:
            llm_client: OpenAI客户端
            llm_model: 使用的LLM模型
        """
        self.llm_client = llm_client
        self.llm_model = llm_model

    def run(self, state: LegalRAGState) -> LegalRAGState:
        """
        执行Analysis逻辑

        Args:
            state: 当前状态

        Returns:
            更新后的状态
        """
        # 更新当前Agent
        state = merge_state(state, {"current_agent": "analysis"})

        # 获取查询
        query = state.get("query", "")

        # 记录开始时间
        start_time = time.time()

        # 执行分析
        analysis_result = self._analyze_query(state, query)

        # 提取实体
        entities = self._extract_entities(query)

        # 计算耗时
        elapsed_time = (time.time() - start_time) * 1000

        # 更新状态
        state = merge_state(state, {
            "query_analysis": analysis_result,
            "entities": entities,
            "next_agent": "retrieval"
        })

        # 记录输出
        state = add_agent_output(
            state,
            agent_name="analysis",
            action="analyze",
            result=f"类别: {analysis_result.get('category')}, 策略: {analysis_result.get('recommended_strategy')}"
        )

        return state

    def _analyze_query(
        self,
        state: LegalRAGState,
        query: str
    ) -> Dict[str, Any]:
        """
        分析查询

        结合规则匹配和LLM分析，获取查询特征

        Args:
            state: 当前状态
            query: 用户查询

        Returns:
            分析结果字典
        """
        # 先用规则快速分析
        rule_result = self._rule_based_analysis(query)

        # 如果规则匹配置信度高，直接返回
        if rule_result.get("confidence", 0) >= 0.8:
            return rule_result

        # 获取对话上下文
        context = get_conversation_context(state, max_turns=2)

        # 使用LLM深度分析
        llm_result = self._llm_analysis(query, context)

        # 融合结果
        return self._merge_analysis(rule_result, llm_result)

    def _rule_based_analysis(self, query: str) -> Dict[str, Any]:
        """
        基于规则的快速分析

        使用关键词匹配判断查询类别
        """
        # 关键词定义
        provision_keywords = ["第", "条", "款", "项", "规定", "法条", "民法典", "条文", "内容"]
        case_keywords = ["案例", "案件", "判决", "裁定", "纠纷", "诉讼", "审理", "法院"]
        reasoning_keywords = ["为什么", "如何", "怎么", "分析", "比较", "关系", "区别", "适用", "原因"]
        advice_keywords = ["怎么办", "如何处理", "能不能", "是否", "应该", "建议", "帮忙"]

        # 计算得分
        provision_score = sum(1 for kw in provision_keywords if kw in query)
        case_score = sum(1 for kw in case_keywords if kw in query)
        reasoning_score = sum(1 for kw in reasoning_keywords if kw in query)
        advice_score = sum(1 for kw in advice_keywords if kw in query)

        # 确定类别
        scores = {
            "provision_query": provision_score,
            "case_query": case_score,
            "reasoning": reasoning_score,
            "legal_advice": advice_score
        }

        category = max(scores, key=scores.get)
        max_score = scores[category]
        total = sum(scores.values()) or 1

        # 计算复杂度
        complexity = self._calculate_complexity(query, scores)

        # 判断是否需要推理
        reasoning_required = reasoning_score > 0 or complexity > 0.6

        # 确定策略
        strategy = self._determine_strategy(category, complexity)

        return {
            "category": category,
            "complexity": complexity,
            "reasoning_required": reasoning_required,
            "intent": category.replace("_query", "_lookup") if "_query" in category else category,
            "recommended_strategy": strategy,
            "confidence": max_score / (total + 1),
            "method": "rule",
            "scores": scores
        }

    def _calculate_complexity(
        self,
        query: str,
        scores: Dict[str, int]
    ) -> float:
        """
        计算查询复杂度

        基于查询长度、关键词数量、问题类型等
        """
        # 基础复杂度
        base = 0.3

        # 长度因子
        length_factor = min(len(query) / 100, 0.2)

        # 多类别因子（涉及多个类别更复杂）
        non_zero = sum(1 for v in scores.values() if v > 0)
        multi_factor = (non_zero - 1) * 0.1 if non_zero > 1 else 0

        # 推理关键词因子
        reasoning_keywords = ["为什么", "如何", "分析", "比较", "区别"]
        reasoning_factor = 0.1 * sum(1 for kw in reasoning_keywords if kw in query)

        # 计算总复杂度
        complexity = base + length_factor + multi_factor + reasoning_factor

        return min(complexity, 1.0)

    def _determine_strategy(
        self,
        category: str,
        complexity: float
    ) -> str:
        """根据类别和复杂度确定检索策略"""
        if category == "provision_query":
            return "provision_first"
        elif category == "case_query":
            return "case_first"
        elif category == "reasoning":
            return "hybrid"
        elif complexity > 0.6:
            return "hybrid"
        else:
            return "vector_only"

    def _llm_analysis(
        self,
        query: str,
        context: str = ""
    ) -> Dict[str, Any]:
        """
        使用LLM进行深度分析

        Args:
            query: 用户查询
            context: 对话上下文

        Returns:
            分析结果
        """
        prompt = QUERY_ANALYSIS_PROMPT.format(
            query=query,
            context=context if context else "无"
        )

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=500
            )

            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)

            if json_match:
                result = json.loads(json_match.group())
                result["method"] = "llm"
                return result

        except Exception as e:
            print(f"LLM分析失败: {e}")

        return {
            "category": "legal_advice",
            "complexity": 0.5,
            "reasoning_required": False,
            "recommended_strategy": "hybrid",
            "method": "default"
        }

    def _merge_analysis(
        self,
        rule_result: Dict[str, Any],
        llm_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        融合规则和LLM分析结果

        优先使用置信度更高的结果
        """
        # 如果LLM结果更详细，使用LLM结果
        if llm_result.get("method") == "llm":
            # 但保留规则的分数信息
            llm_result["rule_scores"] = rule_result.get("scores", {})
            return llm_result

        return rule_result

    def _extract_entities(self, query: str) -> Dict[str, List[str]]:
        """
        提取法律实体

        使用正则表达式提取法条号、案由等
        """
        entities = {
            "article_numbers": [],
            "case_causes": [],
            "law_names": [],
            "keywords": []
        }

        # 提取法条号
        article_pattern = r'第(\d+)条(?:第(\d+)(?:款|项))?'
        matches = re.findall(article_pattern, query)
        for match in matches:
            if match[1]:
                entities["article_numbers"].append(f"{match[0]}条{match[1]}款")
            else:
                entities["article_numbers"].append(match[0])

        # 提取案由
        cause_pattern = r'(\w{2,10}(?:纠纷|案|责任|侵权|合同))'
        entities["case_causes"] = list(set(re.findall(cause_pattern, query)))

        # 提取法律名称
        law_names = ["民法典", "刑法", "合同法", "侵权责任法", "物权法", "公司法"]
        entities["law_names"] = [law for law in law_names if law in query]

        return entities

    def analyze(self, query: str) -> Dict[str, Any]:
        """
        便捷方法：分析单个查询

        Args:
            query: 用户查询

        Returns:
            分析结果
        """
        return self._rule_based_analysis(query)
