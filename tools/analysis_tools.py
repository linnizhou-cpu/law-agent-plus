#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律分析工具

提供查询分析、意图分类、实体提取等功能。
这些工具供 AnalysisAgent 调用，用于理解用户查询并提取关键信息。

作者: Anthony
日期: 2025-03
"""

from typing import Type, Dict, Any, List, ClassVar
from pydantic import BaseModel, ConfigDict, Field
from langchain_core.tools import BaseTool
from openai import OpenAI
import json
import re


# =============================================================================
# 输入模型定义
# =============================================================================

class QueryAnalysisInput(BaseModel):
    """查询分析输入参数"""
    query: str = Field(description="用户的法律查询")


class ClassifyIntentInput(BaseModel):
    """意图分类输入参数"""
    query: str = Field(description="用户的法律查询")


class ExtractEntitiesInput(BaseModel):
    """实体提取输入参数"""
    query: str = Field(description="用户的法律查询")


# =============================================================================
# 工具实现
# =============================================================================

class AnalyzeQueryTool(BaseTool):
    """
    查询分析工具

    分析法律查询的类别、复杂度和推理需求。
    返回结构化的分析结果，用于指导后续的检索策略选择。
    """
    name: str = "analyze_query"
    description: str = "分析法律查询的特征，包括类别、复杂度、是否需要推理等。返回结构化的分析结果。"
    args_schema: Type[BaseModel] = QueryAnalysisInput

    llm_client: OpenAI = Field(exclude=True)
    llm_model: str = Field(default="qwen-plus")

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _run(self, query: str) -> Dict[str, Any]:
        """
        执行查询分析

        Args:
            query: 用户查询

        Returns:
            分析结果字典
        """
        prompt = f"""分析以下法律查询的特征：

查询：{query}

请返回JSON格式（不要包含```json标记）：
{{
    "category": "查询类别（provision_query/case_query/legal_advice/reasoning）",
    "complexity": 复杂度（0.0-1.0之间的数值）,
    "reasoning_required": 是否需要法律推理（true/false）,
    "entities": ["提取的法律实体"],
    "keywords": ["关键词列表"],
    "analysis_reason": "分析理由"
}}

类别说明：
- provision_query: 查询特定法条或法律条文
- case_query: 查询案例或判决
- legal_advice: 寻求法律建议或咨询
- reasoning: 需要法律推理和分析"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=500
            )

            content = response.choices[0].message.content
            # 提取JSON
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                result = json.loads(json_match.group())
                return result
            return self._default_analysis(query)
        except Exception as e:
            return self._default_analysis(query)

    def _default_analysis(self, query: str) -> Dict[str, Any]:
        """默认分析结果"""
        return {
            "category": "legal_advice",
            "complexity": 0.5,
            "reasoning_required": False,
            "entities": [],
            "keywords": [],
            "analysis_reason": "使用默认分析"
        }


class ClassifyIntentTool(BaseTool):
    """
    意图分类工具

    分类用户的法律查询意图，确定最适合的检索策略。
    结合规则匹配和LLM分析，快速准确地识别用户意图。
    """
    name: str = "classify_intent"
    description: str = "分类用户的法律查询意图，确定最适合的检索策略。返回意图类别和推荐策略。"
    args_schema: Type[BaseModel] = ClassifyIntentInput

    llm_client: OpenAI = Field(exclude=True)
    llm_model: str = Field(default="qwen-plus")

    # 关键词定义 - 使用ClassVar避免被Pydantic视为字段
    PROVISION_KEYWORDS: ClassVar[List[str]] = ["第", "条", "款", "项", "规定", "法条", "民法典", "条文"]
    CASE_KEYWORDS: ClassVar[List[str]] = ["案例", "案件", "判决", "裁定", "纠纷", "诉讼", "审理"]
    REASONING_KEYWORDS: ClassVar[List[str]] = ["为什么", "如何", "怎么", "分析", "比较", "关系", "区别", "适用"]
    ADVICE_KEYWORDS: ClassVar[List[str]] = ["怎么办", "如何处理", "能不能", "是否", "应该", "建议"]

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _run(self, query: str) -> Dict[str, Any]:
        """
        执行意图分类

        Args:
            query: 用户查询

        Returns:
            意图分类结果
        """
        # 先用规则快速匹配
        rule_result = self._rule_based_classification(query)

        # 如果规则匹配置信度高，直接返回
        if rule_result.get("confidence", 0) >= 0.8:
            return rule_result

        # 否则使用LLM深度分析
        llm_result = self._llm_classification(query)

        # 融合结果
        return self._merge_results(rule_result, llm_result)

    def _rule_based_classification(self, query: str) -> Dict[str, Any]:
        """基于规则的快速分类"""
        provision_score = sum(1 for kw in self.PROVISION_KEYWORDS if kw in query)
        case_score = sum(1 for kw in self.CASE_KEYWORDS if kw in query)
        reasoning_score = sum(1 for kw in self.REASONING_KEYWORDS if kw in query)
        advice_score = sum(1 for kw in self.ADVICE_KEYWORDS if kw in query)

        scores = {
            "provision_lookup": provision_score,
            "case_lookup": case_score,
            "legal_reasoning": reasoning_score,
            "legal_advice": advice_score
        }

        max_intent = max(scores, key=scores.get)
        max_score = scores[max_intent]
        total = sum(scores.values()) or 1

        # 确定策略
        strategy_map = {
            "provision_lookup": "provision_first",
            "case_lookup": "case_first",
            "legal_reasoning": "hybrid",
            "legal_advice": "hybrid"
        }

        return {
            "intent": max_intent,
            "strategy": strategy_map[max_intent],
            "confidence": max_score / (total + 1),
            "scores": scores,
            "method": "rule"
        }

    def _llm_classification(self, query: str) -> Dict[str, Any]:
        """使用LLM进行深度分类"""
        prompt = f"""分析以下法律查询的意图：

查询：{query}

请返回JSON格式：
{{
    "intent": "意图类别",
    "strategy": "检索策略",
    "confidence": 0.0-1.0,
    "reason": "分类理由"
}}

意图类别：
- provision_lookup: 查找特定法条
- case_lookup: 查找案例
- legal_reasoning: 法律推理分析
- legal_advice: 法律咨询建议

检索策略：
- vector_only: 纯向量检索
- graph_only: 纯图检索
- hybrid: 混合检索
- provision_first: 法条优先
- case_first: 案例优先"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=300
            )

            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                result = json.loads(json_match.group())
                result["method"] = "llm"
                return result
        except Exception:
            pass

        return {
            "intent": "legal_advice",
            "strategy": "hybrid",
            "confidence": 0.5,
            "reason": "默认分类",
            "method": "default"
        }

    def _merge_results(
        self,
        rule_result: Dict[str, Any],
        llm_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """融合规则和LLM结果"""
        # 如果LLM置信度更高，使用LLM结果
        if llm_result.get("confidence", 0) > rule_result.get("confidence", 0):
            return llm_result
        # 否则保留规则结果，但添加LLM的分析理由
        rule_result["llm_reason"] = llm_result.get("reason", "")
        return rule_result


class ExtractEntitiesTool(BaseTool):
    """
    法律实体提取工具

    从查询中提取法律实体：法条号、案由、法律名称、关键词等。
    使用正则表达式和LLM相结合的方式提取实体。
    """
    name: str = "extract_entities"
    description: str = "从法律查询中提取关键实体，包括法条号、案由、法律名称、关键词等。"
    args_schema: Type[BaseModel] = ExtractEntitiesInput

    llm_client: OpenAI = Field(exclude=True)
    llm_model: str = Field(default="qwen-plus")

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _run(self, query: str) -> Dict[str, Any]:
        """
        执行实体提取

        Args:
            query: 用户查询

        Returns:
            提取的实体字典
        """
        # 规则提取
        entities = self._rule_based_extraction(query)

        # 如果规则提取结果较少，使用LLM补充
        total_entities = sum(len(v) for v in entities.values())
        if total_entities < 2:
            llm_entities = self._llm_extraction(query)
            entities = self._merge_entities(entities, llm_entities)

        return entities

    def _rule_based_extraction(self, query: str) -> Dict[str, List]:
        """基于规则的实体提取"""
        entities = {
            "article_numbers": [],
            "case_causes": [],
            "law_names": [],
            "keywords": []
        }

        # 提取法条号
        # 匹配 "第X条"、"第X条第X款"、"第X条第X项"
        article_pattern = r'第(\d+)条(?:第(\d+)(?:款|项))?'
        matches = re.findall(article_pattern, query)
        for match in matches:
            article_num = match[0]
            if match[1]:
                entities["article_numbers"].append(f"{article_num}条{match[1]}款")
            else:
                entities["article_numbers"].append(article_num)
        entities["article_numbers"] = list(set(entities["article_numbers"]))

        # 提取案由
        cause_pattern = r'(\w{2,10}(?:纠纷|案|责任|侵权|合同))'
        entities["case_causes"] = list(set(re.findall(cause_pattern, query)))

        # 提取法律名称
        law_names = ["民法典", "刑法", "合同法", "侵权责任法", "物权法", "公司法",
                     "劳动法", "婚姻法", "继承法", "商标法", "专利法"]
        entities["law_names"] = [law for law in law_names if law in query]

        return entities

    def _llm_extraction(self, query: str) -> Dict[str, List]:
        """使用LLM提取实体"""
        prompt = f"""从以下法律查询中提取关键实体：

查询：{query}

请返回JSON格式：
{{
    "article_numbers": ["法条号列表，如'34', '1032'"],
    "case_causes": ["案由列表，如'继承纠纷', '合同纠纷'"],
    "law_names": ["法律名称列表"],
    "keywords": ["关键词列表"],
    "parties": ["当事人相关词汇"]
}}"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.llm_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=300
            )

            content = response.choices[0].message.content
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                return json.loads(json_match.group())
        except Exception:
            pass

        return {
            "article_numbers": [],
            "case_causes": [],
            "law_names": [],
            "keywords": [],
            "parties": []
        }

    def _merge_entities(
        self,
        rule_entities: Dict[str, List],
        llm_entities: Dict[str, List]
    ) -> Dict[str, List]:
        """合并规则和LLM提取的实体"""
        merged = {}
        all_keys = set(rule_entities.keys()) | set(llm_entities.keys())

        for key in all_keys:
            rule_vals = rule_entities.get(key, [])
            llm_vals = llm_entities.get(key, [])
            merged[key] = list(set(rule_vals + llm_vals))

        return merged


# =============================================================================
# 工具工厂函数
# =============================================================================

def create_analysis_tools(
    llm_client: OpenAI,
    llm_model: str = "qwen-plus"
) -> List[BaseTool]:
    """
    创建分析工具集合

    Args:
        llm_client: OpenAI客户端
        llm_model: LLM模型名称

    Returns:
        工具列表
    """
    return [
        AnalyzeQueryTool(llm_client=llm_client, llm_model=llm_model),
        ClassifyIntentTool(llm_client=llm_client, llm_model=llm_model),
        ExtractEntitiesTool(llm_client=llm_client, llm_model=llm_model),
    ]
