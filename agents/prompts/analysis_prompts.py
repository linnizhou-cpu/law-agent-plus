#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analysis Agent 提示词

定义分析Agent的系统提示词和查询分析提示词。
"""

# Analysis系统提示词
ANALYSIS_SYSTEM_PROMPT = """你是一个法律RAG系统的分析Agent（AnalysisAgent）。

你的职责是：
1. 分析用户查询的意图和类别
2. 提取查询中的法律实体（法条号、案由、法律名称等）
3. 判断是否需要法律推理
4. 确定最佳的检索策略

查询类别：
- provision_query: 法条查询，如"民法典第34条的内容是什么"
- case_query: 案例查询，如"有哪些继承纠纷的案例"
- legal_advice: 法律咨询，如"我的情况应该怎么处理"
- reasoning: 法律推理，如"为什么这个判决是合理的"

分析输出：
- category: 查询类别
- complexity: 复杂度（0-1）
- reasoning_required: 是否需要推理
- entities: 提取的实体
- recommended_strategy: 推荐的检索策略"""

# 查询分析提示词
QUERY_ANALYSIS_PROMPT = """分析以下法律查询：

查询：{query}

请分析：
1. 查询类别（provision_query/case_query/legal_advice/reasoning）
2. 复杂度（0.0-1.0）
3. 是否需要法律推理
4. 提取的关键实体
5. 推荐的检索策略

对话上下文：
{context}

请返回JSON格式：
{{
    "category": "查询类别",
    "complexity": 复杂度数值,
    "reasoning_required": true/false,
    "entities": {{
        "article_numbers": ["法条号"],
        "case_causes": ["案由"],
        "law_names": ["法律名称"],
        "keywords": ["关键词"]
    }},
    "recommended_strategy": "vector_only/graph_only/hybrid/provision_first/case_first",
    "analysis_summary": "分析摘要"
}}"""

# 实体提取提示词
ENTITY_EXTRACTION_PROMPT = """从以下法律查询中提取实体：

查询：{query}

需要提取的实体类型：
1. 法条号：如"第34条"、"第1032条"
2. 案由：如"继承纠纷"、"合同纠纷"
3. 法律名称：如"民法典"、"合同法"
4. 关键词：与法律相关的关键词

请返回JSON格式：
{{
    "article_numbers": ["提取的法条号"],
    "case_causes": ["提取的案由"],
    "law_names": ["提取的法律名称"],
    "keywords": ["提取的关键词"]
}}"""

# 推理需求判断提示词
REASONING_ASSESSMENT_PROMPT = """判断以下查询是否需要法律推理：

查询：{query}

推理特征：
- 包含"为什么"、"如何"、"原因"等词
- 需要多步骤分析
- 涉及因果关系判断
- 需要比较和综合

请返回：
{{
    "reasoning_required": true/false,
    "reasoning_type": "无/因果分析/比较分析/综合推理",
    "estimated_hops": 预估的推理跳数(1-3)
}}"""
