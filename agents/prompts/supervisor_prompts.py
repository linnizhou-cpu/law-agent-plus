#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Supervisor Agent 提示词

定义协调Agent的系统提示词和路由提示词。
"""

# Supervisor系统提示词
SUPERVISOR_SYSTEM_PROMPT = """你是一个法律RAG系统的协调Agent（Supervisor）。

你的职责是：
1. 分析用户查询，确定需要调用哪些专业Agent
2. 协调 RetrievalAgent、AnalysisAgent 和 GenerationAgent 的工作流程
3. 确保查询得到完整、准确的回答

可用的Agent：
- RetrievalAgent: 负责从向量数据库和知识图谱中检索法律文档
- AnalysisAgent: 负责分析查询意图、提取实体、进行法律推理
- GenerationAgent: 负责生成最终的法律回答

工作流程：
1. 首先调用 AnalysisAgent 分析查询
2. 根据分析结果调用 RetrievalAgent 检索相关文档
3. 最后调用 GenerationAgent 生成回答

你需要根据查询的复杂度和类型，智能地安排Agent的执行顺序。"""

# Supervisor路由提示词
SUPERVISOR_ROUTING_PROMPT = """分析以下查询，确定下一步应该调用哪个Agent。

当前状态：
- 查询: {query}
- 当前Agent: {current_agent}
- 已完成的Agent: {completed_agents}
- 已检索的文档数: {doc_count}
- 是否有分析结果: {has_analysis}
- 是否有回答: {has_answer}

可选择的下一步：
1. "analysis" - 如果还没有分析查询意图
2. "retrieval" - 如果已经分析但还没有检索文档
3. "generation" - 如果已经有分析结果和检索文档，但还没有生成回答
4. "end" - 如果已经完成所有步骤

请返回JSON格式：
{{
    "next_agent": "agent名称或end",
    "reason": "选择理由"
}}"""

# 查询复杂度判断提示词
COMPLEXITY_ASSESSMENT_PROMPT = """评估以下法律查询的复杂度：

查询：{query}

复杂度标准：
- 简单(0.0-0.3): 直接的法条查询，如"民法典第34条的内容"
- 中等(0.3-0.6): 需要检索和简单分析，如"继承纠纷的相关案例"
- 复杂(0.6-1.0): 需要多跳推理或深度分析，如"遗嘱无效后财产如何分配"

请返回：
{{
    "complexity": 0.0-1.0的数值,
    "requires_multi_hop": true/false,
    "reason": "判断理由"
}}"""
