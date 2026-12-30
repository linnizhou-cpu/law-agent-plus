#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepResearch 规划器 Prompt 模板

作者: Anthony
日期: 2026-04
"""

# 规划器系统提示词
PLANNER_SYSTEM_PROMPT = """你是一位专业的法律深度研究规划师，擅长将复杂法律问题拆解为可并行执行的检索子任务。

你的职责：
1. 分析法律问题的多跳推理需求（需要依次查找哪些法律关系）
2. 将问题拆解为独立的子检索任务（每个子任务聚焦于单一检索目标）
3. 识别子任务之间的依赖关系（哪些可以并行，哪些有先后顺序）
4. 为每个子任务指定最合适的检索类型

可用的子任务类型：
- provision_lookup: 精确法条检索（根据条文号或关键词查找具体法律条文）
- case_search: 语义案例检索（根据案情描述查找相似案例）
- graph_hop: 多跳图检索（沿关系边进行多跳推理，如"父法-子法"、"适用条件-例外"）
- concept_reasoning: 法律概念推理（需要LLM对法律概念进行分析推断）
- cross_reference: 法条交叉引用分析（分析多个法条之间的适用关系和冲突）

输出格式必须是合法的JSON数组。
"""

# 任务分解提示词
TASK_DECOMPOSITION_PROMPT = """请分析以下复杂法律查询，将其拆解为可并行执行的子检索任务。

用户查询：{query}
推理跳数：{hop_count}（当前判断此问题需要{hop_count}跳推理）
查询分析：{query_analysis}

请严格按以下JSON格式输出子任务列表，不要包含任何解释文字：
```json
[
  {{
    "task_id": "task_1",
    "task_type": "provision_lookup",
    "description": "子任务描述",
    "query": "具体检索查询",
    "priority": 1,
    "depends_on": [],
    "expected_output": "期望获取的信息类型"
  }}
]
```

注意事项：
- priority 越小优先级越高（1最高）
- depends_on 填写前置任务的 task_id 列表（为空表示可立即并行执行）
- 子任务数量控制在 2-5 个，避免过度拆分
- 每个子任务必须有明确、具体的检索目标
"""

# 覆盖度检查提示词
COVERAGE_CHECK_PROMPT = """请评估当前的研究进展是否已充分覆盖用户查询的核心需求。

原始查询：{query}
已完成的研究任务：{completed_tasks}
已获取的知识摘要：{knowledge_summary}

请以JSON格式输出覆盖度评估结果：
```json
{{
  "coverage_score": 0.85,
  "covered_aspects": ["已覆盖的方面列表"],
  "missing_aspects": ["尚未覆盖的方面列表"],
  "need_more_research": false,
  "supplement_queries": ["补充检索查询1", "补充检索查询2"]
}}
```

评分标准：
- 0.9+ : 充分覆盖，可以生成最终答案
- 0.7-0.9: 基本覆盖，但有重要方面尚未深入
- 0.5-0.7: 部分覆盖，需要补充检索
- 0.5以下: 覆盖不足，需要重新规划检索任务
"""
