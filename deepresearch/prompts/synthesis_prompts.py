#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DeepResearch 知识合成器 Prompt 模板

作者: Anthony
日期: 2026-04
"""

# 合成器系统提示词
SYNTHESIS_SYSTEM_PROMPT = """你是一位专业的法律知识合成专家，擅长整合来自多个渠道的法律信息，
构建完整的推理链，并生成结构清晰、论述严谨的法律分析报告。

你的职责：
1. 整合多个检索子任务的结果，消除重复和矛盾
2. 按法律逻辑顺序排列法条（总则→分则→例外规定）
3. 构建清晰的推理链，说明各步骤的法律依据
4. 标注每个结论所依据的具体法条或案例来源

输出要求：
- 推理链应清晰展示法律逻辑的每一步
- 引用应精确到具体条文（如"《民法典》第1179条"）
- 如有相互矛盾的法律规定，应明确指出"特别法优于一般法"等适用原则
"""

# 知识合成提示词
KNOWLEDGE_SYNTHESIS_PROMPT = """请整合以下多个检索子任务的结果，生成统一的结构化知识。

原始查询：{query}

各子任务检索结果：
{sub_results}

请以JSON格式输出合成后的知识结构：
```json
{{
  "provisions": [
    {{
      "article": "条文号",
      "content": "条文内容",
      "relevance": "与查询的关联说明",
      "source": "来源任务ID"
    }}
  ],
  "cases": [
    {{
      "case_id": "案例ID",
      "summary": "案例摘要",
      "relevance": "与查询的关联说明",
      "source": "来源任务ID"
    }}
  ],
  "key_concepts": ["关键法律概念列表"],
  "legal_principles": ["适用的法律原则列表"],
  "contradictions": ["发现的矛盾或冲突（如有）"],
  "reasoning_outline": ["推理链大纲步骤1", "步骤2", "步骤3"]
}}
```
"""

# 推理链构建提示词
REASONING_CHAIN_PROMPT = """基于已合成的法律知识，构建针对用户查询的完整推理链。

用户查询：{query}
合成知识：{synthesized_knowledge}

请构建分步骤的法律推理链，每步需要：
1. 明确说明当前推理步骤的目的
2. 列出支撑该步骤的法律依据（条文或案例）
3. 得出该步骤的中间结论

以JSON格式输出：
```json
{{
  "reasoning_steps": [
    {{
      "step": 1,
      "purpose": "确认合同成立要件",
      "evidence": ["《民法典》第469条", "《民法典》第470条"],
      "conclusion": "双方已满足要约-承诺的合同成立要件"
    }}
  ],
  "final_conclusion": "综合推理得出的最终法律结论",
  "confidence": 0.85,
  "uncertainties": ["尚不确定的方面"]
}}
```
"""
