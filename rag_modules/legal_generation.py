#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG生成模块
作者: Anthony
日期: 2025-12-29
功能: 基于检索结果生成法律问答响应
"""

import json
import logging
import re
from typing import List, Dict, Any, Optional, Generator

from langchain_core.documents import Document
from openai import OpenAI

logger = logging.getLogger(__name__)


class LegalGenerationModule:
    """
    法律RAG生成模块

    核心功能：
    1. 法律知识整合：将检索到的法条和案例有效组织
    2. 专业回答生成：生成符合法律专业规范的回答
    3. 法律推理展示：呈现清晰的法律推理过程
    4. 来源引用：标注法律依据和案例来源
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        model: str = "qwen-plus",
        max_tokens: int = 2000,
        temperature: float = 0.3
    ) -> None:
        """
        初始化生成模块

        Args:
            api_key: API密钥
            base_url: API基础URL
            model: 模型名称
            max_tokens: 最大生成token数
            temperature: 生成温度
        """
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

        self.client = None
        self._setup_client()

    def _setup_client(self) -> None:
        """初始化OpenAI客户端"""
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        logger.info(f"LLM客户端初始化完成，模型: {self.model}")

    def generate(
        self,
        query: str,
        documents: List[Document],
        query_analysis: Optional[Dict[str, Any]] = None,
        stream: bool = False
    ) -> Dict[str, Any]:
        """
        生成法律回答

        Args:
            query: 用户查询
            documents: 检索到的文档
            query_analysis: 查询分析结果
            stream: 是否流式输出

        Returns:
            包含 answer 和 usage 的字典
        """
        # 构建上下文
        context = self._build_context(documents)

        # 构建系统提示
        system_prompt = self._build_system_prompt(query_analysis)

        # 构建用户提示
        user_prompt = self._build_user_prompt(query, context, query_analysis)

        if stream:
            return {"answer": self._generate_stream(system_prompt, user_prompt), "usage": {}}
        else:
            return self._generate_sync(system_prompt, user_prompt)

    def _build_context(self, documents: List[Document]) -> str:
        """构建检索上下文"""
        if not documents:
            return "未找到相关法律资料。"

        # 分类文档
        provisions = []
        cases = []
        others = []

        for doc in documents:
            doc_type = doc.metadata.get("doc_type", "")
            if "provision" in doc_type:
                provisions.append(doc)
            elif "case" in doc_type:
                cases.append(doc)
            else:
                others.append(doc)

        # 构建结构化上下文
        sections = []

        if provisions:
            sections.append("## 相关法律条文")
            for i, doc in enumerate(provisions[:5], 1):
                article_num = doc.metadata.get("article_number", "")
                book = doc.metadata.get("book", "")
                content = doc.page_content[:500]

                if article_num:
                    sections.append(f"\n### 法条 {i}: 民法典第{article_num}条")
                    if book:
                        sections.append(f"所属: {book}")
                sections.append(content)

        if cases:
            sections.append("\n## 相关案例")
            for i, doc in enumerate(cases[:5], 1):
                title = doc.metadata.get("title", "")
                case_cause = doc.metadata.get("case_cause", "")
                content = doc.page_content[:800]

                sections.append(f"\n### 案例 {i}: {title[:50]}")
                if case_cause:
                    sections.append(f"案由: {case_cause}")
                sections.append(content)

        if others and not provisions and not cases:
            sections.append("## 相关资料")
            for doc in others[:3]:
                sections.append(doc.page_content[:500])

        return "\n".join(sections)

    def _build_system_prompt(
        self,
        query_analysis: Optional[Dict[str, Any]] = None
    ) -> str:
        """构建系统提示"""
        base_prompt = """你是一位专业的法律顾问AI助手，专门提供中国法律咨询服务。

核心职责：
1. 基于提供的法律条文和案例，给出准确、专业的法律解答
2. 清晰展示法律推理过程，说明法律依据
3. 引用具体法条时，标注条款编号
4. 引用案例时，说明案例要点和适用性
5. 对复杂问题提供多角度分析

回答规范：
- 使用专业但易懂的语言
- 结构清晰，分点论述
- 明确区分"法律规定"和"法律建议"
- 涉及具体纠纷时，建议咨询专业律师

注意事项：
- 只基于提供的法律资料回答，不编造法条
- 如果资料不足以回答问题，坦诚说明
- 不对具体案件作出判决预测"""

        # 根据查询类型调整提示
        if query_analysis:
            category = query_analysis.get("query_category", "")
            if category == "provision_query":
                base_prompt += "\n\n当前查询类型：法条查询。请准确引用法条内容，并解释其法律含义和适用场景。"
            elif category == "case_query":
                base_prompt += "\n\n当前查询类型：案例查询。请分析案例要点、裁判理由和法律适用。"
            elif category == "legal_advice":
                base_prompt += "\n\n当前查询类型：法律咨询。请结合法条和案例给出实用建议。"
            elif category == "reasoning":
                base_prompt += "\n\n当前查询类型：法律推理。请展示完整的法律推理链条。"

        return base_prompt

    def _build_user_prompt(
        self,
        query: str,
        context: str,
        query_analysis: Optional[Dict[str, Any]] = None
    ) -> str:
        """构建用户提示"""
        prompt_parts = [
            "请基于以下法律资料回答用户问题。",
            "",
            "---",
            "【检索到的法律资料】",
            context,
            "---",
            "",
            f"【用户问题】{query}",
            "",
            "请给出专业、准确的法律回答："
        ]

        return "\n".join(prompt_parts)

    def _generate_sync(self, system_prompt: str, user_prompt: str) -> Dict[str, Any]:
        """同步生成，返回包含 answer 和 usage 的字典"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )

            # 提取 token 使用信息
            usage = {}
            if hasattr(response, 'usage') and response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                }

            return {
                "answer": response.choices[0].message.content,
                "usage": usage
            }

        except Exception as e:
            logger.error(f"生成失败: {e}")
            return {
                "answer": f"抱歉，生成回答时出现错误：{str(e)}",
                "usage": {}
            }

    def _generate_stream(
        self,
        system_prompt: str,
        user_prompt: str
    ) -> Generator[str, None, None]:
        """流式生成"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True
            )

            for chunk in response:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"流式生成失败: {e}")
            yield f"抱歉，生成回答时出现错误：{str(e)}"

    # =========================================================================
    # 专用生成方法
    # =========================================================================

    def generate_provision_explanation(
        self,
        query: str,
        provisions: List[Document]
    ) -> str:
        """生成法条解释"""
        system_prompt = """你是法律条文解释专家。请对给定的法律条文进行专业解读：

1. 条文原文引用
2. 立法目的和背景
3. 核心概念解释
4. 适用条件和范围
5. 实践中的常见问题
6. 与其他条款的关联"""

        context = self._build_context(provisions)
        user_prompt = f"""请解释以下法律条文：

{context}

用户问题：{query}"""

        return self._generate_sync(system_prompt, user_prompt)

    def generate_case_analysis(
        self,
        query: str,
        cases: List[Document]
    ) -> str:
        """生成案例分析"""
        system_prompt = """你是法律案例分析专家。请对给定的案例进行专业分析：

1. 案件基本情况概述
2. 争议焦点归纳
3. 法院裁判要旨
4. 法律适用分析
5. 案例的指导意义
6. 与用户问题的关联性"""

        context = self._build_context(cases)
        user_prompt = f"""请分析以下案例：

{context}

用户问题：{query}"""

        return self._generate_sync(system_prompt, user_prompt)

    def generate_legal_reasoning(
        self,
        query: str,
        documents: List[Document],
        reasoning_chain: Optional[str] = None
    ) -> str:
        """生成法律推理回答"""
        system_prompt = """你是法律推理专家。请基于法律条文和案例进行逻辑推理：

1. 问题分析：明确法律问题的性质
2. 法律依据：引用相关法条
3. 案例参照：参考类似案例的裁判思路
4. 推理过程：展示完整的法律逻辑链条
5. 结论建议：给出明确的法律意见

注意展示清晰的推理路径，让用户理解法律逻辑。"""

        context = self._build_context(documents)

        user_prompt_parts = [f"请进行法律推理分析：\n\n{context}"]

        if reasoning_chain:
            user_prompt_parts.append(f"\n推理路径参考：{reasoning_chain}")

        user_prompt_parts.append(f"\n用户问题：{query}")

        return self._generate_sync(system_prompt, "\n".join(user_prompt_parts))

    # =========================================================================
    # 辅助方法
    # =========================================================================

    def format_sources(self, documents: List[Document]) -> str:
        """格式化引用来源"""
        sources = []

        for i, doc in enumerate(documents, 1):
            doc_type = doc.metadata.get("doc_type", "")
            if "provision" in doc_type:
                article_num = doc.metadata.get("article_number", "")
                sources.append(f"[{i}] 《民法典》第{article_num}条")
            elif "case" in doc_type:
                title = doc.metadata.get("title", "未知案例")
                sources.append(f"[{i}] {title[:40]}")
            else:
                title = doc.metadata.get("title", "其他资料")
                sources.append(f"[{i}] {title[:40]}")

        return "\n".join(sources)

    def generate_with_sources(
        self,
        query: str,
        documents: List[Document],
        query_analysis: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """生成回答并附带来源"""
        answer = self.generate(query, documents, query_analysis)
        sources = self.format_sources(documents)

        return {
            "answer": answer,
            "sources": sources,
            "source_count": len(documents),
            "query": query
        }


def main() -> None:
    """测试入口"""
    import os

    # 尝试从配置文件加载API密钥
    api_key = os.environ.get("DASHSCOPE_API_KEY", "")

    if not api_key:
        # 尝试从项目配置加载
        config_path = "/Users/anthony/Desktop/my/Cook_RAG/api_keys.json"
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                api_key = config.get("dashscope_api_key", "")

    if not api_key:
        print("请设置DASHSCOPE_API_KEY环境变量")
        return

    # 创建生成模块
    generator = LegalGenerationModule(api_key=api_key)

    # 模拟文档
    test_docs = [
        Document(
            page_content="《民法典》第1032条：自然人享有隐私权。任何组织或者个人不得以刺探、"
                        "侵扰、泄露、公开等方式侵害他人的隐私权。隐私是自然人的私人生活安宁"
                        "和不愿为他人知晓的私密空间、私密活动、私密信息。",
            metadata={
                "doc_type": "provision",
                "article_number": 1032,
                "book": "人格权编"
            }
        ),
        Document(
            page_content="【案例】张某诉李某隐私权纠纷案\n"
                        "案由：隐私权纠纷\n"
                        "裁判要旨：被告未经原告同意，在社交媒体上公开原告的家庭住址、"
                        "电话号码等个人信息，构成对原告隐私权的侵害。",
            metadata={
                "doc_type": "case",
                "title": "张某诉李某隐私权纠纷案",
                "case_cause": "隐私权纠纷"
            }
        )
    ]

    # 测试生成
    query = "什么是隐私权？如何判断是否构成隐私权侵权？"

    print("="*60)
    print(f"查询: {query}")
    print("="*60)

    result = generator.generate_with_sources(query, test_docs)

    print("\n【回答】")
    print(result["answer"])
    print("\n【引用来源】")
    print(result["sources"])


if __name__ == "__main__":
    main()
