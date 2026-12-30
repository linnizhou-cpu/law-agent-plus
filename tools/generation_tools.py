#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律生成工具

封装 LegalGenerationModule 为 LangChain Tools。
这些工具供 GenerationAgent 调用，实现法律回答生成、推理和来源格式化。

作者: Anthony
日期: 2025-03
"""

from typing import Type, Dict, Any, List, Generator
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool
from langchain_core.documents import Document

# 导入现有模块
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag_modules import LegalGenerationModule


# =============================================================================
# 输入模型定义
# =============================================================================

class GenerateAnswerInput(BaseModel):
    """生成回答输入参数"""
    query: str = Field(description="用户的法律查询")
    documents: List[Dict[str, Any]] = Field(description="检索到的法律文档")
    query_analysis: Dict[str, Any] = Field(default_factory=dict, description="查询分析结果")


class LegalReasoningInput(BaseModel):
    """法律推理输入参数"""
    query: str = Field(description="用户的法律查询")
    documents: List[Dict[str, Any]] = Field(description="检索到的法律文档")
    reasoning_chain: str = Field(default="", description="推理路径参考")


class FormatSourcesInput(BaseModel):
    """格式化来源输入参数"""
    documents: List[Dict[str, Any]] = Field(description="要格式化的法律文档")


class StreamResponseInput(BaseModel):
    """流式响应输入参数"""
    query: str = Field(description="用户的法律查询")
    documents: List[Dict[str, Any]] = Field(description="检索到的法律文档")


# =============================================================================
# 工具实现
# =============================================================================

class GenerateAnswerTool(BaseTool):
    """
    法律回答生成工具

    基于检索结果生成专业的法律回答。
    底层调用 LegalGenerationModule 的 generate 方法。
    """
    name: str = "generate_answer"
    description: str = "基于检索到的法律文档生成专业的法律回答。适用于一般的法律咨询和法条解释场景。"
    args_schema: Type[BaseModel] = GenerateAnswerInput

    generation_module: LegalGenerationModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        query_analysis: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        执行回答生成

        Args:
            query: 用户查询
            documents: 检索文档列表
            query_analysis: 查询分析结果

        Returns:
            生成结果，包含 answer 和 usage
        """
        try:
            # 转换为 Document 对象
            docs = self._convert_to_documents(documents)

            # 调用生成模块
            result = self.generation_module.generate(
                query=query,
                documents=docs,
                query_analysis=query_analysis or {}
            )

            return result  # {"answer": str, "usage": dict}
        except Exception as e:
            return {
                "answer": f"生成回答时发生错误: {str(e)}",
                "usage": {"error": str(e)}
            }

    def _convert_to_documents(self, documents: List[Dict[str, Any]]) -> List[Document]:
        """将字典列表转换为Document对象"""
        return [
            Document(
                page_content=d.get("text", ""),
                metadata=d.get("metadata", d)
            )
            for d in documents
        ]


class LegalReasoningTool(BaseTool):
    """
    法律推理工具

    进行法律推理分析，展示完整的法律逻辑链条。
    适用于需要深度法律分析的场景。
    """
    name: str = "legal_reasoning"
    description: str = "进行法律推理分析，展示完整的法律逻辑链条。适用于需要深度法律分析的问题，如案件分析、法律适用等。"
    args_schema: Type[BaseModel] = LegalReasoningInput

    generation_module: LegalGenerationModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        reasoning_chain: str = ""
    ) -> Dict[str, Any]:
        """
        执行法律推理

        Args:
            query: 用户查询
            documents: 检索文档列表
            reasoning_chain: 推理路径参考

        Returns:
            推理结果
        """
        try:
            docs = self._convert_to_documents(documents)

            result = self.generation_module.generate_legal_reasoning(
                query=query,
                documents=docs,
                reasoning_chain=reasoning_chain
            )

            return result
        except Exception as e:
            return {
                "answer": f"法律推理时发生错误: {str(e)}",
                "usage": {"error": str(e)}
            }

    def _convert_to_documents(self, documents: List[Dict[str, Any]]) -> List[Document]:
        """将字典列表转换为Document对象"""
        return [
            Document(
                page_content=d.get("text", ""),
                metadata=d.get("metadata", d)
            )
            for d in documents
        ]


class FormatSourcesTool(BaseTool):
    """
    来源格式化工具

    格式化法律文档的来源引用，生成规范的引用格式。
    """
    name: str = "format_sources"
    description: str = "格式化法律文档的来源引用。将检索到的法条和案例整理为规范的引用格式。"
    args_schema: Type[BaseModel] = FormatSourcesInput

    generation_module: LegalGenerationModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(self, documents: List[Dict[str, Any]]) -> str:
        """
        执行来源格式化

        Args:
            documents: 文档列表

        Returns:
            格式化的来源字符串
        """
        try:
            docs = [
                Document(
                    page_content=d.get("text", ""),
                    metadata=d.get("metadata", d)
                )
                for d in documents
            ]
            return self.generation_module.format_sources(docs)
        except Exception as e:
            return f"格式化来源时发生错误: {str(e)}"


class StreamResponseTool(BaseTool):
    """
    流式响应生成工具

    流式生成法律回答，适用于需要实时反馈的场景。
    """
    name: str = "stream_response"
    description: str = "流式生成法律回答，适用于需要实时反馈的场景。返回生成器，可以逐步获取回答内容。"
    args_schema: Type[BaseModel] = StreamResponseInput

    generation_module: LegalGenerationModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(
        self,
        query: str,
        documents: List[Dict[str, Any]]
    ) -> str:
        """
        执行流式生成

        注意：由于LangChain工具的同步特性，此方法实际上会收集所有流式输出后返回。
        如需真正的流式体验，请直接使用 GenerationModule 的流式接口。

        Args:
            query: 用户查询
            documents: 检索文档列表

        Returns:
            完整的回答文本
        """
        try:
            docs = [
                Document(
                    page_content=d.get("text", ""),
                    metadata=d.get("metadata", d)
                )
                for d in documents
            ]

            result = self.generation_module.generate(
                query=query,
                documents=docs,
                stream=True
            )

            # 收集流式输出
            if isinstance(result.get("answer"), Generator):
                full_answer = "".join(list(result["answer"]))
                return full_answer
            return result.get("answer", "")
        except Exception as e:
            return f"流式生成时发生错误: {str(e)}"


class ProvisionExplanationTool(BaseTool):
    """
    法条解释工具

    专门用于生成法条解释的专用工具。
    """
    name: str = "provision_explanation"
    description: str = "生成法条的专业解释。当用户需要了解特定法条的含义和适用时使用。"
    args_schema: Type[BaseModel] = GenerateAnswerInput

    generation_module: LegalGenerationModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        query_analysis: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """生成法条解释"""
        try:
            docs = [
                Document(
                    page_content=d.get("text", ""),
                    metadata=d.get("metadata", d)
                )
                for d in documents
            ]

            result = self.generation_module.generate_provision_explanation(
                query=query,
                provisions=docs
            )

            return result
        except Exception as e:
            return {
                "answer": f"生成法条解释时发生错误: {str(e)}",
                "usage": {"error": str(e)}
            }


class CaseAnalysisTool(BaseTool):
    """
    案例分析工具

    专门用于生成案例分析的工具。
    """
    name: str = "case_analysis"
    description: str = "生成案例分析报告。当用户需要分析特定案例或了解案例详情时使用。"
    args_schema: Type[BaseModel] = GenerateAnswerInput

    generation_module: LegalGenerationModule = Field(exclude=True)

    class Config:
        arbitrary_types_allowed = True

    def _run(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        query_analysis: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """生成案例分析"""
        try:
            docs = [
                Document(
                    page_content=d.get("text", ""),
                    metadata=d.get("metadata", d)
                )
                for d in documents
            ]

            result = self.generation_module.generate_case_analysis(
                query=query,
                cases=docs
            )

            return result
        except Exception as e:
            return {
                "answer": f"生成案例分析时发生错误: {str(e)}",
                "usage": {"error": str(e)}
            }


# =============================================================================
# 工具工厂函数
# =============================================================================

def create_generation_tools(
    generation_module: LegalGenerationModule
) -> List[BaseTool]:
    """
    创建生成工具集合

    Args:
        generation_module: 法律生成模块

    Returns:
        工具列表
    """
    return [
        GenerateAnswerTool(generation_module=generation_module),
        LegalReasoningTool(generation_module=generation_module),
        FormatSourcesTool(generation_module=generation_module),
        StreamResponseTool(generation_module=generation_module),
        ProvisionExplanationTool(generation_module=generation_module),
        CaseAnalysisTool(generation_module=generation_module),
    ]
