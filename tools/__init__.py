#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LangChain工具模块

将现有的RAG模块封装为LangChain工具，供Agent调用

部分检索工具依赖 Milvus / Neo4j 等外部组件。包级导入采用可选方式，
避免只使用法律计算器或案件分析工具时被检索依赖阻塞。
"""

from .limitation_calculator import (
    LimitationCalculator,
    LimitationStatus,
    LimitationResult,
    calculate_limitation,
)
from .damages_calculator import (
    DamagesCalculator,
    DamagesResult,
    DamagesItem,
    DamageType,
    calculate_personal_injury_damages,
    calculate_labor_damages,
)

try:
    from .retrieval_tools import (
        VectorSearchTool,
        GraphSearchTool,
        HybridSearchTool,
        ProvisionSearchTool,
        CaseSearchTool,
    )
except ModuleNotFoundError:
    VectorSearchTool = None
    GraphSearchTool = None
    HybridSearchTool = None
    ProvisionSearchTool = None
    CaseSearchTool = None

try:
    from .analysis_tools import (
        AnalyzeQueryTool,
        ClassifyIntentTool,
        ExtractEntitiesTool,
    )
except ModuleNotFoundError:
    AnalyzeQueryTool = None
    ClassifyIntentTool = None
    ExtractEntitiesTool = None

try:
    from .generation_tools import (
        GenerateAnswerTool,
        LegalReasoningTool,
        FormatSourcesTool,
    )
except ModuleNotFoundError:
    GenerateAnswerTool = None
    LegalReasoningTool = None
    FormatSourcesTool = None

__all__ = [
    # 检索工具
    "VectorSearchTool",
    "GraphSearchTool",
    "HybridSearchTool",
    "ProvisionSearchTool",
    "CaseSearchTool",
    # 分析工具
    "AnalyzeQueryTool",
    "ClassifyIntentTool",
    "ExtractEntitiesTool",
    # 生成工具
    "GenerateAnswerTool",
    "LegalReasoningTool",
    "FormatSourcesTool",
    # Phase 3: 计算工具
    "LimitationCalculator",
    "LimitationStatus",
    "LimitationResult",
    "calculate_limitation",
    "DamagesCalculator",
    "DamagesResult",
    "DamagesItem",
    "DamageType",
    "calculate_personal_injury_damages",
    "calculate_labor_damages",
]
