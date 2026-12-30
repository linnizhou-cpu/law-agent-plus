#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG系统状态定义

使用TypedDict定义LangGraph的状态结构，所有Agent共享此状态。
支持多轮对话记忆和完整的工作流状态追踪。

作者: Anthony
日期: 2025-03
"""

from typing import TypedDict, List, Dict, Any, Optional, Annotated
from operator import add
from datetime import datetime


# =============================================================================
# 子类型定义
# =============================================================================

class LegalQueryAnalysis(TypedDict):
    """查询分析结果"""
    category: str              # 查询类别: provision_query, case_query, legal_advice, reasoning
    complexity: float          # 查询复杂度: 0.0 - 1.0
    reasoning_required: bool   # 是否需要法律推理
    intent: str                # 检索意图
    strategy: str              # 推荐的检索策略
    entities: Dict[str, List]  # 提取的法律实体
    keywords: List[str]        # 关键词列表


class RetrievedDocument(TypedDict):
    """检索文档结构"""
    text: str                  # 文档内容
    doc_type: str              # 文档类型: provision, case, other
    score: float               # 相关度分数
    node_id: str               # Neo4j节点ID
    metadata: Dict[str, Any]   # 其他元数据


class AgentOutput(TypedDict):
    """Agent输出记录，用于追踪工作流"""
    agent_name: str            # Agent名称
    action: str                # 执行的动作
    result: str                # 结果摘要
    timestamp: str             # 时间戳


class Message(TypedDict):
    """对话消息"""
    role: str                  # user, assistant, system
    content: str               # 消息内容
    timestamp: str             # 时间戳


# =============================================================================
# 主状态定义
# =============================================================================

class LegalRAGState(TypedDict):
    """
    法律RAG系统的完整状态定义

    这是LangGraph StateGraph的核心状态结构，所有Agent共享此状态。
    使用Annotated类型实现消息和输出的累加。

    状态流转：
    用户查询 → Supervisor → Retrieval → Analysis → Generation → 返回结果

    属性说明：
        query: 用户原始查询
        messages: 对话历史，支持多轮对话
        query_analysis: 查询分析结果
        entities: 提取的法律实体
        documents: 检索到的文档列表
        retrieval_strategy: 使用的检索策略
        retrieval_stats: 检索统计信息
        reasoning_chain: 法律推理链
        relevant_provisions: 相关法条列表
        relevant_cases: 相关案例列表
        answer: 最终回答
        sources: 来源引用
        generation_stats: 生成统计信息
        current_agent: 当前执行的Agent
        next_agent: 下一个要执行的Agent
        agent_outputs: Agent输出记录
        iteration_count: 迭代计数
        is_complete: 工作流是否完成
        error: 错误信息
    """

    # =========================================================================
    # 核心字段
    # =========================================================================

    # 用户原始查询
    query: str

    # 消息历史（用于多轮对话）
    # 使用 Annotated[List, add] 实现消息累加
    messages: Annotated[List[Message], add]

    # =========================================================================
    # 查询分析阶段
    # =========================================================================

    # 查询分析结果
    query_analysis: Optional[LegalQueryAnalysis]

    # 提取的法律实体
    entities: Optional[Dict[str, List[str]]]

    # =========================================================================
    # 检索阶段
    # =========================================================================

    # 检索到的文档列表
    documents: Optional[List[RetrievedDocument]]

    # 检索策略
    retrieval_strategy: Optional[str]

    # 检索统计
    retrieval_stats: Optional[Dict[str, Any]]

    # =========================================================================
    # 分析/推理阶段
    # =========================================================================

    # 法律推理链
    reasoning_chain: Optional[List[str]]

    # 相关法条
    relevant_provisions: Optional[List[Dict[str, Any]]]

    # 相关案例
    relevant_cases: Optional[List[Dict[str, Any]]]

    # =========================================================================
    # 生成阶段
    # =========================================================================

    # 最终回答
    answer: Optional[str]

    # 来源引用
    sources: Optional[str]

    # 生成统计
    generation_stats: Optional[Dict[str, Any]]

    # =========================================================================
    # 工作流控制
    # =========================================================================

    # 当前执行的Agent
    current_agent: Optional[str]

    # 下一个要执行的Agent
    next_agent: Optional[str]

    # Agent输出记录（累加）
    agent_outputs: Annotated[List[AgentOutput], add]

    # 迭代计数（防止无限循环）
    iteration_count: int

    # 工作流是否完成
    is_complete: bool

    # 错误信息
    error: Optional[str]

    # =========================================================================
    # DeepResearch 深度研究阶段（新增）
    # =========================================================================

    # 研究模式: "standard" | "deep_research"
    research_mode: Optional[str]

    # 子任务列表（由 DeepResearchPlanner 生成）
    research_tasks: Optional[List[Dict[str, Any]]]

    # 当前研究迭代轮次
    research_cycles: Optional[int]

    # 各轮次的检索结果列表
    research_results: Optional[List[Dict[str, Any]]]

    # 最新的覆盖度评分 [0, 1]
    coverage_score: Optional[float]

    # 推理链步骤（由 KnowledgeSynthesizer 构建）
    reasoning_path: Optional[List[str]]

    # 合成后的结构化知识（序列化为 dict）
    synthesized_knowledge: Optional[Dict[str, Any]]


# =============================================================================
# 状态辅助函数
# =============================================================================

def create_initial_state(query: str) -> LegalRAGState:
    """
    创建初始状态

    Args:
        query: 用户查询

    Returns:
        初始化的状态字典
    """
    return LegalRAGState(
        # 核心字段
        query=query,
        messages=[],
        # 分析阶段
        query_analysis=None,
        entities=None,
        # 检索阶段
        documents=None,
        retrieval_strategy=None,
        retrieval_stats=None,
        # 推理阶段
        reasoning_chain=None,
        relevant_provisions=None,
        relevant_cases=None,
        # 生成阶段
        answer=None,
        sources=None,
        generation_stats=None,
        # 工作流控制
        current_agent=None,
        next_agent="supervisor",
        agent_outputs=[],
        iteration_count=0,
        is_complete=False,
        error=None,
        # DeepResearch 深度研究（默认值）
        research_mode="standard",
        research_tasks=None,
        research_cycles=0,
        research_results=None,
        coverage_score=None,
        reasoning_path=None,
        synthesized_knowledge=None,
    )


def merge_state(
    current_state: LegalRAGState,
    updates: Dict[str, Any]
) -> LegalRAGState:
    """
    合并状态更新

    Args:
        current_state: 当前状态
        updates: 要更新的字段

    Returns:
        更新后的状态
    """
    new_state = dict(current_state)
    new_state.update(updates)
    return LegalRAGState(**new_state)


def add_message(
    state: LegalRAGState,
    role: str,
    content: str
) -> LegalRAGState:
    """
    添加消息到对话历史

    Args:
        state: 当前状态
        role: 消息角色 (user/assistant/system)
        content: 消息内容

    Returns:
        更新后的状态
    """
    message = Message(
        role=role,
        content=content,
        timestamp=datetime.now().isoformat()
    )

    new_messages = list(state.get("messages", []))
    new_messages.append(message)

    return merge_state(state, {"messages": new_messages})


def add_agent_output(
    state: LegalRAGState,
    agent_name: str,
    action: str,
    result: str
) -> LegalRAGState:
    """
    添加Agent输出记录

    Args:
        state: 当前状态
        agent_name: Agent名称
        action: 执行的动作
        result: 结果摘要

    Returns:
        更新后的状态
    """
    output = AgentOutput(
        agent_name=agent_name,
        action=action,
        result=result,
        timestamp=datetime.now().isoformat()
    )

    new_outputs = list(state.get("agent_outputs", []))
    new_outputs.append(output)

    return merge_state(state, {"agent_outputs": new_outputs})


def get_conversation_context(state: LegalRAGState, max_turns: int = 3) -> str:
    """
    获取对话上下文

    Args:
        state: 当前状态
        max_turns: 最大轮数

    Returns:
        格式化的对话上下文字符串
    """
    messages = state.get("messages", [])
    if not messages:
        return ""

    # 取最近的N轮对话
    recent_messages = messages[-(max_turns * 2):]

    context_parts = []
    for msg in recent_messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if role == "user":
            context_parts.append(f"用户: {content}")
        elif role == "assistant":
            context_parts.append(f"助手: {content}")

    return "\n".join(context_parts)


def state_to_dict(state: LegalRAGState) -> Dict[str, Any]:
    """
    将状态转换为可序列化的字典

    Args:
        state: 状态对象

    Returns:
        可序列化的字典
    """
    result = {}
    for key, value in state.items():
        if value is None:
            result[key] = None
        elif isinstance(value, (str, int, float, bool)):
            result[key] = value
        elif isinstance(value, list):
            result[key] = list(value)
        elif isinstance(value, dict):
            result[key] = dict(value)
        else:
            result[key] = str(value)
    return result


def get_state_summary(state: LegalRAGState) -> str:
    """
    获取状态摘要，用于日志和调试

    Args:
        state: 当前状态

    Returns:
        状态摘要字符串
    """
    parts = []

    # 基本信息
    parts.append(f"查询: {state.get('query', '')[:50]}...")

    # 消息数量
    msg_count = len(state.get("messages", []))
    parts.append(f"消息数: {msg_count}")

    # 文档数量
    doc_count = len(state.get("documents", [])) if state.get("documents") else 0
    parts.append(f"文档数: {doc_count}")

    # 当前Agent
    current = state.get("current_agent", "None")
    next_agent = state.get("next_agent", "None")
    parts.append(f"当前: {current} -> 下一个: {next_agent}")

    # 迭代次数
    parts.append(f"迭代: {state.get('iteration_count', 0)}")

    # 是否完成
    parts.append(f"完成: {state.get('is_complete', False)}")

    return " | ".join(parts)


# =============================================================================
# Phase 2: 新增状态类型 - 工作流专用状态
# =============================================================================

class ConsultationState(TypedDict):
    """
    法律咨询状态

    用于法律咨询工作流，支持多轮对话和信息收集。

    属性说明：
        query: 用户原始查询
        messages: 对话历史
        consultation_type: 咨询类型（离婚、继承、合同等）
        collected_info: 已收集的信息
        required_info: 需要收集的信息列表
        current_question: 当前需要用户回答的问题
        question_history: 已提问的问题历史
        consultation_stage: 咨询阶段（collecting/analyzing/advising）
        info_completeness: 信息完整度（0-1）
        documents: 检索到的相关文档
        answer: 最终法律建议
        current_agent: 当前执行的Agent
        next_agent: 下一个要执行的Agent
        agent_outputs: Agent输出记录
        iteration_count: 迭代计数
        is_complete: 工作流是否完成
        error: 错误信息
    """
    # 基础字段
    query: str
    messages: Annotated[List[Message], add]

    # 咨询专用字段
    consultation_type: str
    collected_info: Dict[str, Any]
    required_info: List[str]
    current_question: Optional[str]
    question_history: List[Dict[str, str]]
    consultation_stage: str
    info_completeness: float

    # 检索结果
    documents: Optional[List[RetrievedDocument]]

    # 最终输出
    answer: Optional[str]

    # 工作流控制
    current_agent: Optional[str]
    next_agent: Optional[str]
    agent_outputs: Annotated[List[AgentOutput], add]
    iteration_count: int
    is_complete: bool
    error: Optional[str]


class CaseAnalysisState(TypedDict):
    """
    案件分析状态

    用于案件分析工作流，从案情解析到生成分析报告。

    属性说明：
        query: 用户原始查询（案情描述）
        case_description: 案情描述
        case_type: 案件类型
        case_elements: 案件要素（当事人、时间线、关键事件等）
        legal_issues: 法律争议焦点
        applicable_provisions: 适用法条
        similar_cases: 相似案例
        analysis_chain: 分析推理链
        analysis_report: 分析报告
        risk_assessment: 风险评估
        recommendations: 建议列表
        current_agent: 当前执行的Agent
        next_agent: 下一个要执行的Agent
        agent_outputs: Agent输出记录
        iteration_count: 迭代计数
        is_complete: 工作流是否完成
        error: 错误信息
    """
    # 基础字段
    query: str
    messages: Annotated[List[Message], add]

    # 案情信息
    case_description: str
    case_type: str
    case_elements: Dict[str, Any]

    # 分析结果
    legal_issues: List[str]
    applicable_provisions: List[Dict[str, Any]]
    similar_cases: List[Dict[str, Any]]
    analysis_chain: List[str]

    # 报告
    analysis_report: Optional[str]
    risk_assessment: Dict[str, Any]
    recommendations: List[str]

    # 工作流控制
    current_agent: Optional[str]
    next_agent: Optional[str]
    agent_outputs: Annotated[List[AgentOutput], add]
    iteration_count: int
    is_complete: bool
    error: Optional[str]


class DocumentGenerationState(TypedDict):
    """
    文书生成状态

    用于文书生成工作流，从模板选择到文档导出。

    属性说明：
        query: 用户原始请求
        document_type: 文书类型
        document_template: 模板信息
        required_fields: 必填字段列表
        filled_fields: 已填写字段
        missing_fields: 缺失字段列表
        generated_document: 生成的文书内容
        document_format: 输出格式
        review_result: 审核结果
        current_agent: 当前执行的Agent
        next_agent: 下一个要执行的Agent
        agent_outputs: Agent输出记录
        iteration_count: 迭代计数
        is_complete: 工作流是否完成
        error: 错误信息
    """
    # 基础字段
    query: str
    messages: Annotated[List[Message], add]

    # 文书信息
    document_type: str
    document_template: Dict[str, Any]

    # 字段填充
    required_fields: List[str]
    filled_fields: Dict[str, Any]
    missing_fields: List[str]

    # 生成结果
    generated_document: Optional[str]
    document_format: str
    review_result: Optional[Dict[str, Any]]

    # 工作流控制
    current_agent: Optional[str]
    next_agent: Optional[str]
    agent_outputs: Annotated[List[AgentOutput], add]
    iteration_count: int
    is_complete: bool
    error: Optional[str]


# =============================================================================
# Phase 2: 新状态的初始化函数
# =============================================================================

def create_consultation_state(query: str, consultation_type: str = "general") -> ConsultationState:
    """
    创建法律咨询初始状态

    Args:
        query: 用户查询
        consultation_type: 咨询类型

    Returns:
        初始化的咨询状态
    """
    # 根据咨询类型确定需要收集的信息
    required_info_map = {
        "离婚咨询": ["婚姻状况", "子女情况", "财产状况", "离婚原因", "双方意愿"],
        "继承咨询": ["被继承人情况", "继承人情况", "遗产范围", "遗嘱情况"],
        "合同纠纷": ["合同类型", "合同内容", "违约情况", "损失情况"],
        "劳动纠纷": ["劳动关系", "争议类型", "工资情况", "工作时间"],
        "general": ["具体问题", "相关当事人", "时间经过"]
    }

    return ConsultationState(
        # 基础字段
        query=query,
        messages=[],
        # 咨询专用
        consultation_type=consultation_type,
        collected_info={},
        required_info=required_info_map.get(consultation_type, required_info_map["general"]),
        current_question=None,
        question_history=[],
        consultation_stage="collecting",
        info_completeness=0.0,
        # 检索结果
        documents=None,
        # 输出
        answer=None,
        # 工作流控制
        current_agent=None,
        next_agent="consultation",
        agent_outputs=[],
        iteration_count=0,
        is_complete=False,
        error=None
    )


def create_case_analysis_state(case_description: str) -> CaseAnalysisState:
    """
    创建案件分析初始状态

    Args:
        case_description: 案情描述

    Returns:
        初始化的案件分析状态
    """
    return CaseAnalysisState(
        # 基础字段
        query=case_description,
        messages=[],
        # 案情信息
        case_description=case_description,
        case_type="",
        case_elements={},
        # 分析结果
        legal_issues=[],
        applicable_provisions=[],
        similar_cases=[],
        analysis_chain=[],
        # 报告
        analysis_report=None,
        risk_assessment={},
        recommendations=[],
        # 工作流控制
        current_agent=None,
        next_agent="case_parser",
        agent_outputs=[],
        iteration_count=0,
        is_complete=False,
        error=None
    )


def create_document_generation_state(
    query: str,
    document_type: str,
    filled_fields: Optional[Dict[str, Any]] = None
) -> DocumentGenerationState:
    """
    创建文书生成初始状态

    Args:
        query: 用户请求
        document_type: 文书类型
        filled_fields: 已填写的字段

    Returns:
        初始化的文书生成状态
    """
    return DocumentGenerationState(
        # 基础字段
        query=query,
        messages=[],
        # 文书信息
        document_type=document_type,
        document_template={},
        # 字段填充
        required_fields=[],
        filled_fields=filled_fields or {},
        missing_fields=[],
        # 生成结果
        generated_document=None,
        document_format="text",
        review_result=None,
        # 工作流控制
        current_agent=None,
        next_agent="type_detector",
        agent_outputs=[],
        iteration_count=0,
        is_complete=False,
        error=None
    )
