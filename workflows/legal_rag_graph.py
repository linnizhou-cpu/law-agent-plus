#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG LangGraph工作流

定义完整的StateGraph，整合所有Agent和路由逻辑。

作者: Anthony
日期: 2025-03
"""

from typing import Dict, Any, Optional, List
from langgraph.graph import StateGraph, END

from state.legal_state import (
    LegalRAGState,
    create_initial_state,
    add_message,
    merge_state,
    state_to_dict
)
from agents.supervisor import SupervisorAgent
from agents.retrieval_agent import RetrievalAgent
from agents.analysis_agent import AnalysisAgent
from agents.generation_agent import GenerationAgent
from workflows.conditional_routing import (
    route_from_supervisor,
    route_from_retrieval,
    route_from_analysis,
    route_from_generation,
    route_from_deep_research,
)
from workflows.graph_config import GraphConfig, DEFAULT_CONFIG
from deepresearch import (
    DeepResearchPlanner,
    SubAgentRunner,
    ResearchCoordinator,
    KnowledgeSynthesizer,
    CoverageEvaluator,
    build_default_executor_map,
)


class LegalRAGGraph:
    """
    法律RAG LangGraph工作流

    使用LangGraph的StateGraph实现多Agent协作工作流。
    工作流：START → Supervisor → [Analysis → Retrieval → Generation] → END
    """

    def __init__(
        self,
        llm_client,
        vector_index,
        graph_retrieval,
        generation_module,
        config: Optional[GraphConfig] = None
    ):
        """
        初始化工作流

        Args:
            llm_client: OpenAI客户端
            vector_index: Milvus向量索引模块
            graph_retrieval: Neo4j图检索模块
            generation_module: 法律生成模块
            config: 工作流配置
        """
        self.llm_client = llm_client
        self.vector_index = vector_index
        self.graph_retrieval = graph_retrieval
        self.generation_module = generation_module
        self.config = config or DEFAULT_CONFIG

        # 初始化Agents
        self.supervisor = SupervisorAgent(
            llm_client=llm_client,
            max_iterations=self.config.max_iterations
        )
        self.retrieval_agent = RetrievalAgent(
            vector_index=vector_index,
            graph_retrieval=graph_retrieval,
            llm_client=llm_client,
            default_top_k=self.config.default_top_k
        )
        self.analysis_agent = AnalysisAgent(
            llm_client=llm_client
        )
        self.generation_agent = GenerationAgent(
            generation_module=generation_module,
            llm_client=llm_client
        )

        # 初始化 DeepResearch 协调器
        self._build_deep_research_coordinator()

        # 构建图
        self.app = self._build_graph()

    def _build_deep_research_coordinator(self) -> None:
        """构建 DeepResearch 协调器及相关组件"""
        executor_map = build_default_executor_map(
            vector_index=self.vector_index,
            graph_retrieval=self.graph_retrieval,
            llm_client=self.llm_client,
            top_k=self.config.default_top_k,
        )
        planner = DeepResearchPlanner(llm_client=self.llm_client, max_tasks=5)
        runner = SubAgentRunner(executor_map=executor_map, max_parallel=3)
        evaluator = CoverageEvaluator(llm_client=self.llm_client)
        synthesizer = KnowledgeSynthesizer(llm_client=self.llm_client)
        self.research_coordinator = ResearchCoordinator(
            planner=planner,
            runner=runner,
            evaluator=evaluator,
            synthesizer=synthesizer,
            max_cycles=3,
        )

    def _deep_research_node(self, state: LegalRAGState) -> LegalRAGState:
        """
        DeepResearch LangGraph 节点

        执行迭代式多跳深度法律研究，将结果写回 state 供 GenerationAgent 使用。
        """
        query = state.get("query", "")
        query_analysis = state.get("query_analysis") or {}
        hop_count = query_analysis.get("hop_count", 2)

        try:
            session = self.research_coordinator.run(
                query=query,
                hop_count=hop_count,
                query_analysis=query_analysis,
            )
            knowledge = session.final_knowledge

            updates: Dict[str, Any] = {
                "current_agent": "deep_research",
                "research_cycles": session.total_cycles,
                "coverage_score": (
                    session.coverage_history[-1].coverage_score
                    if session.coverage_history else 0.0
                ),
                "research_results": [
                    {
                        "task_id": r.task_id,
                        "task_type": r.task_type,
                        "doc_count": len(r.documents),
                        "success": r.success,
                    }
                    for r in session.all_results
                ],
            }

            if knowledge:
                updates["documents"] = knowledge.all_documents[:20]
                updates["relevant_provisions"] = knowledge.provisions[:10]
                updates["relevant_cases"] = knowledge.cases[:5]
                updates["reasoning_path"] = knowledge.reasoning_chain
                updates["synthesized_knowledge"] = {
                    "key_concepts": knowledge.key_concepts,
                    "legal_principles": knowledge.legal_principles,
                    "contradictions": knowledge.contradictions,
                    "reasoning_outline": knowledge.reasoning_outline,
                    "final_conclusion": knowledge.synthesis_metadata.get("final_conclusion", ""),
                    "confidence": knowledge.synthesis_metadata.get("confidence", 0.0),
                }

        except Exception as exc:
            updates = {
                "error": f"DeepResearch 执行失败: {exc}",
                "current_agent": "deep_research",
            }

        return merge_state(state, updates)

    def _build_graph(self) -> StateGraph:
        """构建StateGraph（含 DeepResearch 分支）"""
        workflow = StateGraph(LegalRAGState)

        # 添加原有节点
        workflow.add_node("supervisor", self.supervisor.run)
        workflow.add_node("analysis", self.analysis_agent.run)
        workflow.add_node("retrieval", self.retrieval_agent.run)
        workflow.add_node("generation", self.generation_agent.run)

        # 新增 DeepResearch 节点
        workflow.add_node("deep_research_planner", self._deep_research_node)

        # 设置入口点
        workflow.set_entry_point("supervisor")

        # 条件边 - Supervisor路由
        workflow.add_conditional_edges(
            "supervisor",
            route_from_supervisor,
            {
                "analysis": "analysis",
                "retrieval": "retrieval",
                "generation": "generation",
                "deep_research_planner": "deep_research_planner",
                "end": END
            }
        )

        # 条件边 - Analysis路由（简单查询→retrieval，复杂查询→deep_research_planner）
        workflow.add_conditional_edges(
            "analysis",
            route_from_analysis,
            {
                "retrieval": "retrieval",
                "deep_research_planner": "deep_research_planner",
                "supervisor": "supervisor"
            }
        )

        # 条件边 - Retrieval路由（原有逻辑不变）
        workflow.add_conditional_edges(
            "retrieval",
            route_from_retrieval,
            {
                "analysis": "analysis",
                "generation": "generation",
                "supervisor": "supervisor"
            }
        )

        # 条件边 - DeepResearch路由
        workflow.add_conditional_edges(
            "deep_research_planner",
            route_from_deep_research,
            {
                "generation": "generation",
                "supervisor": "supervisor"
            }
        )

        # 条件边 - Generation路由
        workflow.add_conditional_edges(
            "generation",
            route_from_generation,
            {
                "end": END,
                "supervisor": "supervisor"
            }
        )

        return workflow.compile()

    def query(
        self,
        query: str,
        thread_id: Optional[str] = None,
        mode: str = "standard"
    ) -> Dict[str, Any]:
        """
        执行查询

        Args:
            query: 用户查询
            thread_id: 会话ID（用于多轮对话）
            mode: 研究模式；"deep_research" 强制走深度研究，
                  "standard_forced" 强制走标准检索（跳过复杂度路由），
                  "standard" 使用默认自动路由

        Returns:
            查询结果
        """
        # 创建初始状态
        state = create_initial_state(query)
        if mode in ("deep_research", "standard_forced"):
            state["research_mode"] = mode
        state = add_message(state, "user", query)

        # 执行图
        result_state = self.app.invoke(state)

        # 返回结果
        return {
            "query": query,
            "answer": result_state.get("answer", ""),
            "sources": result_state.get("sources", ""),
            "query_analysis": result_state.get("query_analysis", {}),
            "documents": result_state.get("documents", []),
            "retrieval_strategy": result_state.get("retrieval_strategy", ""),
            "agent_outputs": result_state.get("agent_outputs", []),
            "is_complete": result_state.get("is_complete", False),
            # DeepResearch 扩展字段
            "research_mode": result_state.get("research_mode", "standard"),
            "research_cycles": result_state.get("research_cycles", 0),
            "coverage_score": result_state.get("coverage_score"),
            "reasoning_path": result_state.get("reasoning_path", []),
            "synthesized_knowledge": result_state.get("synthesized_knowledge"),
        }

    def chat(
        self,
        message: str,
        thread_id: str = "default"
    ) -> Dict[str, Any]:
        """多轮对话"""
        return self.query(message, thread_id)

    def get_graph_visualization(self) -> str:
        """获取图的可视化表示（含 DeepResearch 分支）"""
        return """
        ┌──────────────────────────────────────────────────────────────┐
        │                       START                                  │
        └──────────────────────────────┬───────────────────────────────┘
                                       │
                                       ▼
        ┌──────────────────────────────────────────────────────────────┐
        │                     SUPERVISOR (协调)                        │
        └──────────────────────────────┬───────────────────────────────┘
                                       │
               ┌───────────────────────┼──────────────────────┐
               │                       │                      │
               ▼                       ▼                      ▼
        ┌────────────┐          ┌────────────┐         ┌────────────┐
        │  ANALYSIS  │          │  RETRIEVAL │         │ GENERATION │
        │  (分析)    │          │  (标准检索) │         │  (生成)   │
        └─────┬──────┘          └─────┬──────┘         └─────┬──────┘
              │                       │                       │
         复杂查询                  结果不足                    │
              │                       │                       │
              ▼                       │                       │
        ┌────────────────────────┐    │                       │
        │  DEEP_RESEARCH_PLANNER │ ←──┘                       │
        │  (迭代式深度研究)       │                            │
        │  Planner→Runner→Synth │─────────────────────────→  │
        └────────────────────────┘                           END
        """
