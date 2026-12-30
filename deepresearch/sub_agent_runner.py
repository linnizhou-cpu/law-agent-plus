#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Sub-Agent 并行执行引擎

参考 DeerFlow v2.0 Sub-Agents 并行执行机制，
使用 asyncio.gather 并行运行多个检索子任务。

作者: Anthony
日期: 2026-04
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from .planner import ResearchTask

logger = logging.getLogger(__name__)


# =============================================================================
# 结果数据结构
# =============================================================================

@dataclass
class ResearchResult:
    """单个子任务的检索结果"""
    task_id: str
    task_type: str
    query: str
    documents: List[Dict[str, Any]] = field(default_factory=list)
    provisions: List[Dict[str, Any]] = field(default_factory=list)
    cases: List[Dict[str, Any]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    success: bool = True
    error_message: str = ""


# =============================================================================
# 并行执行引擎
# =============================================================================

class SubAgentRunner:
    """
    并行 Sub-Agent 执行引擎

    参考 DeerFlow: Sub-agents run in parallel when possible,
    report back structured results。

    使用 asyncio.gather 并发执行多个检索子任务，
    并通过 max_parallel 控制并发度（防止 Qwen API 限速）。
    """

    def __init__(
        self,
        executor_map: Dict[str, Callable],
        max_parallel: int = 3,
    ) -> None:
        """
        初始化执行引擎

        Args:
            executor_map: 任务类型 → 执行函数的映射字典
                          key 为 ResearchTask.task_type
                          value 为 async def execute(task: ResearchTask) -> ResearchResult
            max_parallel: 最大并行执行数（防止 API 限速），默认 3
        """
        self.executor_map = executor_map
        self.max_parallel = max_parallel
        self._semaphore: Optional[asyncio.Semaphore] = None

    async def run_parallel(
        self,
        tasks: List[ResearchTask],
    ) -> List[ResearchResult]:
        """
        并行执行多个检索子任务

        考虑依赖关系：无依赖的任务立即并行；有前置依赖的任务在前置完成后执行。

        Args:
            tasks: 子任务列表

        Returns:
            所有任务的执行结果列表
        """
        self._semaphore = asyncio.Semaphore(self.max_parallel)
        completed: Dict[str, ResearchResult] = {}

        # 按优先级排序
        pending = sorted(tasks, key=lambda t: t.priority)

        while pending:
            # 找出当前可以执行的任务（依赖已满足）
            runnable = [
                t for t in pending
                if all(dep in completed for dep in t.depends_on)
            ]
            if not runnable:
                # 所有剩余任务均无法执行（循环依赖），中断
                logger.warning("存在无法执行的任务（可能有循环依赖），跳过: %s", [t.task_id for t in pending])
                break

            # 并行执行当前批次
            batch_results = await asyncio.gather(
                *[self._run_single(task) for task in runnable],
                return_exceptions=False,
            )
            for result in batch_results:
                completed[result.task_id] = result

            # 从待执行列表移除已完成的任务
            done_ids = {r.task_id for r in batch_results}
            pending = [t for t in pending if t.task_id not in done_ids]

        return list(completed.values())

    def run_parallel_sync(
        self,
        tasks: List[ResearchTask],
    ) -> List[ResearchResult]:
        """
        同步版本（在已有事件循环外调用）

        Args:
            tasks: 子任务列表

        Returns:
            所有任务的执行结果列表
        """
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 已在事件循环中，用线程池跑新循环（避免嵌套）
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, self.run_parallel(tasks))
                    return future.result()
            return loop.run_until_complete(self.run_parallel(tasks))
        except RuntimeError:
            return asyncio.run(self.run_parallel(tasks))

    # -------------------------------------------------------------------------
    # 内部辅助方法
    # -------------------------------------------------------------------------

    async def _run_single(self, task: ResearchTask) -> ResearchResult:
        """在 semaphore 限制下执行单个任务"""
        async with self._semaphore:
            task.status = "running"
            start = time.monotonic()
            try:
                executor = self.executor_map.get(task.task_type)
                if executor is None:
                    raise ValueError(f"未知任务类型: {task.task_type}")

                # 若 executor 是同步函数，放入线程池
                if asyncio.iscoroutinefunction(executor):
                    result = await executor(task)
                else:
                    loop = asyncio.get_event_loop()
                    result = await loop.run_in_executor(None, executor, task)

                result.elapsed_seconds = time.monotonic() - start
                task.status = "done"
                task.result = {
                    "documents": result.documents,
                    "provisions": result.provisions,
                    "cases": result.cases,
                }
                logger.info("子任务 [%s] 完成: %.2fs, 文档数=%d", task.task_id, result.elapsed_seconds, len(result.documents))
                return result

            except Exception as exc:
                elapsed = time.monotonic() - start
                logger.error("子任务 [%s] 执行失败: %s", task.task_id, exc)
                task.status = "failed"
                return ResearchResult(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    query=task.query,
                    elapsed_seconds=elapsed,
                    success=False,
                    error_message=str(exc),
                )


# =============================================================================
# 默认执行器工厂
# =============================================================================

def build_default_executor_map(
    vector_index,
    graph_retrieval,
    llm_client,
    llm_model: str = "qwen-plus",
    top_k: int = 8,
) -> Dict[str, Callable]:
    """
    根据现有 RAG 模块构建默认执行器映射

    Args:
        vector_index: MilvusLegalIndexModule 实例
        graph_retrieval: GraphLegalRetrievalModule 实例
        llm_client: OpenAI 客户端
        llm_model: LLM 模型名称
        top_k: 默认检索结果数量

    Returns:
        executor_map 字典
    """

    def provision_lookup(task: ResearchTask) -> ResearchResult:
        """法条精确检索"""
        if vector_index is None:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message="vector_index 不可用")
        try:
            raw = vector_index.search(task.query, top_k=top_k, doc_type="provision")
            docs = _normalize_docs(raw)
            provisions = [d for d in docs if d.get("doc_type") == "provision"]
            return ResearchResult(
                task_id=task.task_id,
                task_type=task.task_type,
                query=task.query,
                documents=docs,
                provisions=provisions,
            )
        except Exception as exc:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message=str(exc))

    def case_search(task: ResearchTask) -> ResearchResult:
        """案例语义检索"""
        if vector_index is None:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message="vector_index 不可用")
        try:
            raw = vector_index.search(task.query, top_k=top_k, doc_type="case")
            docs = _normalize_docs(raw)
            cases = [d for d in docs if d.get("doc_type") == "case"]
            return ResearchResult(
                task_id=task.task_id,
                task_type=task.task_type,
                query=task.query,
                documents=docs,
                cases=cases,
            )
        except Exception as exc:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message=str(exc))

    def graph_hop(task: ResearchTask) -> ResearchResult:
        """多跳图检索"""
        if graph_retrieval is None:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message="graph_retrieval 不可用")
        try:
            raw = graph_retrieval.search(task.query, top_k=top_k)
            docs = _normalize_docs(raw)
            return ResearchResult(
                task_id=task.task_id,
                task_type=task.task_type,
                query=task.query,
                documents=docs,
            )
        except Exception as exc:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message=str(exc))

    def concept_reasoning(task: ResearchTask) -> ResearchResult:
        """法律概念推理（调用LLM）"""
        if llm_client is None:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message="llm_client 不可用")
        try:
            response = llm_client.chat.completions.create(
                model=llm_model,
                messages=[
                    {"role": "system", "content": "你是一位专业的法律顾问，请对以下法律概念问题进行分析推断。"},
                    {"role": "user", "content": task.query},
                ],
                temperature=0.3,
                max_tokens=1024,
            )
            reasoning_text = response.choices[0].message.content or ""
            docs = [{"text": reasoning_text, "doc_type": "reasoning", "score": 1.0, "metadata": {"source": "llm_reasoning"}}]
            return ResearchResult(
                task_id=task.task_id,
                task_type=task.task_type,
                query=task.query,
                documents=docs,
            )
        except Exception as exc:
            return ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query, success=False, error_message=str(exc))

    def cross_reference(task: ResearchTask) -> ResearchResult:
        """法条交叉引用分析（向量检索 + 图检索组合）"""
        result = ResearchResult(task_id=task.task_id, task_type=task.task_type, query=task.query)
        if vector_index is not None:
            try:
                raw = vector_index.search(task.query, top_k=top_k // 2)
                result.documents.extend(_normalize_docs(raw))
            except Exception as exc:
                logger.warning("cross_reference 向量检索失败: %s", exc)
        if graph_retrieval is not None:
            try:
                raw = graph_retrieval.search(task.query, top_k=top_k // 2)
                result.documents.extend(_normalize_docs(raw))
            except Exception as exc:
                logger.warning("cross_reference 图检索失败: %s", exc)
        result.provisions = [d for d in result.documents if d.get("doc_type") == "provision"]
        return result

    return {
        ResearchTask.TYPE_PROVISION_LOOKUP: provision_lookup,
        ResearchTask.TYPE_CASE_SEARCH: case_search,
        ResearchTask.TYPE_GRAPH_HOP: graph_hop,
        ResearchTask.TYPE_CONCEPT_REASONING: concept_reasoning,
        ResearchTask.TYPE_CROSS_REFERENCE: cross_reference,
    }


def _normalize_docs(raw: Any) -> List[Dict[str, Any]]:
    """将各种检索模块的返回格式统一为字典列表"""
    if not raw:
        return []
    normalized = []
    for item in raw:
        if isinstance(item, dict):
            normalized.append(item)
        elif hasattr(item, "__dict__"):
            normalized.append(vars(item))
        elif hasattr(item, "page_content"):
            # LangChain Document
            normalized.append({
                "text": item.page_content,
                "doc_type": item.metadata.get("doc_type", "other"),
                "score": item.metadata.get("score", 0.0),
                "metadata": item.metadata,
            })
        else:
            normalized.append({"text": str(item), "doc_type": "other", "score": 0.0, "metadata": {}})
    return normalized
