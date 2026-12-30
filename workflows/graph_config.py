#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
图配置模块

定义LangGraph工作流的配置参数。

作者: Anthony
日期: 2025-03
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List


@dataclass
class GraphConfig:
    """
    LangGraph工作流配置

    属性：
        max_iterations: 最大迭代次数，防止无限循环
        default_top_k: 默认检索文档数量
        enable_streaming: 是否启用流式输出
        debug_mode: 是否启用调试模式
        agent_timeout: Agent执行超时时间（秒）
    """
    max_iterations: int = 10
    default_top_k: int = 10
    enable_streaming: bool = False
    debug_mode: bool = False
    agent_timeout: int = 60

    # Agent启用配置
    enabled_agents: List[str] = field(default_factory=lambda: [
        "supervisor",
        "analysis",
        "retrieval",
        "generation"
    ])

    # 路由配置
    routing_config: Dict[str, Any] = field(default_factory=lambda: {
        "use_llm_routing": True,
        "llm_routing_threshold": 0.7,  # 复杂度超过此值使用LLM路由
        "fallback_to_rules": True
    })

    # 检索配置
    retrieval_config: Dict[str, Any] = field(default_factory=lambda: {
        "vector_weight": 0.5,
        "graph_weight": 0.5,
        "min_documents": 3,
        "max_documents": 20
    })

    # 生成配置
    generation_config: Dict[str, Any] = field(default_factory=lambda: {
        "temperature": 0.1,
        "max_tokens": 2048,
        "include_sources": True
    })

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "GraphConfig":
        """从字典创建配置"""
        return cls(
            max_iterations=config_dict.get("max_iterations", 10),
            default_top_k=config_dict.get("default_top_k", 10),
            enable_streaming=config_dict.get("enable_streaming", False),
            debug_mode=config_dict.get("debug_mode", False),
            agent_timeout=config_dict.get("agent_timeout", 60),
            enabled_agents=config_dict.get("enabled_agents", [
                "supervisor", "analysis", "retrieval", "generation"
            ]),
            routing_config=config_dict.get("routing_config", {}),
            retrieval_config=config_dict.get("retrieval_config", {}),
            generation_config=config_dict.get("generation_config", {})
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "max_iterations": self.max_iterations,
            "default_top_k": self.default_top_k,
            "enable_streaming": self.enable_streaming,
            "debug_mode": self.debug_mode,
            "agent_timeout": self.agent_timeout,
            "enabled_agents": self.enabled_agents,
            "routing_config": self.routing_config,
            "retrieval_config": self.retrieval_config,
            "generation_config": self.generation_config
        }


# 默认配置实例
DEFAULT_CONFIG = GraphConfig()
