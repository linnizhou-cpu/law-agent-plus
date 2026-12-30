#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG多Agent系统 - 主入口

基于LangGraph的多Agent协作法律问答系统。

使用方法：
    # 交互模式
    python main_graph.py

    # 单次查询
    python main_graph.py --query "民法典第34条的内容是什么？"

    # 查看系统状态
    python main_graph.py --stats

作者: Anthony
日期: 2025-03
"""

import os
import sys
import argparse
import json
from typing import Dict, Any, Optional

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LegalRAGConfig
from rag_modules import (
    MilvusLegalIndexModule,
    GraphLegalRetrievalModule,
    LegalGenerationModule
)
from workflows.legal_rag_graph import LegalRAGGraph
from workflows.graph_config import GraphConfig
from state.legal_state import state_to_dict


class LegalRAGGraphApp:
    """
    法律RAG多Agent系统应用

    基于LangGraph的多Agent协作架构，提供法律问答服务。
    """

    def __init__(self, config: Optional[LegalRAGConfig] = None):
        """
        初始化应用

        Args:
            config: 系统配置
        """
        self.config = config or LegalRAGConfig()
        self.vector_index = None
        self.graph_retrieval = None
        self.generation_module = None
        self.graph_app = None
        self._initialized = False

    def initialize(self) -> bool:
        """
        初始化系统

        Returns:
            初始化是否成功
        """
        try:
            print("正在初始化法律RAG多Agent系统...")

            # 1. 初始化向量索引模块
            print("  - 加载向量索引模块...")
            self.vector_index = MilvusLegalIndexModule(
                host=self.config.milvus_host,
                port=self.config.milvus_port,
                collection_name=self.config.milvus_collection_name,
                dimension=self.config.milvus_dimension,
                model_name=self.config.embedding_model
            )
            self.vector_index.create_collection()
            self.vector_index.create_index()

            # 2. 初始化图检索模块
            print("  - 加载图检索模块...")
            self.graph_retrieval = GraphLegalRetrievalModule(
                neo4j_uri=self.config.neo4j_uri,
                neo4j_user=self.config.neo4j_user,
                neo4j_password=self.config.neo4j_password,
                llm_model=self.config.llm_model
            )
            self.graph_retrieval.initialize()

            # 3. 初始化生成模块
            print("  - 加载生成模块...")
            api_key = self._get_api_key()
            self.generation_module = LegalGenerationModule(
                api_key=api_key,
                base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                model=self.config.llm_model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature
            )

            # 共享LLM客户端
            self.graph_retrieval.llm_client = self.generation_module.client

            # 4. 初始化LangGraph工作流
            print("  - 构建多Agent工作流...")
            graph_config = GraphConfig(
                max_iterations=10,
                default_top_k=self.config.vector_top_k,
                debug_mode=False
            )

            self.graph_app = LegalRAGGraph(
                llm_client=self.generation_module.client,
                vector_index=self.vector_index,
                graph_retrieval=self.graph_retrieval,
                generation_module=self.generation_module,
                config=graph_config
            )
            # LegalRAGGraph 在 __init__ 中已经编译了图

            self._initialized = True
            print("系统初始化完成！\n")
            return True

        except Exception as e:
            print(f"初始化失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _get_api_key(self) -> str:
        """获取API密钥"""
        # 优先从环境变量获取
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if api_key:
            return api_key

        # 从配置文件获取
        api_key_path = os.path.join(
            os.path.dirname(__file__),
            "api_keys.json"
        )
        if os.path.exists(api_key_path):
            with open(api_key_path, "r") as f:
                keys = json.load(f)
                return keys.get("dashscope", "")

        raise ValueError("未找到API密钥，请设置DASHSCOPE_API_KEY环境变量或创建api_keys.json")

    def query(
        self,
        question: str,
        thread_id: Optional[str] = None,
        mode: str = "standard"
    ) -> Dict[str, Any]:
        """
        执行查询

        Args:
            question: 用户问题
            thread_id: 会话ID（用于多轮对话）
            mode: 研究模式；"deep_research" 强制深度研究，
                  "standard_forced" 强制标准检索，"standard" 自动路由

        Returns:
            查询结果
        """
        if not self._initialized:
            raise RuntimeError("系统未初始化，请先调用initialize()")

        return self.graph_app.query(question, thread_id, mode=mode)

    def chat(
        self,
        message: str,
        thread_id: str = "default"
    ) -> Dict[str, Any]:
        """
        多轮对话

        Args:
            message: 用户消息
            thread_id: 会话ID

        Returns:
            回复结果
        """
        return self.query(message, thread_id)

    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        stats = {
            "initialized": self._initialized,
            "mode": "multi_agent_langgraph",
            "agents": ["supervisor", "analysis", "retrieval", "generation"],
            "config": {
                "llm_model": self.config.llm_model,
                "embedding_model": self.config.embedding_model,
                "vector_top_k": self.config.vector_top_k,
                "max_iterations": 10
            }
        }

        if self.vector_index:
            try:
                milvus_stats = self.vector_index.get_stats()
                stats["milvus"] = milvus_stats
            except Exception:
                stats["milvus"] = {"error": "无法获取统计信息"}

        return stats

    def close(self):
        """关闭系统"""
        if self.graph_retrieval:
            self.graph_retrieval.close()
        self._initialized = False
        print("系统已关闭")


def interactive_mode(app: LegalRAGGraphApp):
    """交互模式"""
    print("\n" + "=" * 60)
    print("法律RAG多Agent系统 (基于LangGraph)")
    print("=" * 60)
    print("输入您的问题，输入 'quit' 或 'exit' 退出")
    print("输入 'stats' 查看系统状态")
    print("输入 'clear' 开始新对话")
    print("=" * 60 + "\n")

    thread_id = "interactive_session"
    turn_count = 0

    while True:
        try:
            # 获取用户输入
            user_input = input("\n您: ").strip()

            if not user_input:
                continue

            # 处理命令
            if user_input.lower() in ["quit", "exit", "q"]:
                print("\n感谢使用，再见！")
                break

            if user_input.lower() == "stats":
                stats = app.get_stats()
                print("\n系统状态:")
                print(json.dumps(stats, indent=2, ensure_ascii=False))
                continue

            if user_input.lower() == "clear":
                thread_id = f"interactive_session_{turn_count + 1}"
                print("\n已开始新对话。")
                continue

            # 执行查询
            print("\n思考中...")
            turn_count += 1

            result = app.query(user_input, thread_id)

            # 显示回答
            print(f"\n助手: {result.get('answer', '抱歉，无法生成回答')}")

            # 显示来源（如果有）
            if result.get("sources"):
                print(f"\n{result['sources']}")

            # 显示调试信息
            print(f"\n[调试] 策略: {result.get('retrieval_strategy', 'N/A')} | "
                  f"文档数: {result.get('document_count', 0)} | "
                  f"Agent执行: {len(result.get('agent_outputs', []))} 步")

        except KeyboardInterrupt:
            print("\n\n已中断，再见！")
            break
        except Exception as e:
            print(f"\n错误: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="法律RAG多Agent系统 (基于LangGraph)"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="单次查询"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="显示系统统计信息"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="交互模式"
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default="default",
        help="会话ID（用于多轮对话）"
    )

    args = parser.parse_args()

    # 创建应用
    app = LegalRAGGraphApp()

    # 初始化
    if not app.initialize():
        print("系统初始化失败")
        sys.exit(1)

    try:
        if args.stats:
            # 显示统计信息
            stats = app.get_stats()
            print(json.dumps(stats, indent=2, ensure_ascii=False))

        elif args.query:
            # 单次查询
            result = app.query(args.query, args.thread_id)
            print(f"\n回答: {result.get('answer', '')}")

            if result.get("sources"):
                print(f"\n来源:\n{result['sources']}")

        else:
            # 交互模式
            interactive_mode(app)

    finally:
        app.close()


if __name__ == "__main__":
    main()
