#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG系统主入口
作者: Anthony
日期: 2025-12-29
功能: 提供法律知识问答的完整流程
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List

# 禁用 tokenizers 并行以避免 fork 警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import LegalRAGConfig
from rag_modules import (
    MilvusLegalIndexModule,
    GraphLegalRetrievalModule,
    LegalQueryRouter,
    LegalGenerationModule
)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LegalRAGSystem:
    """
    法律RAG系统

    集成向量检索、图检索、智能路由和LLM生成的完整法律问答系统
    """

    def __init__(self, config: Optional[LegalRAGConfig] = None) -> None:
        """
        初始化法律RAG系统

        Args:
            config: 系统配置，如果为None则使用默认配置
        """
        self.config = config or LegalRAGConfig()

        # 模块实例
        self.vector_index: Optional[MilvusLegalIndexModule] = None
        self.graph_retrieval: Optional[GraphLegalRetrievalModule] = None
        self.query_router: Optional[LegalQueryRouter] = None
        self.generator: Optional[LegalGenerationModule] = None

        # 系统状态
        self.initialized = False

    def initialize(self) -> bool:
        """
        初始化所有模块

        Returns:
            是否初始化成功
        """
        logger.info("正在初始化法律RAG系统...")

        try:
            # 1. 初始化向量索引模块
            logger.info("初始化向量索引模块...")
            self.vector_index = MilvusLegalIndexModule(
                host=self.config.milvus_host,
                port=self.config.milvus_port,
                collection_name=self.config.milvus_collection_name,
                dimension=self.config.milvus_dimension,
                model_name=self.config.embedding_model
            )

            # 检查集合是否存在
            if not self.vector_index.has_collection():
                logger.warning("Milvus集合不存在，需要先构建索引")
                logger.info("提示: 运行 python build_index.py 构建索引")

            # 2. 初始化图检索模块
            logger.info("初始化图检索模块...")
            self.graph_retrieval = GraphLegalRetrievalModule(
                neo4j_uri=self.config.neo4j_uri,
                neo4j_user=self.config.neo4j_user,
                neo4j_password=self.config.neo4j_password,
                llm_client=None,  # 稍后设置
                llm_model=self.config.llm_model
            )

            if not self.graph_retrieval.initialize():
                logger.warning("图检索模块初始化失败，将仅使用向量检索")

            # 3. 初始化生成模块
            logger.info("初始化生成模块...")
            api_key = self._load_api_key()
            if not api_key:
                logger.error("未找到API密钥，无法初始化生成模块")
                return False

            self.generator = LegalGenerationModule(
                api_key=api_key,
                base_url=self.config.llm_base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1",
                model=self.config.llm_model,
                max_tokens=self.config.max_tokens,
                temperature=self.config.temperature
            )

            # 设置图检索的LLM客户端
            self.graph_retrieval.llm_client = self.generator.client
            self.graph_retrieval.llm_model = self.config.llm_model

            # 4. 初始化查询路由器
            logger.info("初始化查询路由器...")
            self.query_router = LegalQueryRouter(
                vector_retrieval=self.vector_index,
                graph_retrieval=self.graph_retrieval,
                llm_client=self.generator.client,
                llm_model=self.config.llm_model
            )

            self.initialized = True
            logger.info("法律RAG系统初始化完成")
            return True

        except Exception as e:
            logger.error(f"初始化失败: {e}")
            return False

    def _load_api_key(self) -> Optional[str]:
        """加载API密钥"""
        # 优先从环境变量获取
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if api_key:
            return api_key

        # 从配置文件获取
        api_key_path = Path(__file__).parent.parent / "api_keys.json"
        if api_key_path.exists():
            with open(api_key_path, 'r') as f:
                config = json.load(f)
                # 尝试多个可能的字段名
                return (
                    config.get("dashscope_api_key") or
                    config.get("aliyun-bailian") or
                    config.get("DASHSCOPE_API_KEY")
                )

        return None

    def query(
        self,
        question: str,
        top_k: int = 10,
        show_sources: bool = True
    ) -> Dict[str, Any]:
        """
        处理用户查询

        Args:
            question: 用户问题
            top_k: 检索结果数量
            show_sources: 是否显示来源

        Returns:
            包含回答和元信息的字典
        """
        if not self.initialized:
            return {
                "success": False,
                "error": "系统未初始化",
                "answer": ""
            }

        logger.info(f"处理查询: {question}")

        try:
            # 1. 智能路由检索
            documents, analysis = self.query_router.route_query(question, top_k=top_k)

            logger.info(
                f"检索完成: {len(documents)}个结果, "
                f"策略: {analysis.recommended_strategy.value}"
            )

            # 2. 生成回答
            query_analysis_dict = {
                "query_category": analysis.query_category.value,
                "query_complexity": analysis.query_complexity,
                "reasoning_required": analysis.reasoning_required
            }

            if analysis.reasoning_required:
                # 使用法律推理生成
                gen_result = self.generator.generate_legal_reasoning(
                    question,
                    documents,
                    reasoning_chain=analysis.reasoning
                )
            else:
                gen_result = self.generator.generate(
                    question,
                    documents,
                    query_analysis=query_analysis_dict
                )

            # 提取 answer 和 usage
            answer = gen_result.get("answer", "") if isinstance(gen_result, dict) else gen_result
            usage = gen_result.get("usage", {}) if isinstance(gen_result, dict) else {}

            # 3. 构建返回结果
            result = {
                "success": True,
                "answer": answer,
                "usage": usage,
                "query": question,
                "analysis": {
                    "category": analysis.query_category.value,
                    "strategy": analysis.recommended_strategy.value,
                    "complexity": analysis.query_complexity,
                    "confidence": analysis.confidence,
                    "reasoning": analysis.reasoning
                },
                "retrieval_count": len(documents)
            }

            if show_sources:
                result["sources"] = self.generator.format_sources(documents)
                result["documents"] = [
                    {
                        "content": doc.page_content[:200] + "...",
                        "metadata": doc.metadata
                    }
                    for doc in documents[:5]
                ]

            return result

        except Exception as e:
            logger.error(f"查询处理失败: {e}")
            return {
                "success": False,
                "error": str(e),
                "answer": f"抱歉，处理您的问题时出现错误：{str(e)}"
            }

    def query_provision(self, article_number: int) -> Dict[str, Any]:
        """
        查询特定法条

        Args:
            article_number: 法条编号

        Returns:
            法条信息
        """
        question = f"民法典第{article_number}条"
        return self.query(question)

    def search_similar_cases(
        self,
        description: str,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        搜索相似案例

        Args:
            description: 案情描述
            top_k: 返回数量

        Returns:
            相似案例列表
        """
        question = f"查找与以下情况相似的案例：{description}"
        return self.query(question, top_k=top_k)

    def get_stats(self) -> Dict[str, Any]:
        """获取系统统计信息"""
        stats = {
            "initialized": self.initialized,
            "config": {
                "milvus_host": self.config.milvus_host,
                "milvus_port": self.config.milvus_port,
                "neo4j_uri": self.config.neo4j_uri,
                "llm_model": self.config.llm_model
            }
        }

        if self.vector_index:
            stats["vector_index"] = self.vector_index.get_stats()

        if self.query_router:
            stats["routing"] = self.query_router.get_stats()

        return stats

    def close(self) -> None:
        """关闭系统连接"""
        if self.graph_retrieval:
            self.graph_retrieval.close()
        logger.info("系统已关闭")


def interactive_mode(system: LegalRAGSystem) -> None:
    """交互式问答模式"""
    print("\n" + "="*60)
    print("欢迎使用法律RAG问答系统")
    print("="*60)
    print("输入您的法律问题，输入 'quit' 或 'exit' 退出")
    print("输入 'stats' 查看系统统计")
    print("-"*60)

    while True:
        try:
            question = input("\n您的问题: ").strip()

            if not question:
                continue

            if question.lower() in ['quit', 'exit', 'q']:
                print("感谢使用，再见！")
                break

            if question.lower() == 'stats':
                stats = system.get_stats()
                print(json.dumps(stats, indent=2, ensure_ascii=False))
                continue

            # 处理查询
            print("\n正在处理您的问题...")
            result = system.query(question)

            if result["success"]:
                print("\n" + "="*60)
                print("【回答】")
                print(result["answer"])
                print("\n" + "-"*60)
                print("【检索信息】")
                print(f"查询类别: {result['analysis']['category']}")
                print(f"检索策略: {result['analysis']['strategy']}")
                print(f"检索结果数: {result['retrieval_count']}")
                if result.get("sources"):
                    print("\n【引用来源】")
                    print(result["sources"])
            else:
                print(f"\n处理失败: {result.get('error', '未知错误')}")

        except KeyboardInterrupt:
            print("\n\n已中断，再见！")
            break


def main() -> None:
    """主入口函数"""
    import argparse

    parser = argparse.ArgumentParser(description="法律RAG问答系统")
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="直接查询的问题"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="进入交互模式"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="显示系统统计"
    )
    parser.add_argument(
        "--graph", "-g",
        action="store_true",
        help="使用多Agent模式（LangGraph）"
    )

    args = parser.parse_args()

    # 如果指定了--graph参数，使用多Agent模式
    if args.graph:
        try:
            from main_graph import LegalRAGGraphApp

            print("启动多Agent模式...")
            app = LegalRAGGraphApp()

            if not app.initialize():
                print("多Agent系统初始化失败")
                sys.exit(1)

            try:
                if args.stats:
                    stats = app.get_stats()
                    print(json.dumps(stats, indent=2, ensure_ascii=False))

                elif args.query:
                    result = app.query(args.query)
                    print(result.get("answer", "无法生成回答"))
                    if result.get("sources"):
                        print("\n---\n引用来源:\n" + result["sources"])

                else:
                    # 交互模式
                    from main_graph import interactive_mode as graph_interactive
                    graph_interactive(app)

            finally:
                app.close()

        except ImportError as e:
            print(f"无法加载多Agent模块: {e}")
            print("请确保已安装langgraph: pip install langgraph>=0.2.0")
            sys.exit(1)

        return

    # 原有单模块模式
    system = LegalRAGSystem()

    if not system.initialize():
        print("系统初始化失败，请检查配置")
        sys.exit(1)

    try:
        if args.stats:
            stats = system.get_stats()
            print(json.dumps(stats, indent=2, ensure_ascii=False))

        elif args.query:
            result = system.query(args.query)
            if result["success"]:
                print(result["answer"])
                if result.get("sources"):
                    print("\n---\n引用来源:\n" + result["sources"])
            else:
                print(f"查询失败: {result.get('error')}")

        else:
            interactive_mode(system)

    finally:
        system.close()


if __name__ == "__main__":
    main()
