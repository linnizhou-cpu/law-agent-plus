"""
Naive RAG 基线系统

简单的纯向量检索 + LLM 生成系统，用于与完整的 Legal RAG 系统进行对比评测。
特点：
1. 仅使用向量检索，无知识图谱
2. 无意图路由，所有查询使用相同策略
3. 无多跳推理能力
4. 简单的 Prompt 模板

Author: Legal RAG Team
Date: 2025-01-05
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from pymilvus import MilvusClient
from sentence_transformers import SentenceTransformer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class NaiveRAGConfig:
    """Naive RAG 配置"""
    # Milvus 配置
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    collection_name: str = "legal_provisions"
    
    # 嵌入模型配置
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dim: int = 512
    
    # LLM 配置
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen-plus"
    
    # 检索配置
    top_k: int = 5
    
    # 简单 Prompt 模板
    prompt_template: str = """基于以下参考内容回答用户问题。

参考内容：
{context}

用户问题：{question}

请直接回答问题："""


@dataclass
class NaiveRAGResult:
    """Naive RAG 查询结果"""
    query: str
    answer: str
    retrieved_docs: list = field(default_factory=list)
    retrieval_time_ms: float = 0.0
    generation_time_ms: float = 0.0
    total_time_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class NaiveRAG:
    """
    Naive RAG 基线系统
    
    仅使用向量检索 + LLM 生成的简单 RAG 系统，
    用于与完整的 Legal RAG 系统进行对比评测。
    """
    
    def __init__(self, config: NaiveRAGConfig) -> None:
        """
        初始化 Naive RAG 系统
        
        Args:
            config: 系统配置
        """
        self.config = config
        self.milvus_client: MilvusClient | None = None
        self.embedding_model: SentenceTransformer | None = None
        self.llm_client: OpenAI | None = None
        self._initialized = False
    
    def initialize(self) -> bool:
        """
        初始化系统组件
        
        Returns:
            bool: 是否初始化成功
        """
        try:
            logger.info("正在初始化 Naive RAG 基线系统...")
            
            # 初始化 Milvus 客户端
            milvus_uri = f"http://{self.config.milvus_host}:{self.config.milvus_port}"
            self.milvus_client = MilvusClient(uri=milvus_uri)
            logger.info(f"Milvus 连接成功: {milvus_uri}")
            
            # 初始化嵌入模型
            self.embedding_model = SentenceTransformer(self.config.embedding_model)
            logger.info(f"嵌入模型加载成功: {self.config.embedding_model}")
            
            # 初始化 LLM 客户端
            self.llm_client = OpenAI(
                base_url=self.config.llm_base_url,
                api_key=self.config.llm_api_key
            )
            logger.info("LLM 客户端初始化成功")
            
            self._initialized = True
            logger.info("Naive RAG 基线系统初始化完成")
            return True
            
        except Exception as e:
            logger.error(f"初始化失败: {e}")
            return False
    
    def _embed_query(self, query: str) -> list[float]:
        """
        对查询文本进行向量编码
        
        Args:
            query: 查询文本
            
        Returns:
            list[float]: 查询向量
        """
        if self.embedding_model is None:
            raise RuntimeError("嵌入模型未初始化")
        
        embedding = self.embedding_model.encode(query, normalize_embeddings=True)
        return embedding.tolist()
    
    def _retrieve(self, query: str) -> tuple[list[dict[str, Any]], float]:
        """
        向量检索
        
        Args:
            query: 查询文本
            
        Returns:
            tuple: (检索结果列表, 检索耗时ms)
        """
        if self.milvus_client is None:
            raise RuntimeError("Milvus 客户端未初始化")
        
        start_time = time.time()
        
        # 生成查询向量
        query_vector = self._embed_query(query)
        
        # 执行向量检索
        results = self.milvus_client.search(
            collection_name=self.config.collection_name,
            data=[query_vector],
            limit=self.config.top_k,
            output_fields=["text", "doc_type", "title", "category"]
        )
        
        retrieval_time = (time.time() - start_time) * 1000
        
        # 处理结果
        retrieved_docs = []
        if results and len(results) > 0:
            for hit in results[0]:
                doc = {
                    "id": hit.get("id"),
                    "score": hit.get("distance", 0),
                    "text": hit.get("entity", {}).get("text", ""),
                    "title": hit.get("entity", {}).get("title", ""),
                    "doc_type": hit.get("entity", {}).get("doc_type", ""),
                    "category": hit.get("entity", {}).get("category", "")
                }
                retrieved_docs.append(doc)
        
        return retrieved_docs, retrieval_time
    
    def _build_context(self, docs: list[dict[str, Any]]) -> str:
        """
        构建上下文字符串
        
        Args:
            docs: 检索到的文档列表
            
        Returns:
            str: 拼接的上下文
        """
        context_parts = []
        for i, doc in enumerate(docs, 1):
            title = doc.get("title", "")
            text = doc.get("text", "")
            if title:
                context_parts.append(f"[{i}] {title}：{text}")
            else:
                context_parts.append(f"[{i}] {text}")
        
        return "\n\n".join(context_parts)
    
    def _generate(
        self, 
        query: str, 
        context: str
    ) -> tuple[str, float, dict[str, int]]:
        """
        调用 LLM 生成回答
        
        Args:
            query: 用户问题
            context: 检索上下文
            
        Returns:
            tuple: (回答文本, 生成耗时ms, token统计)
        """
        if self.llm_client is None:
            raise RuntimeError("LLM 客户端未初始化")
        
        start_time = time.time()
        
        # 构建 Prompt
        prompt = self.config.prompt_template.format(
            context=context,
            question=query
        )
        
        # 调用 LLM
        response = self.llm_client.chat.completions.create(
            model=self.config.llm_model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=1024
        )
        
        generation_time = (time.time() - start_time) * 1000
        
        # 提取回答和 token 统计
        answer = response.choices[0].message.content or ""
        token_stats = {
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,
            "output_tokens": response.usage.completion_tokens if response.usage else 0,
            "total_tokens": response.usage.total_tokens if response.usage else 0
        }
        
        return answer, generation_time, token_stats
    
    def query(self, question: str) -> NaiveRAGResult:
        """
        执行查询
        
        Args:
            question: 用户问题
            
        Returns:
            NaiveRAGResult: 查询结果
        """
        if not self._initialized:
            raise RuntimeError("系统未初始化，请先调用 initialize()")
        
        total_start = time.time()
        
        # Step 1: 向量检索
        retrieved_docs, retrieval_time = self._retrieve(question)
        
        # Step 2: 构建上下文
        context = self._build_context(retrieved_docs)
        
        # Step 3: 生成回答
        if context:
            answer, generation_time, token_stats = self._generate(question, context)
        else:
            answer = "抱歉，未找到相关内容。"
            generation_time = 0.0
            token_stats = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        
        total_time = (time.time() - total_start) * 1000
        
        return NaiveRAGResult(
            query=question,
            answer=answer,
            retrieved_docs=retrieved_docs,
            retrieval_time_ms=retrieval_time,
            generation_time_ms=generation_time,
            total_time_ms=total_time,
            input_tokens=token_stats["input_tokens"],
            output_tokens=token_stats["output_tokens"],
            total_tokens=token_stats["total_tokens"]
        )
    
    def get_stats(self) -> dict[str, Any]:
        """
        获取系统状态统计
        
        Returns:
            dict: 系统状态信息
        """
        stats = {
            "system": "Naive RAG Baseline",
            "initialized": self._initialized,
            "config": {
                "milvus_host": self.config.milvus_host,
                "milvus_port": self.config.milvus_port,
                "collection_name": self.config.collection_name,
                "embedding_model": self.config.embedding_model,
                "llm_model": self.config.llm_model,
                "top_k": self.config.top_k
            }
        }
        
        # 检查 Milvus 集合状态
        if self.milvus_client and self._initialized:
            try:
                collection_stats = self.milvus_client.get_collection_stats(
                    self.config.collection_name
                )
                stats["collection"] = {
                    "name": self.config.collection_name,
                    "row_count": collection_stats.get("row_count", 0)
                }
            except Exception as e:
                stats["collection_error"] = str(e)
        
        return stats
    
    def close(self) -> None:
        """关闭系统资源"""
        if self.milvus_client:
            self.milvus_client.close()
            self.milvus_client = None
        
        self.embedding_model = None
        self.llm_client = None
        self._initialized = False
        logger.info("Naive RAG 系统已关闭")


def create_naive_rag_from_legal_config() -> NaiveRAG:
    """
    从 Legal RAG 项目配置创建 Naive RAG 实例
    
    Returns:
        NaiveRAG: 配置好的 Naive RAG 实例
    """
    import sys
    from pathlib import Path
    
    # 添加项目路径
    project_root = Path(__file__).parent.parent.parent
    sys.path.insert(0, str(project_root))
    
    from config import LegalRAGConfig
    
    # 读取项目配置
    legal_config = LegalRAGConfig()
    
    # 转换为 Naive RAG 配置
    naive_config = NaiveRAGConfig(
        milvus_host=legal_config.milvus_host,
        milvus_port=legal_config.milvus_port,
        collection_name=legal_config.provision_collection,
        embedding_model=legal_config.embedding_model,
        embedding_dim=legal_config.embedding_dim,
        llm_base_url=legal_config.llm_base_url,
        llm_api_key=legal_config.llm_api_key,
        llm_model=legal_config.llm_model,
        top_k=legal_config.top_k
    )
    
    return NaiveRAG(naive_config)


if __name__ == "__main__":
    # 测试 Naive RAG 系统
    naive_rag = create_naive_rag_from_legal_config()
    
    if naive_rag.initialize():
        print("\n系统状态:")
        print(naive_rag.get_stats())
        
        # 测试查询
        test_questions = [
            "民法典第1032条规定了什么？",
            "隐私权受到侵犯怎么办？",
            "有关于租赁合同纠纷的案例吗？"
        ]
        
        for q in test_questions:
            print(f"\n问题: {q}")
            result = naive_rag.query(q)
            print(f"回答: {result.answer[:200]}...")
            print(f"检索耗时: {result.retrieval_time_ms:.2f}ms")
            print(f"生成耗时: {result.generation_time_ms:.2f}ms")
            print(f"总耗时: {result.total_time_ms:.2f}ms")
            print(f"Token 消耗: {result.total_tokens}")
        
        naive_rag.close()
    else:
        print("系统初始化失败")
