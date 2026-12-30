#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Milvus法律知识向量索引模块
作者: Anthony
日期: 2025-12-29
功能: 构建法律案例和法条的向量索引
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class MilvusLegalIndexModule:
    """Milvus法律知识向量索引模块"""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 19530,
        collection_name: str = "legal_knowledge",
        dimension: int = 512,
        model_name: str = "BAAI/bge-small-zh-v1.5"
    ) -> None:
        """
        初始化Milvus索引模块

        Args:
            host: Milvus服务器地址
            port: Milvus服务器端口
            collection_name: 集合名称
            dimension: 向量维度
            model_name: 嵌入模型名称
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.dimension = dimension
        self.model_name = model_name

        self.client = None
        self.embeddings = None
        self.collection_created = False

        self._setup_client()
        self._setup_embeddings()

    def _setup_client(self) -> None:
        """初始化Milvus客户端"""
        try:
            self.client = MilvusClient(
                uri=f"http://{self.host}:{self.port}"
            )
            logger.info(f"已连接到Milvus服务器: {self.host}:{self.port}")

            # 测试连接
            collections = self.client.list_collections()
            logger.info(f"连接成功，当前集合: {collections}")

        except Exception as e:
            logger.error(f"连接Milvus失败: {e}")
            raise

    def _setup_embeddings(self) -> None:
        """初始化嵌入模型"""
        logger.info(f"正在初始化嵌入模型: {self.model_name}")

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        logger.info("嵌入模型初始化完成")

    def _create_collection_schema(self) -> CollectionSchema:
        """创建法律知识集合模式"""
        fields = [
            # 主键
            FieldSchema(name="id", dtype=DataType.VARCHAR, max_length=200, is_primary=True),
            # 向量
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=self.dimension),
            # 文本内容
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=20000),
            # 文档类型：case（案例）/ provision（法条）
            FieldSchema(name="doc_type", dtype=DataType.VARCHAR, max_length=50),
            # 节点ID（关联Neo4j）
            FieldSchema(name="node_id", dtype=DataType.VARCHAR, max_length=200),
            # 标题/名称
            FieldSchema(name="title", dtype=DataType.VARCHAR, max_length=500),
            # 案由/分类
            FieldSchema(name="category", dtype=DataType.VARCHAR, max_length=200),
            # 案例专用：案由
            FieldSchema(name="case_cause", dtype=DataType.VARCHAR, max_length=200),
            # 法条专用：法律名称
            FieldSchema(name="law_name", dtype=DataType.VARCHAR, max_length=200),
            # 法条专用：条款号
            FieldSchema(name="article_number", dtype=DataType.INT64),
            # 法条专用：分编
            FieldSchema(name="book", dtype=DataType.VARCHAR, max_length=100),
            # 关键词（JSON数组）
            FieldSchema(name="keywords", dtype=DataType.VARCHAR, max_length=500),
            # 分块信息
            FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=150),
            FieldSchema(name="chunk_index", dtype=DataType.INT64),
        ]

        schema = CollectionSchema(
            fields=fields,
            description="法律知识向量集合"
        )

        return schema

    def create_collection(self, force_recreate: bool = False) -> bool:
        """
        创建Milvus集合

        Args:
            force_recreate: 是否强制重新创建集合

        Returns:
            是否创建成功
        """
        try:
            if self.client.has_collection(self.collection_name):
                if force_recreate:
                    logger.info(f"删除已存在的集合: {self.collection_name}")
                    self.client.drop_collection(self.collection_name)
                else:
                    logger.info(f"集合 {self.collection_name} 已存在")
                    self.collection_created = True
                    return True

            schema = self._create_collection_schema()

            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                metric_type="COSINE",
                consistency_level="Strong"
            )

            logger.info(f"成功创建集合: {self.collection_name}")
            self.collection_created = True

            return True

        except Exception as e:
            logger.error(f"创建集合失败: {e}")
            return False

    def create_index(self) -> bool:
        """创建向量索引"""
        try:
            if not self.collection_created:
                raise ValueError("请先创建集合")

            index_params = self.client.prepare_index_params()

            index_params.add_index(
                field_name="vector",
                index_type="HNSW",
                metric_type="COSINE",
                params={
                    "M": 16,
                    "efConstruction": 200
                }
            )

            self.client.create_index(
                collection_name=self.collection_name,
                index_params=index_params
            )

            logger.info("向量索引创建成功")
            return True

        except Exception as e:
            logger.error(f"创建索引失败: {e}")
            return False

    def has_collection(self) -> bool:
        """检查集合是否存在"""
        return self.client.has_collection(self.collection_name)

    def load_collection(self) -> bool:
        """加载集合到内存"""
        try:
            self.client.load_collection(self.collection_name)
            logger.info(f"集合 {self.collection_name} 已加载")
            return True
        except Exception as e:
            logger.error(f"加载集合失败: {e}")
            return False

    # =========================================================================
    # 法条索引
    # =========================================================================

    def build_provision_index(self, provisions_path: str) -> bool:
        """
        构建法条向量索引

        Args:
            provisions_path: 法条JSON文件路径

        Returns:
            是否构建成功
        """
        logger.info("开始构建法条向量索引...")

        with open(provisions_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        articles = data.get('articles', [])
        logger.info(f"加载 {len(articles)} 条法条")

        # 准备数据
        records = []
        texts = []

        for article in articles:
            node_id = f"civil_code_{article['number']}"
            text = f"《民法典》第{article['number']}条：{article['content']}"
            texts.append(text)

            records.append({
                "id": f"prov_{node_id}",
                "text": text[:20000],
                "doc_type": "provision",
                "node_id": node_id,
                "title": f"民法典第{article['number']}条",
                "category": article.get('book', ''),
                "case_cause": "",
                "law_name": "中华人民共和国民法典",
                "article_number": article['number'],
                "book": article.get('book', ''),
                "keywords": "",
                "chunk_id": node_id,
                "chunk_index": 0,
            })

        # 批量生成向量
        logger.info("生成法条向量...")
        vectors = self.embeddings.embed_documents(texts)

        for i, vec in enumerate(vectors):
            records[i]["vector"] = vec

        # 插入数据
        logger.info("插入法条数据...")
        batch_size = 100
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            self.client.insert(
                collection_name=self.collection_name,
                data=batch
            )

        logger.info(f"已索引 {len(records)} 条法条")
        return True

    # =========================================================================
    # 案例索引
    # =========================================================================

    def build_case_index(
        self,
        cases_path: str,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ) -> bool:
        """
        构建案例向量索引

        Args:
            cases_path: 案例JSON文件路径
            chunk_size: 分块大小
            chunk_overlap: 分块重叠

        Returns:
            是否构建成功
        """
        logger.info("开始构建案例向量索引...")

        with open(cases_path, 'r', encoding='utf-8') as f:
            cases = json.load(f)

        logger.info(f"加载 {len(cases)} 个案例")

        # 文本分割器
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "；", " "]
        )

        records = []
        texts = []

        for case in cases:
            entry_no = case.get('entry_no', '')
            if not entry_no:
                continue

            # 构建完整文档
            full_doc = self._build_case_document(case)

            # 分块
            chunks = text_splitter.split_text(full_doc)

            for idx, chunk_text in enumerate(chunks):
                chunk_id = f"case_{entry_no}_{idx}"
                texts.append(chunk_text)

                records.append({
                    "id": chunk_id,
                    "text": chunk_text[:20000],
                    "doc_type": "case",
                    "node_id": entry_no.replace('-', '_'),
                    "title": case.get('title', ''),
                    "category": case.get('case_category', ''),
                    "case_cause": case.get('case_cause', ''),
                    "law_name": "",
                    "article_number": 0,
                    "book": "",
                    "keywords": json.dumps(case.get('keywords', []), ensure_ascii=False)[:500],
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                })

        # 批量生成向量
        logger.info(f"生成 {len(texts)} 个案例分块的向量...")
        vectors = self.embeddings.embed_documents(texts)

        for i, vec in enumerate(vectors):
            records[i]["vector"] = vec

        # 插入数据
        logger.info("插入案例数据...")
        batch_size = 100
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            self.client.insert(
                collection_name=self.collection_name,
                data=batch
            )

        logger.info(f"已索引 {len(records)} 个案例分块")
        return True

    def _build_case_document(self, case: Dict[str, Any]) -> str:
        """构建案例完整文档"""
        sections = []

        sections.append(f"# {case.get('title', '')}")
        sections.append(f"案号: {case.get('case_no', '')}")
        sections.append(f"案由: {case.get('case_category', '')} - {case.get('case_cause', '')}")

        if case.get('keywords'):
            sections.append(f"关键词: {', '.join(case.get('keywords', []))}")

        if case.get('judgment_summary'):
            sections.append(f"\n## 裁判要旨\n{case['judgment_summary']}")

        if case.get('case_facts'):
            sections.append(f"\n## 基本案情\n{case['case_facts']}")

        if case.get('judgment_reasoning'):
            sections.append(f"\n## 裁判理由\n{case['judgment_reasoning']}")

        if case.get('judgment_result'):
            sections.append(f"\n## 裁判结果\n{case['judgment_result']}")

        return '\n'.join(sections)

    # =========================================================================
    # 向量检索
    # =========================================================================

    def search(
        self,
        query: str,
        top_k: int = 10,
        doc_type: Optional[str] = None,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        向量检索

        Args:
            query: 查询文本
            top_k: 返回数量
            doc_type: 文档类型过滤（case/provision）
            filters: 其他过滤条件

        Returns:
            检索结果列表
        """
        # 1. 先尝试精确匹配法条编号
        exact_results = self._try_exact_article_match(query, top_k)
        if exact_results:
            logger.info(f"精确匹配到法条，返回{len(exact_results)}条结果")
            return exact_results

        # 2. 向量检索
        query_vector = self.embeddings.embed_query(query)

        # 构建过滤条件
        filter_expr = ""
        if doc_type:
            filter_expr = f'doc_type == "{doc_type}"'
        if filters:
            for key, value in filters.items():
                if filter_expr:
                    filter_expr += " and "
                if isinstance(value, str):
                    filter_expr += f'{key} == "{value}"'
                else:
                    filter_expr += f'{key} == {value}'

        # 执行检索
        results = self.client.search(
            collection_name=self.collection_name,
            data=[query_vector],
            limit=top_k,
            output_fields=["text", "doc_type", "node_id", "title", "category",
                           "case_cause", "law_name", "article_number", "book", "keywords"],
            filter=filter_expr if filter_expr else None
        )

        # 格式化结果
        formatted_results = []
        for hit in results[0]:
            formatted_results.append({
                "id": hit.get("id"),
                "score": hit.get("distance"),
                "text": hit.get("entity", {}).get("text", ""),
                "doc_type": hit.get("entity", {}).get("doc_type", ""),
                "node_id": hit.get("entity", {}).get("node_id", ""),
                "title": hit.get("entity", {}).get("title", ""),
                "category": hit.get("entity", {}).get("category", ""),
                "case_cause": hit.get("entity", {}).get("case_cause", ""),
                "law_name": hit.get("entity", {}).get("law_name", ""),
                "article_number": hit.get("entity", {}).get("article_number", 0),
                "book": hit.get("entity", {}).get("book", ""),
            })

        return formatted_results

    def _try_exact_article_match(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        尝试精确匹配法条编号

        当查询包含"第XXX条"时，先尝试精确匹配。

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            匹配结果列表，如果没有精确匹配则返回空列表
        """
        import re

        # 匹配"第XXX条"模式
        article_patterns = [
            r'第(\d+)条',           # 第188条
            r'民法典第(\d+)条',      # 民法典第188条
            r'(\d+)条',             # 188条
        ]

        article_numbers = []
        for pattern in article_patterns:
            matches = re.findall(pattern, query)
            article_numbers.extend([int(m) for m in matches])

        if not article_numbers:
            return []

        # 去重
        article_numbers = list(set(article_numbers))

        # 尝试精确查询
        results = []
        for article_num in article_numbers[:3]:  # 最多查询3个编号
            try:
                from pymilvus import Collection
                collection = Collection(self.collection_name)
                collection.load()

                # 精确查询
                query_results = collection.query(
                    expr=f'article_number == {article_num} && doc_type == "provision"',
                    output_fields=["text", "doc_type", "node_id", "title", "category",
                                   "case_cause", "law_name", "article_number", "book"],
                    limit=top_k
                )

                for r in query_results:
                    results.append({
                        "id": r.get("node_id", str(article_num)),
                        "score": 1.0,  # 精确匹配给最高分
                        "text": r.get("text", ""),
                        "doc_type": r.get("doc_type", "provision"),
                        "node_id": r.get("node_id", ""),
                        "title": r.get("title", ""),
                        "category": r.get("category", ""),
                        "case_cause": r.get("case_cause", ""),
                        "law_name": r.get("law_name", "民法典"),
                        "article_number": r.get("article_number", article_num),
                        "book": r.get("book", ""),
                    })

            except Exception as e:
                logger.warning(f"精确匹配第{article_num}条失败: {e}")
                continue

        return results

    def search_provisions(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索法条"""
        return self.search(query, top_k=top_k, doc_type="provision")

    def search_cases(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """检索案例"""
        return self.search(query, top_k=top_k, doc_type="case")

    # =========================================================================
    # 统计
    # =========================================================================

    def get_stats(self) -> Dict[str, Any]:
        """获取索引统计信息"""
        try:
            stats = self.client.get_collection_stats(self.collection_name)
            return {
                "collection_name": self.collection_name,
                "row_count": stats.get("row_count", 0),
            }
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            return {}


def main() -> None:
    """测试入口"""
    base_dir = Path("/Users/anthony/Desktop/my/Cook_RAG/legal-rag-project")
    provisions_path = base_dir / "data/laws/民法典_法条.json"
    cases_path = base_dir / "data/processed/processed_cases.json"

    # 创建索引模块
    index_module = MilvusLegalIndexModule(
        collection_name="legal_knowledge",
        dimension=512
    )

    # 创建集合
    print("创建集合...")
    index_module.create_collection(force_recreate=True)

    # 创建索引
    print("创建索引...")
    index_module.create_index()

    # 构建法条索引
    print("构建法条索引...")
    index_module.build_provision_index(str(provisions_path))

    # 构建案例索引
    print("构建案例索引...")
    index_module.build_case_index(str(cases_path))

    # 加载集合
    index_module.load_collection()

    # 测试检索
    print("\n测试检索:")
    results = index_module.search("监护权纠纷", top_k=3)
    for r in results:
        print(f"  [{r['doc_type']}] {r['title'][:50]}... (score: {r['score']:.4f})")

    print("\n统计信息:")
    stats = index_module.get_stats()
    print(f"  总记录数: {stats.get('row_count', 0)}")


if __name__ == "__main__":
    main()
