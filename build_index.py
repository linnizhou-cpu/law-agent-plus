#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
索引构建脚本
作者: Anthony
日期: 2025-12-29
功能: 构建Milvus向量索引和Neo4j图索引
"""

import argparse
import logging
import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from config import LegalRAGConfig
from rag_modules import MilvusLegalIndexModule
from graph_builder.neo4j_importer import Neo4jLegalGraphBuilder

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def build_milvus_index(config: LegalRAGConfig, force: bool = False) -> bool:
    """
    构建Milvus向量索引

    Args:
        config: 系统配置
        force: 是否强制重建

    Returns:
        是否构建成功
    """
    logger.info("开始构建Milvus向量索引...")

    try:
        # 创建索引模块
        index_module = MilvusLegalIndexModule(
            host=config.milvus_host,
            port=config.milvus_port,
            collection_name=config.milvus_collection_name,
            dimension=config.milvus_dimension,
            model_name=config.embedding_model
        )

        # 创建集合
        logger.info("创建Milvus集合...")
        if not index_module.create_collection(force_recreate=force):
            logger.error("创建集合失败")
            return False

        # 创建索引
        logger.info("创建向量索引...")
        if not index_module.create_index():
            logger.error("创建索引失败")
            return False

        # 构建法条索引
        provisions_path = project_root / "data/laws/民法典_法条.json"
        if provisions_path.exists():
            logger.info(f"构建法条索引: {provisions_path}")
            index_module.build_provision_index(str(provisions_path))
        else:
            logger.warning(f"法条文件不存在: {provisions_path}")

        # 构建案例索引
        cases_path = project_root / "data/processed/processed_cases.json"
        if cases_path.exists():
            logger.info(f"构建案例索引: {cases_path}")
            index_module.build_case_index(
                str(cases_path),
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap
            )
        else:
            logger.warning(f"案例文件不存在: {cases_path}")

        # 加载集合
        index_module.load_collection()

        # 显示统计
        stats = index_module.get_stats()
        logger.info(f"索引构建完成: {stats}")

        return True

    except Exception as e:
        logger.error(f"构建Milvus索引失败: {e}")
        return False


def build_neo4j_index(config: LegalRAGConfig, force: bool = False) -> bool:
    """
    构建Neo4j图索引

    Args:
        config: 系统配置
        force: 是否强制重建

    Returns:
        是否构建成功
    """
    logger.info("开始构建Neo4j图索引...")

    try:
        # 创建导入器
        builder = Neo4jLegalGraphBuilder(
            uri=config.neo4j_uri,
            user=config.neo4j_user,
            password=config.neo4j_password
        )

        if not builder.connect():
            logger.error("连接Neo4j失败")
            return False

        # 清理数据（如果强制重建）
        if force:
            logger.info("清理现有数据...")
            builder.clear_database()

        # 创建约束和索引
        logger.info("创建约束和索引...")
        builder.create_constraints_and_indexes()

        # 导入法律节点
        logger.info("导入法律节点...")
        builder.import_law_node()

        # 导入法条
        provisions_path = project_root / "data/laws/民法典_法条.json"
        if provisions_path.exists():
            logger.info(f"导入法条: {provisions_path}")
            builder.import_provisions(str(provisions_path))
        else:
            logger.warning(f"法条文件不存在: {provisions_path}")

        # 导入案例
        cases_path = project_root / "data/processed/processed_cases.json"
        if cases_path.exists():
            logger.info(f"导入案例: {cases_path}")
            builder.import_cases(str(cases_path))
            
            # 创建关系
            logger.info("创建案例-法条关系...")
            builder.create_case_relationships(str(cases_path))
        else:
            logger.warning(f"案例文件不存在: {cases_path}")

        # 创建相似案例关系
        logger.info("创建相似案例关系...")
        builder.create_similar_case_relationships()

        # 验证多跳路径
        builder.verify_multi_hop_paths()

        logger.info("图索引构建完成")
        builder.close()
        return True

    except Exception as e:
        logger.error(f"构建Neo4j索引失败: {e}")
        return False


def main() -> None:
    """主入口"""
    parser = argparse.ArgumentParser(description="构建法律RAG索引")
    parser.add_argument(
        "--milvus",
        action="store_true",
        help="构建Milvus向量索引"
    )
    parser.add_argument(
        "--neo4j",
        action="store_true",
        help="构建Neo4j图索引"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="构建所有索引"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="强制重建（删除现有数据）"
    )

    args = parser.parse_args()

    # 如果没有指定任何选项，默认构建所有
    if not args.milvus and not args.neo4j and not args.all:
        args.all = True

    config = LegalRAGConfig()

    success = True

    if args.all or args.milvus:
        if not build_milvus_index(config, args.force):
            success = False

    if args.all or args.neo4j:
        if not build_neo4j_index(config, args.force):
            success = False

    if success:
        logger.info("所有索引构建完成！")
    else:
        logger.error("部分索引构建失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
