#!/bin/bash
# -*- coding: utf-8 -*-
# 法律RAG系统启动脚本
# 作者: Anthony
# 日期: 2026-01-15
# 功能: 一键启动 Milvus、Neo4j 和主程序

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 配置参数
MILVUS_CONTAINER_NAME="milvus-standalone"
NEO4J_CONTAINER_NAME="neo4j-legal"
NEO4J_PASSWORD="legal-rag-2025"
MILVUS_PORT=19530
NEO4J_BOLT_PORT=7688
NEO4J_HTTP_PORT=7475

# 打印带颜色的消息
info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 检查 Docker 是否运行
check_docker() {
    if ! docker info > /dev/null 2>&1; then
        error "Docker 未运行，请先启动 Docker Desktop"
        exit 1
    fi
    info "Docker 运行正常"
}

# 启动 Milvus
start_milvus() {
    info "检查 Milvus 状态..."
    
    if docker ps --format '{{.Names}}' | grep -q "^${MILVUS_CONTAINER_NAME}$"; then
        info "Milvus 已在运行"
    elif docker ps -a --format '{{.Names}}' | grep -q "^${MILVUS_CONTAINER_NAME}$"; then
        info "启动已存在的 Milvus 容器..."
        docker start ${MILVUS_CONTAINER_NAME}
    else
        info "创建并启动 Milvus 容器..."
        docker run -d --name ${MILVUS_CONTAINER_NAME} \
            -p ${MILVUS_PORT}:19530 \
            -p 9091:9091 \
            -v milvus_data:/var/lib/milvus \
            milvusdb/milvus:latest \
            milvus run standalone
    fi
    
    # 等待 Milvus 就绪
    info "等待 Milvus 就绪..."
    for i in {1..30}; do
        if curl -s http://localhost:9091/healthz > /dev/null 2>&1; then
            info "Milvus 启动成功 (localhost:${MILVUS_PORT})"
            return 0
        fi
        sleep 2
    done
    
    error "Milvus 启动超时"
    return 1
}

# 启动 Neo4j
start_neo4j() {
    info "检查 Neo4j 状态..."
    
    if docker ps --format '{{.Names}}' | grep -q "^${NEO4J_CONTAINER_NAME}$"; then
        info "Neo4j 已在运行"
    elif docker ps -a --format '{{.Names}}' | grep -q "^${NEO4J_CONTAINER_NAME}$"; then
        info "启动已存在的 Neo4j 容器..."
        docker start ${NEO4J_CONTAINER_NAME}
    else
        info "创建并启动 Neo4j 容器..."
        docker run -d --name ${NEO4J_CONTAINER_NAME} \
            -p ${NEO4J_BOLT_PORT}:7687 \
            -p ${NEO4J_HTTP_PORT}:7474 \
            -e NEO4J_AUTH=neo4j/${NEO4J_PASSWORD} \
            -v neo4j_legal_data:/data \
            neo4j:latest
    fi
    
    # 等待 Neo4j 就绪
    info "等待 Neo4j 就绪..."
    for i in {1..30}; do
        if curl -s http://localhost:${NEO4J_HTTP_PORT} > /dev/null 2>&1; then
            info "Neo4j 启动成功 (bolt://localhost:${NEO4J_BOLT_PORT})"
            return 0
        fi
        sleep 2
    done
    
    error "Neo4j 启动超时"
    return 1
}

# 检查 API 密钥
check_api_key() {
    if [ -n "$DASHSCOPE_API_KEY" ]; then
        info "已设置 DASHSCOPE_API_KEY 环境变量"
    elif [ -f "api_keys.json" ]; then
        info "已找到 api_keys.json 配置文件"
    else
        warn "未找到 API 密钥配置，LLM 功能可能不可用"
        warn "请设置环境变量: export DASHSCOPE_API_KEY='your-key'"
    fi
}

# 启动主程序
start_main() {
    info "启动法律RAG系统..."
    echo ""
    echo "=========================================="
    echo "       法律RAG问答系统"
    echo "=========================================="
    echo ""
    python main.py "$@"
}

# 停止所有服务
stop_services() {
    info "停止所有服务..."
    docker stop ${MILVUS_CONTAINER_NAME} ${NEO4J_CONTAINER_NAME} 2>/dev/null || true
    info "服务已停止"
}

# 显示帮助
show_help() {
    echo "法律RAG系统启动脚本"
    echo ""
    echo "用法: ./start.sh [选项]"
    echo ""
    echo "选项:"
    echo "  --services-only    仅启动 Milvus 和 Neo4j，不启动主程序"
    echo "  --stop             停止所有服务"
    echo "  --status           查看服务状态"
    echo "  --help             显示帮助信息"
    echo ""
    echo "示例:"
    echo "  ./start.sh                    # 启动所有服务和主程序"
    echo "  ./start.sh --services-only    # 仅启动数据库服务"
    echo "  ./start.sh --stop             # 停止所有服务"
}

# 显示服务状态
show_status() {
    echo ""
    echo "=== 服务状态 ==="
    echo ""
    
    if docker ps --format '{{.Names}}' | grep -q "^${MILVUS_CONTAINER_NAME}$"; then
        echo -e "Milvus:  ${GREEN}运行中${NC} (localhost:${MILVUS_PORT})"
    else
        echo -e "Milvus:  ${RED}未运行${NC}"
    fi
    
    if docker ps --format '{{.Names}}' | grep -q "^${NEO4J_CONTAINER_NAME}$"; then
        echo -e "Neo4j:   ${GREEN}运行中${NC} (bolt://localhost:${NEO4J_BOLT_PORT})"
    else
        echo -e "Neo4j:   ${RED}未运行${NC}"
    fi
    
    echo ""
}

# 主函数
main() {
    case "${1:-}" in
        --help|-h)
            show_help
            ;;
        --stop)
            stop_services
            ;;
        --status)
            show_status
            ;;
        --services-only)
            check_docker
            start_milvus
            start_neo4j
            show_status
            ;;
        *)
            check_docker
            start_milvus
            start_neo4j
            check_api_key
            echo ""
            start_main "$@"
            ;;
    esac
}

# 执行主函数
main "$@"
