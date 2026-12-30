#!/bin/bash

# 法律RAG智能助手 - 前端启动脚本

echo "======================================"
echo "   法律RAG智能助手 - Streamlit前端"
echo "======================================"
echo ""

# 检查是否安装了streamlit
if ! command -v streamlit &> /dev/null; then
    echo "正在安装依赖..."
    pip install streamlit streamlit-mermaid
fi

# 启动应用
echo "正在启动前端..."
echo ""
echo "访问地址: http://localhost:8501"
echo ""

cd "$(dirname "$0")/frontend"
streamlit run app.py
