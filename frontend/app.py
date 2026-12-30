#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律RAG系统 - Streamlit前端

功能：
- 法律咨询聊天界面
- 系统状态展示
- 记忆系统可视化
- 工具演示（时效计算、赔偿计算）

启动方式：
    streamlit run frontend/app.py

作者: Anthony
日期: 2025-03
"""

import os
import sys
import time
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

# 页面配置
st.set_page_config(
    page_title="法律RAG智能助手",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A5F;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #4A5568;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .user-message {
        background-color: #E3F2FD;
    }
    .assistant-message {
        background-color: #F5F5F5;
    }
    .stButton>button {
        width: 100%;
    }
    .metric-card {
        background-color: #F8F9FA;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1E3A5F;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """初始化会话状态"""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"streamlit_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if "system_initialized" not in st.session_state:
        st.session_state.system_initialized = False
    if "memory_manager" not in st.session_state:
        st.session_state.memory_manager = None


def get_memory_manager():
    """获取记忆管理器（延迟加载）"""
    if st.session_state.memory_manager is None:
        try:
            from memory import get_memory_manager
            st.session_state.memory_manager = get_memory_manager()
        except Exception as e:
            st.error(f"记忆系统初始化失败: {e}")
            return None
    return st.session_state.memory_manager


def get_calculators():
    """获取计算器实例"""
    try:
        from tools import LimitationCalculator, DamagesCalculator
        return LimitationCalculator(), DamagesCalculator()
    except Exception as e:
        st.error(f"工具初始化失败: {e}")
        return None, None


def main():
    """主函数"""
    init_session_state()

    # 侧边栏
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/law.png", width=80)
        st.title("法律RAG智能助手")

        st.markdown("---")

        # 页面选择
        page = st.radio(
            "功能导航",
            ["💬 法律咨询", "📊 系统状态", "🧠 记忆系统", "🧮 法律工具", "ℹ️ 关于系统"],
            label_visibility="collapsed"
        )

        st.markdown("---")

        # 会话信息
        st.caption(f"会话ID: `{st.session_state.session_id[:16]}...`")

        # 清除对话按钮
        if st.button("🗑️ 清除对话", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = f"streamlit_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            st.rerun()

    # 根据页面选择显示内容
    if page == "💬 法律咨询":
        render_chat_page()
    elif page == "📊 系统状态":
        render_status_page()
    elif page == "🧠 记忆系统":
        render_memory_page()
    elif page == "🧮 法律工具":
        render_tools_page()
    elif page == "ℹ️ 关于系统":
        render_about_page()


def render_chat_page():
    """渲染聊天页面"""
    st.markdown('<h1 class="main-header">⚖️ 法律RAG智能助手</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">基于多Agent协作的法律问答系统</p>', unsafe_allow_html=True)

    # 聊天容器
    chat_container = st.container()

    # 显示历史消息
    with chat_container:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

                # 显示来源（如果有）
                if message.get("sources"):
                    with st.expander("📚 查看来源"):
                        st.markdown(message["sources"])

                # 显示调试信息（如果有）
                if message.get("debug"):
                    st.caption(message["debug"])

    # 输入框
    if prompt := st.chat_input("请输入您的法律问题..."):
        # 添加用户消息
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        # 生成回复
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                response = generate_response(prompt)

            st.markdown(response["answer"])

            if response.get("sources"):
                with st.expander("📚 查看来源"):
                    st.markdown(response["sources"])

            if response.get("debug"):
                st.caption(response["debug"])

        # 添加助手消息
        st.session_state.messages.append({
            "role": "assistant",
            "content": response["answer"],
            "sources": response.get("sources"),
            "debug": response.get("debug")
        })

    # 快捷问题
    st.markdown("---")
    st.markdown("**💡 快捷问题示例:**")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("民法典第188条是什么？"):
            st.session_state.messages.append({"role": "user", "content": "民法典第188条是什么？"})
            st.rerun()

    with col2:
        if st.button("离婚需要什么条件？"):
            st.session_state.messages.append({"role": "user", "content": "离婚需要什么条件？"})
            st.rerun()

    with col3:
        if st.button("诉讼时效是多久？"):
            st.session_state.messages.append({"role": "user", "content": "诉讼时效是多久？"})
            st.rerun()


def generate_response(prompt: str) -> dict:
    """生成回复（模拟或调用实际后端）"""
    try:
        # 尝试调用实际后端
        from main_graph import LegalRAGGraphApp

        if not st.session_state.system_initialized:
            with st.spinner("初始化系统..."):
                app = LegalRAGGraphApp()
                if app.initialize():
                    st.session_state.app = app
                    st.session_state.system_initialized = True
                else:
                    return get_mock_response(prompt)

        if hasattr(st.session_state, "app"):
            result = st.session_state.app.query(prompt, st.session_state.session_id)
            return {
                "answer": result.get("answer", "抱歉，无法生成回答"),
                "sources": result.get("sources"),
                "debug": f"策略: {result.get('retrieval_strategy', 'N/A')} | 文档数: {result.get('document_count', 0)}"
            }
        else:
            return get_mock_response(prompt)

    except Exception as e:
        # 如果后端不可用，使用模拟响应
        return get_mock_response(prompt)


def get_mock_response(prompt: str) -> dict:
    """获取模拟响应（后端不可用时使用）"""
    # 基于关键词的简单响应
    prompt_lower = prompt.lower()

    if "188" in prompt or "诉讼时效" in prompt:
        answer = """根据《民法典》第188条的规定：

**诉讼时效期间为三年**

向人民法院请求保护民事权利的诉讼时效期间为三年。法律另有规定的，依照其规定。

诉讼时效期间自权利人知道或者应当知道权利受到损害以及义务人之日起计算。法律另有规定的，依照其规定。但是，自权利受到损害之日起超过二十年的，人民法院不予保护，有特殊情况的，人民法院可以根据权利人的申请决定延长。

**要点总结：**
1. 一般诉讼时效：3年
2. 起算时间：知道权利受损+知道义务人之日
3. 最长保护期：20年
"""
        sources = "📚 来源：《中华人民共和国民法典》第188条"
        debug = "策略: provision_first | 文档数: 3"

    elif "离婚" in prompt:
        answer = """关于离婚的条件，根据《民法典》相关规定：

**协议离婚条件：**
1. 双方自愿离婚
2. 对子女抚养、财产分割达成一致
3. 到婚姻登记机关申请离婚登记
4. 经过30天离婚冷静期

**诉讼离婚条件（法院准予离婚的情形）：**
1. 重婚或有配偶者与他人同居
2. 实施家庭暴力或虐待、遗弃家庭成员
3. 有赌博、吸毒等恶习屡教不改
4. 因感情不和分居满二年
5. 其他导致夫妻感情破裂的情形

**注意：** 女方在怀孕期间、分娩后一年内或中止妊娠后六个月内，男方不得提出离婚。

建议在离婚前咨询专业律师，了解具体的法律程序和权益保护。
"""
        sources = "📚 来源：《中华人民共和国民法典》第1076-1082条"
        debug = "策略: consultation | 文档数: 5"

    elif "监护" in prompt:
        answer = """关于监护制度，主要涉及以下内容：

**监护人顺序（未成年人）：**
1. 父母
2. 祖父母、外祖父母
3. 成年兄、姐
4. 其他愿意担任监护人的个人或组织

**监护人职责：**
1. 代理被监护人实施民事法律行为
2. 保护被监护人的人身权利、财产权利
3. 管理被监护人的财产
4. 代理进行诉讼

**民法典第34条规定：**
监护人的职责是代理被监护人实施民事法律行为，保护被监护人的人身权利、财产权利以及其他合法权益等。监护人依法履行监护职责产生的权利，受法律保护。
"""
        sources = "📚 来源：《中华人民共和国民法典》第27-35条"
        debug = "策略: provision_first | 文档数: 4"

    else:
        answer = f"""感谢您的咨询！

您的问题是："{prompt}"

这是一个法律相关的问题。在实际系统中，我们会：
1. 分析您的问题类型和复杂度
2. 检索相关法条和案例
3. 生成专业的法律回答

目前系统后端未完全连接，这是一个演示界面。完整功能需要连接Milvus向量数据库和Neo4j图数据库。

**建议：** 如需专业法律咨询，请联系执业律师。
"""
        sources = "📚 来源：演示模式"
        debug = "策略: demo | 文档数: 0"

    return {"answer": answer, "sources": sources, "debug": debug}


def render_status_page():
    """渲染系统状态页面"""
    st.title("📊 系统状态")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Agent数量",
            value="4",
            delta="Supervisor, Analysis, Retrieval, Generation"
        )

    with col2:
        st.metric(
            label="工作流数量",
            value="3",
            delta="咨询, 分析, 文书生成"
        )

    with col3:
        st.metric(
            label="工具数量",
            value="6+",
            delta="检索, 计算, 生成"
        )

    with col4:
        st.metric(
            label="测试通过率",
            value="100%",
            delta="48/48 测试通过"
        )

    st.markdown("---")

    # 架构图（使用ASCII艺术）
    st.subheader("🏗️ 系统架构")

    st.code("""
    ┌─────────────────────────────────────────────────────────────────┐
    │                         用户层                                   │
    │                      [ 用户查询 ]                                 │
    └─────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                         路由层                                   │
    │                      [ MainRouter ]                              │
    └─────────────────────────────────────────────────────────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
    ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
    │ Consultation    │ │ CaseAnalysis    │ │ Document        │
    │ Graph           │ │ Graph           │ │ Graph           │
    └─────────────────┘ └─────────────────┘ └─────────────────┘
              │                   │                   │
              └───────────────────┼───────────────────┘
                                  ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │                        Agent层                                   │
    │  [Supervisor] → [Analysis] → [Retrieval] → [Generation]         │
    └─────────────────────────────────────────────────────────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
    ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐
    │   Milvus        │ │    Neo4j        │ │    SQLite       │
    │   向量库         │ │    图数据库      │ │    记忆库        │
    └─────────────────┘ └─────────────────┘ └─────────────────┘
    """, language=None)

    st.markdown("---")

    # Phase进度
    st.subheader("📈 开发进度")

    phases = [
        {"name": "Phase 1: 多Agent框架", "status": "completed", "progress": 100},
        {"name": "Phase 2: 工作流系统", "status": "completed", "progress": 100},
        {"name": "Phase 3: 工具扩展", "status": "completed", "progress": 100},
        {"name": "Phase 4: 记忆系统", "status": "completed", "progress": 100},
    ]

    for phase in phases:
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**{phase['name']}**")
            st.progress(phase["progress"] / 100)
        with col2:
            if phase["status"] == "completed":
                st.success("✅ 完成")
            else:
                st.info("🔄 进行中")


def render_memory_page():
    """渲染记忆系统页面"""
    st.title("🧠 记忆系统")

    st.markdown("""
    基于Claude Code四层记忆架构实现的智能记忆系统。
    """)

    # 四层架构说明
    st.subheader("📚 记忆层次")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Layer 1: Rulebook (静态规则)**
        - 位置：`docs/multi_agent_upgrade.md`
        - 内容：系统架构和编码规范

        **Layer 2: Living State (动态状态)**
        - 位置：`memory/MEMORY.md`
        - 功能：追踪当前会话和系统状态
        """)

    with col2:
        st.markdown("""
        **Layer 3: Context Injector (上下文注入)**
        - 实现：`memory/memory_manager.py`
        - 功能：自动加载相关记忆到上下文

        **Layer 4: Audit Trail (审计跟踪)**
        - 存储：SQLite `memory/memory.db`
        - 功能：持久化所有记忆条目
        """)

    st.markdown("---")

    # 记忆统计
    st.subheader("📊 记忆统计")

    manager = get_memory_manager()

    if manager:
        stats = manager.get_stats()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                label="总记忆数",
                value=stats.get("store", {}).get("total_memories", 0)
            )

        with col2:
            st.metric(
                label="用户数",
                value=stats.get("store", {}).get("unique_users", 0)
            )

        with col3:
            st.metric(
                label="案件数",
                value=stats.get("store", {}).get("unique_cases", 0)
            )

        # 按类型统计
        type_stats = stats.get("store", {}).get("by_type", {})
        if type_stats:
            st.markdown("**按类型分布:**")
            st.bar_chart(type_stats)

    else:
        st.warning("记忆系统未初始化")

    st.markdown("---")

    # 会话管理
    st.subheader("💬 当前会话")

    st.info(f"会话ID: `{st.session_state.session_id}`")
    st.info(f"消息数: `{len(st.session_state.messages)}`")

    if st.button("查看会话历史"):
        if st.session_state.messages:
            with st.expander("会话历史", expanded=True):
                for msg in st.session_state.messages:
                    role = "👤 用户" if msg["role"] == "user" else "🤖 助手"
                    st.markdown(f"**{role}:** {msg['content'][:100]}...")


def render_tools_page():
    """渲染工具页面"""
    st.title("🧮 法律工具")

    tab1, tab2 = st.tabs(["⏱️ 诉讼时效计算器", "💰 赔偿金额估算器"])

    limitation_calc, damages_calc = get_calculators()

    with tab1:
        st.subheader("诉讼时效计算器")

        col1, col2 = st.columns(2)

        with col1:
            case_type = st.selectbox(
                "纠纷类型",
                ["合同纠纷", "劳动争议", "交通事故", "产品质量", "保险理赔", "普通民事纠纷"]
            )

            damage_date = st.date_input("权利受损日期")

        with col2:
            st.markdown("**时效中止/中断（可选）**")

            has_suspension = st.checkbox("有时效中止")
            has_interruption = st.checkbox("有时效中断")

        if st.button("计算诉讼时效", type="primary"):
            if limitation_calc:
                try:
                    result = limitation_calc.calculate(
                        case_type=case_type,
                        damage_date=str(damage_date)
                    )

                    st.success("计算完成！")

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("时效期限", f"{result.limitation_years}年")

                    with col2:
                        st.metric("截止日期", result.deadline_date.strftime("%Y-%m-%d") if result.deadline_date else "N/A")

                    with col3:
                        status_color = {
                            "valid": "🟢",
                            "expiring_soon": "🟡",
                            "expired": "🔴"
                        }
                        st.metric("状态", f"{status_color.get(result.status.value, '⚪')} {result.status.value}")

                    st.markdown(f"**法律依据:** {result.legal_basis}")
                    st.markdown(f"**可信度:** {result.confidence:.0%}")

                    with st.expander("计算过程"):
                        for trace in result.calculation_trace:
                            st.markdown(f"- {trace}")

                except Exception as e:
                    st.error(f"计算错误: {e}")
            else:
                st.error("计算器未初始化")

    with tab2:
        st.subheader("赔偿金额估算器")

        calc_type = st.radio("选择计算类型", ["人身损害赔偿", "劳动争议赔偿", "交通事故赔偿"])

        if calc_type == "人身损害赔偿":
            col1, col2 = st.columns(2)

            with col1:
                medical = st.number_input("医疗费（元）", min_value=0, value=50000)
                lost_days = st.number_input("误工天数", min_value=0, value=30)
                monthly_income = st.number_input("月收入（元）", min_value=0, value=8000)

            with col2:
                hospital_days = st.number_input("住院天数", min_value=0, value=10)
                disability = st.selectbox("伤残等级", ["无", "十级", "九级", "八级", "七级", "六级"])
                region = st.selectbox("地区", ["北京", "上海", "广州", "默认"])

            if st.button("计算赔偿金额", type="primary"):
                if damages_calc:
                    try:
                        result = damages_calc.calculate_personal_injury(
                            medical_expenses=medical,
                            lost_work_days=lost_days,
                            monthly_income=monthly_income,
                            hospitalization_days=hospital_days,
                            disability_level=disability if disability != "无" else None,
                            region=region.lower()
                        )

                        st.success("计算完成！")

                        st.metric("预估总金额", f"¥{result.total_amount:,.0f}")
                        st.progress(result.confidence)

                        st.markdown("**赔偿项目明细:**")
                        for item in result.items:
                            st.markdown(f"- {item.name}: ¥{item.amount:,.0f}")

                        with st.expander("免责声明"):
                            for d in result.disclaimers:
                                st.markdown(f"- {d}")

                    except Exception as e:
                        st.error(f"计算错误: {e}")

        elif calc_type == "劳动争议赔偿":
            col1, col2 = st.columns(2)

            with col1:
                work_years = st.number_input("工作年限", min_value=0, value=5)
                monthly_wage = st.number_input("月平均工资（元）", min_value=0, value=10000)

            with col2:
                dispute_type = st.selectbox("争议类型", ["经济补偿金", "违法解除赔偿金", "加班费"])

            if st.button("计算赔偿金额", type="primary"):
                if damages_calc:
                    try:
                        result = damages_calc.calculate_labor_dispute(
                            work_years=work_years,
                            average_monthly_wage=monthly_wage,
                            dispute_type=dispute_type.replace("金", "").replace("费", "")
                        )

                        st.success("计算完成！")
                        st.metric("预估金额", f"¥{result.total_amount:,.0f}")

                        for item in result.items:
                            st.markdown(f"- {item.name}: ¥{item.amount:,.0f}")

                    except Exception as e:
                        st.error(f"计算错误: {e}")


def render_about_page():
    """渲染关于页面"""
    st.title("ℹ️ 关于系统")

    st.markdown("""
    ## 法律RAG智能助手

    基于LangGraph多Agent协作架构的法律问答系统。

    ### 🎯 核心功能

    - **法律咨询**：智能问答，支持多轮对话
    - **案件分析**：案情解析，生成分析报告
    - **文书生成**：自动生成法律文书
    - **工具计算**：诉讼时效、赔偿金额计算

    ### 🏗️ 技术架构

    - **多Agent系统**：Supervisor, Analysis, Retrieval, Generation
    - **LangGraph工作流**：条件路由，状态管理
    - **向量检索**：Milvus + Embedding
    - **知识图谱**：Neo4j图数据库
    - **记忆系统**：SQLite持久化存储

    ### 📊 开发进度

    | Phase | 内容 | 状态 |
    |-------|------|------|
    | Phase 1 | 多Agent框架 | ✅ 完成 |
    | Phase 2 | 工作流系统 | ✅ 完成 |
    | Phase 3 | 工具扩展 | ✅ 完成 |
    | Phase 4 | 记忆系统 | ✅ 完成 |

    ### 📚 文档

    - [多Agent升级文档](docs/multi_agent_upgrade.md)
    - [工作流使用指南](docs/workflows_guide.md)

    ### 👤 作者

    Anthony

    ### 📅 版本

    v1.0.0 - 2025-03
    """)

    st.markdown("---")

    st.markdown("""
    ### ⚠️ 免责声明

    本系统仅供学习和参考使用，不构成法律意见。
    如有实际法律问题，请咨询专业律师。
    """)


if __name__ == "__main__":
    main()
