# 法律RAG多Agent系统升级文档

## 概述

本文档描述了将法律RAG系统从单模块架构升级为基于LangGraph的多Agent协作架构的详细信息。

**版本**: 1.0.0
**作者**: Anthony
**日期**: 2025-03

---

## 1. 架构变更

### 1.1 原架构

```
用户查询 → LegalQueryRouter → [向量/图检索] → LegalGenerationModule → 回答
```

### 1.2 新架构

```
用户查询 → Supervisor → [Analysis → Retrieval → Generation] → 回答
                ↓
         LangGraph StateGraph
         (状态机管理)
```

### 1.3 核心组件

| 组件 | 类型 | 职责 |
|------|------|------|
| SupervisorAgent | Agent | 工作流编排，决定下一个Agent |
| AnalysisAgent | Agent | 查询分析，意图识别，实体提取 |
| RetrievalAgent | Agent | 多源检索（向量+图） |
| GenerationAgent | Agent | 法律回答生成 |
| LegalRAGState | State | 状态定义，所有Agent共享 |
| LegalRAGGraph | Workflow | LangGraph工作流定义 |

---

## 2. 目录结构

```
legal-rag-project/
├── agents/                      # Agent模块
│   ├── __init__.py
│   ├── supervisor.py           # 协调Agent
│   ├── retrieval_agent.py      # 检索Agent
│   ├── analysis_agent.py       # 分析Agent
│   ├── generation_agent.py     # 生成Agent
│   └── prompts/                # Agent提示词
│       ├── supervisor_prompts.py
│       ├── retrieval_prompts.py
│       ├── analysis_prompts.py
│       └── generation_prompts.py
│
├── tools/                       # LangChain工具封装
│   ├── __init__.py
│   ├── retrieval_tools.py      # 检索工具
│   ├── analysis_tools.py       # 分析工具
│   └── generation_tools.py     # 生成工具
│
├── state/                       # 状态定义
│   ├── __init__.py
│   └── legal_state.py          # LegalRAGState
│
├── workflows/                   # LangGraph工作流
│   ├── __init__.py
│   ├── legal_rag_graph.py      # 主StateGraph
│   ├── conditional_routing.py  # 条件路由
│   └── graph_config.py         # 配置
│
├── rag_modules/                 # 原有模块（保持不变）
│   ├── milvus_legal_index.py
│   ├── graph_legal_retrieval.py
│   ├── legal_query_router.py
│   └── legal_generation.py
│
├── main_graph.py               # 多Agent入口
├── main.py                     # 原入口（保持兼容）
└── requirements.txt            # 依赖（已更新）
```

---

## 3. 使用指南

### 3.1 安装依赖

```bash
pip install -r requirements.txt
```

### 3.2 启动多Agent模式

```bash
# 交互模式
python main_graph.py

# 单次查询
python main_graph.py --query "民法典第34条的内容是什么？"

# 查看系统状态
python main_graph.py --stats
```

### 3.3 Python API

```python
from main_graph import LegalRAGGraphApp

# 创建应用
app = LegalRAGGraphApp()

# 初始化
app.initialize()

# 单次查询
result = app.query("监护权纠纷案例有哪些？")
print(result["answer"])

# 多轮对话
result1 = app.chat("民法典第34条的内容", thread_id="session1")
result2 = app.chat("这个法条在什么情况下适用？", thread_id="session1")

# 关闭
app.close()
```

---

## 4. Agent详解

### 4.1 SupervisorAgent（协调Agent）

**职责**：
- 分析当前状态，决定下一步执行哪个Agent
- 防止无限循环（最大迭代次数限制）
- 工作流编排

**决策逻辑**：
```python
if not has_analysis:
    return "analysis"
elif not has_documents:
    return "retrieval"
elif not has_answer:
    return "generation"
else:
    return "end"
```

### 4.2 AnalysisAgent（分析Agent）

**职责**：
- 分析查询类别（法条/案例/咨询/推理）
- 计算查询复杂度
- 提取法律实体（法条号、案由等）
- 推荐检索策略

**输出**：
```python
{
    "category": "provision_query",  # 查询类别
    "complexity": 0.3,              # 复杂度
    "reasoning_required": False,    # 是否需要推理
    "recommended_strategy": "provision_first",  # 推荐策略
    "entities": {...}               # 提取的实体
}
```

### 4.3 RetrievalAgent（检索Agent）

**职责**：
- 根据策略执行检索
- 支持向量检索、图检索、混合检索
- 结果去重和排序

**检索策略**：
| 策略 | 说明 |
|------|------|
| vector_only | 纯向量检索 |
| graph_only | 纯图检索 |
| hybrid | 混合检索 |
| provision_first | 法条优先 |
| case_first | 案例优先 |

### 4.4 GenerationAgent（生成Agent）

**职责**：
- 生成法律回答
- 支持普通生成和推理生成
- 格式化来源引用

---

## 5. 状态定义

```python
class LegalRAGState(TypedDict):
    # 核心字段
    query: str                                    # 用户查询
    messages: Annotated[List[Message], add]      # 对话历史

    # 分析阶段
    query_analysis: Optional[Dict]               # 查询分析
    entities: Optional[Dict[str, List]]          # 提取实体

    # 检索阶段
    documents: Optional[List[Dict]]              # 检索文档
    retrieval_strategy: Optional[str]            # 检索策略

    # 生成阶段
    answer: Optional[str]                        # 最终回答
    sources: Optional[str]                       # 来源引用

    # 工作流控制
    current_agent: Optional[str]                 # 当前Agent
    next_agent: Optional[str]                    # 下一个Agent
    iteration_count: int                         # 迭代次数
    is_complete: bool                            # 是否完成
```

---

## 6. 工作流图

```
START → Supervisor → Analysis → Retrieval → Generation → END
            ↑__________|___________|____________|
                   (条件路由回退)
```

**执行顺序**：
1. Supervisor 决定下一步
2. Analysis 分析查询
3. Retrieval 检索文档
4. Generation 生成回答
5. 结束

---

## 7. 扩展指南

### 7.1 添加新Agent

1. 在 `agents/` 创建新Agent文件
2. 在 `agents/prompts/` 添加提示词
3. 在 `workflows/legal_rag_graph.py` 添加节点和边
4. 更新 `workflows/conditional_routing.py` 添加路由逻辑

### 7.2 添加新工具

1. 在 `tools/` 创建工具文件
2. 继承 `langchain_core.tools.BaseTool`
3. 在对应Agent中导入使用

---

## 8. 性能考虑

- **迭代限制**：默认最大10次迭代，防止无限循环
- **检索数量**：默认top_k=10，可在配置中调整
- **LLM调用**：复杂查询才使用LLM路由，简单查询用规则

---

## 9. 向后兼容

原有 `main.py` 保持不变，可继续使用：

```bash
# 原模式
python main.py --query "问题"

# 新模式（多Agent）
python main_graph.py --query "问题"
```

---

## 10. 升级进度

### ✅ Phase 1: 多Agent框架（已完成）
- [x] LangGraph 基础架构
- [x] 四个核心 Agent（Supervisor, Analysis, Retrieval, Generation）
- [x] 状态管理和条件路由
- [x] 统一入口（main_graph.py）

### ✅ Phase 2: 工作流系统（已完成）
- [x] 法律咨询流（ConsultationGraph）
  - [x] 多轮对话
  - [x] 智能信息收集
  - [x] 咨询类型识别
- [x] 案件分析流（CaseAnalysisGraph）
  - [x] 案情解析
  - [x] 要素提取
  - [x] 分析报告生成
- [x] 文书生成流（DocumentGenerationGraph）
  - [x] 模板管理器
  - [x] 字段填充
  - [x] 文书审核
- [x] 主路由器（MainRouter）
- [x] 统一入口（main_unified.py）

### ✅ Phase 3: 工具扩展（已完成）
- [x] 诉讼时效计算器 (LimitationCalculator)
  - [x] 支持12种纠纷类型
  - [x] 时效中止/中断计算
  - [x] 计算追踪和法律依据
  - [x] 可信度评估
- [x] 赔偿金额估算器 (DamagesCalculator)
  - [x] 人身损害赔偿计算
  - [x] 劳动争议赔偿计算
  - [x] 交通事故赔偿计算
  - [x] 合同违约赔偿估算
- [x] 法律标准数据
  - [x] 诉讼时效标准 (statute_of_limitations.json)
  - [x] 赔偿金额标准 (damages_standards.json)
- [x] 单元测试 (24个测试全部通过)

### ✅ Phase 4: 记忆系统（已完成）
- [x] 短期记忆 (ShortTermMemory)
  - [x] 会话管理
  - [x] 对话历史
  - [x] 上下文存储
  - [x] 自动过期
- [x] 长期记忆 (LongTermMemory)
  - [x] 用户档案 (UserProfile)
  - [x] 案件档案 (CaseFile)
  - [x] 法律知识库
- [x] 存储层 (MemoryStore)
  - [x] SQLite + WAL模式
  - [x] 文本搜索
  - [x] 多索引支持
- [x] 记忆管理器 (MemoryManager)
  - [x] 统一API接口
  - [x] 会话-用户关联
  - [x] 记忆整合
  - [x] MEMORY.md活动状态
- [x] 单元测试 (24个测试全部通过)

---

## 11. Phase 2 新增功能

### 11.1 三种专业工作流

| 工作流 | 入口 | 功能 |
|--------|------|------|
| 法律咨询流 | `--workflow consultation` | 多轮对话，智能信息收集，法律建议生成 |
| 案件分析流 | `--workflow case_analysis` | 案情解析，法条匹配，分析报告 |
| 文书生成流 | `--workflow document` | 模板填充，法律审核，文书导出 |

### 11.2 新增文件

```
agents/
├── consultation_agent.py      # 法律咨询Agent
├── case_parser_agent.py       # 案情解析Agent
├── case_analysis_agent.py     # 案件分析Agent
├── document_agent.py          # 文书生成Agent
└── prompts/
    ├── consultation_prompts.py
    ├── case_analysis_prompts.py
    └── document_prompts.py

workflows/
├── consultation_graph.py      # 咨询工作流
├── case_analysis_graph.py     # 分析工作流
├── document_generation_graph.py
├── main_router.py             # 主路由器
└── workflow_registry.py       # 工作流注册

templates/
├── template_manager.py        # 模板管理器
└── ... (文书模板)

main_unified.py               # 统一入口
```

### 11.3 使用示例

```bash
# 自动识别工作流类型
python main_unified.py --query "我想离婚，需要什么条件？"

# 指定工作流
python main_unified.py --workflow case_analysis --query "案情描述..."

# 生成法律文书
python main_unified.py --workflow document --query "帮我写一份离婚协议书"
```

详细使用说明请参阅 [工作流使用指南](workflows_guide.md)。

---

## 12. 技术架构图

### 12.1 Phase 1 架构

```
START → Supervisor → Analysis → Retrieval → Generation → END
```

### 12.2 Phase 2 架构

```
                    ┌─────────────────────────────────────┐
                    │           MainRouter                │
                    │        (主路由器)                    │
                    └─────────────────┬───────────────────┘
                                      │
         ┌────────────────────────────┼────────────────────────────┐
         │                            │                            │
         ▼                            ▼                            ▼
┌─────────────────┐      ┌─────────────────────┐      ┌─────────────────────┐
│ Consultation    │      │   CaseAnalysis      │      │ DocumentGeneration  │
│ Graph           │      │   Graph             │      │ Graph               │
│ (法律咨询流)     │      │   (案件分析流)       │      │ (文书生成流)         │
└─────────────────┘      └─────────────────────┘      └─────────────────────┘
         │                            │                            │
         └────────────────────────────┼────────────────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │        Shared Agents & Tools        │
                    │  (共享Agent和工具)                   │
                    └─────────────────────────────────────┘
```

---

## 13. Phase 3 新增功能

### 13.1 诉讼时效计算器

**功能**：
- 根据《民法典》等法律法规计算诉讼时效
- 支持12种纠纷类型（合同、劳动、交通事故等）
- 支持时效中止/中断情况
- 提供计算追踪和法律依据
- 输出可信度评估和免责声明

**使用方法**：
```python
from tools import LimitationCalculator

calculator = LimitationCalculator()

# 基本计算
result = calculator.calculate(
    case_type="合同纠纷",
    damage_date="2024-01-15"
)

print(f"时效期限: {result.limitation_years}年")
print(f"截止日期: {result.deadline_date}")
print(f"状态: {result.status.value}")
print(f"法律依据: {result.legal_basis}")

# 带中止/中断
result = calculator.calculate(
    case_type="劳动争议",
    damage_date="2024-01-01",
    suspension_periods=[
        {"start": "2024-02-01", "end": "2024-04-01", "reason": "不可抗力"}
    ],
    interruption_dates=["2024-06-01"]
)
```

**支持的纠纷类型**：
| 类型 | 时效 | 法律依据 |
|------|------|----------|
| 合同纠纷 | 3年 | 民法典第188条 |
| 劳动争议 | 1年 | 劳动争议调解仲裁法第27条 |
| 交通事故 | 3年 | 民法典第188条 |
| 产品质量 | 2年 | 产品质量法第45条 |
| 保险理赔 | 2年 | 保险法第26条 |

### 13.2 赔偿金额估算器

**功能**：
- 人身损害赔偿计算（医疗费、误工费、残疾赔偿金等）
- 劳动争议赔偿计算（经济补偿金、加班费等）
- 交通事故赔偿计算（含责任比例）
- 合同违约赔偿估算（违约金、定金等）

**使用方法**：
```python
from tools import DamagesCalculator

calculator = DamagesCalculator()

# 人身损害赔偿
result = calculator.calculate_personal_injury(
    medical_expenses=50000,
    lost_work_days=60,
    monthly_income=8000,
    hospitalization_days=15,
    disability_level="九级",
    region="beijing"
)

print(f"总金额: {result.total_amount}元")
for item in result.items:
    print(f"  {item.name}: {item.amount}元")

# 劳动争议赔偿
result = calculator.calculate_labor_dispute(
    work_years=5,
    average_monthly_wage=10000,
    dispute_type="illegal_termination"
)

# 交通事故赔偿
result = calculator.calculate_traffic_accident(
    liability_ratio=0.7,
    medical_expenses=30000,
    lost_work_days=30,
    vehicle_damage=5000
)
```

### 13.3 新增文件

```
tools/
├── limitation_calculator.py     # 诉讼时效计算器
├── damages_calculator.py        # 赔偿金额估算器
└── legal_standards/             # 法律标准数据
    ├── __init__.py
    ├── statute_of_limitations.json  # 诉讼时效标准
    └── damages_standards.json       # 赔偿金额标准

tests/
└── test_phase3_tools.py         # Phase 3 单元测试
```

### 13.4 正确性保障

1. **数据来源**：所有标准来自官方法律法规
2. **版本管理**：数据文件包含版本号和更新日期
3. **计算追踪**：每个结果包含详细的计算过程
4. **法律依据**：每项计算标注对应法律条文
5. **可信度评估**：根据输入完整度计算可信度
6. **免责声明**：所有结果附带免责声明
7. **单元测试**：24个测试用例确保计算正确性

---

## 14. Phase 4 新增功能：记忆系统

### 14.1 架构设计

基于Claude Code四层记忆架构实现：

```
┌─────────────────────────────────────────────────────────────────┐
│                     MemoryManager (统一管理)                      │
├─────────────────────────────────────────────────────────────────┤
│  Layer 1: Rulebook        │  Layer 2: Living State             │
│  (静态规则文档)             │  (MEMORY.md 动态状态)              │
├─────────────────────────────────────────────────────────────────┤
│  Layer 3: Context Injector │  Layer 4: Audit Trail             │
│  (上下文注入)               │  (SQLite 审计跟踪)                 │
└─────────────────────────────────────────────────────────────────┘
```

### 14.2 核心组件

| 组件 | 类型 | 职责 |
|------|------|------|
| MemoryStore | 存储层 | SQLite持久化存储，支持全文搜索 |
| ShortTermMemory | 短期记忆 | 会话管理，对话历史，自动过期 |
| LongTermMemory | 长期记忆 | 用户档案，案件档案，法律知识 |
| MemoryManager | 管理器 | 统一API，记忆整合，状态管理 |

### 14.3 使用方法

```python
from memory import MemoryManager, get_memory_manager

# 获取全局实例
manager = get_memory_manager()

# 创建会话
session = manager.create_session(user_id="user001")

# 添加消息
manager.add_message(session.session_id, "user", "我想咨询离婚问题")
manager.add_message(session.session_id, "assistant", "好的，请问您结婚多久了？")

# 获取对话历史
messages = manager.get_messages(session.session_id)

# 设置上下文
manager.set_context(session.session_id, "consultation_type", "离婚咨询")

# 创建案件档案
case = manager.create_case(
    case_type="离婚纠纷",
    title="张三诉李四离婚案",
    user_id="user001",
)

# 更新案件状态
manager.update_case_status(case.case_id, "ongoing")

# 搜索记忆
results = manager.search("离婚", user_id="user001")

# 整合会话到长期记忆
manager.consolidate_session(session.session_id)
```

### 14.4 短期记忆特性

- **会话隔离**：每个会话独立存储
- **自动过期**：默认24小时过期
- **上下文存储**：支持键值对存储
- **消息限制**：最多保留100条消息

```python
from memory import ShortTermMemory, SessionMemory

# 直接使用短期记忆
short_term = ShortTermMemory(expire_hours=48)

# 创建会话
session = short_term.create_session(user_id="user001")

# 添加消息
short_term.add_message(session.session_id, "user", "问题内容")

# 获取上下文
context = short_term.get_context(session.session_id)

# 搜索会话消息
results = short_term.search_messages(session.session_id, "关键词")
```

### 14.5 长期记忆特性

- **用户档案**：存储偏好、咨询历史、关联案件
- **案件档案**：存储案情、时间线、文书、分析报告
- **法律知识**：持久化法律知识库

```python
from memory import LongTermMemory, UserProfile, CaseFile

# 直接使用长期记忆
long_term = LongTermMemory()

# 创建用户档案
profile = long_term.create_user_profile(
    user_id="user001",
    name="张三",
    preferences={"language": "zh"}
)

# 设置偏好
long_term.set_user_preference("user001", "theme", "dark")

# 创建案件档案
case = long_term.create_case_file(
    case_type="继承纠纷",
    title="王氏遗产继承案",
    description="关于王老先生遗产的继承纠纷"
)

# 添加案件事件
long_term.add_case_event(case.case_id, "2025-03-18", "首次咨询")

# 添加案件文书
long_term.add_case_document(case.case_id, "起诉状", "文书内容...")

# 搜索法律知识
results = long_term.search_legal_knowledge("诉讼时效")
```

### 14.6 存储层特性

- **SQLite + WAL模式**：高并发支持
- **文本搜索**：LIKE模式匹配
- **多索引**：按类型、用户、会话、案件索引
- **自动过期清理**：支持清理过期记忆

```python
from memory import MemoryStore, MemoryEntry, MemoryType

# 创建存储实例
store = MemoryStore()

# 添加记忆条目
entry = MemoryEntry(
    memory_type=MemoryType.CONVERSATION.value,
    content="对话内容",
    user_id="user001",
    importance=0.8
)
entry_id = store.add(entry)

# 搜索
results = store.search("关键词", limit=10)

# 获取统计信息
stats = store.get_stats()
```

### 14.7 新增文件

```
memory/
├── __init__.py              # 模块入口
├── store.py                 # 存储层（SQLite）
├── short_term.py            # 短期记忆
├── long_term.py             # 长期记忆
├── memory_manager.py        # 统一管理器
└── MEMORY.md                # 活动状态文件

tests/
└── test_phase4_memory.py    # Phase 4 单元测试
```

### 14.8 记忆层次详解

| 层次 | 名称 | 实现 | 用途 |
|------|------|------|------|
| Layer 1 | Rulebook | docs/multi_agent_upgrade.md | 静态规则和架构文档 |
| Layer 2 | Living State | memory/MEMORY.md | 动态追踪当前状态 |
| Layer 3 | Context Injector | memory_manager.py | 自动加载相关记忆 |
| Layer 4 | Audit Trail | memory/memory.db | SQLite持久化审计 |

### 14.9 测试覆盖

- **24个单元测试**：覆盖所有核心功能
- **集成测试**：完整咨询流程测试
- **100%通过率**：所有测试全部通过

---

## 15. 前端界面

### 15.1 技术栈

基于Streamlit构建的Web前端界面。

### 15.2 启动方式

```bash
# 进入前端目录
cd frontend

# 安装依赖
pip install -r requirements.txt

# 启动应用
streamlit run app.py
```

### 15.3 功能模块

| 模块 | 功能 |
|------|------|
| 💬 法律咨询 | 多轮对话法律问答 |
| 📊 系统状态 | 架构展示、进度追踪 |
| 🧠 记忆系统 | 记忆统计、会话管理 |
| 🧮 法律工具 | 时效计算、赔偿估算 |
| ℹ️ 关于系统 | 系统介绍和文档 |

### 15.4 界面预览

```
┌─────────────────────────────────────────────────────────────────┐
│                     法律RAG智能助手                               │
│                   基于多Agent协作的法律问答系统                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  👤 用户: 民法典第188条是什么？                                    │
│                                                                 │
│  🤖 助手: 根据《民法典》第188条的规定：                            │
│         诉讼时效期间为三年...                                      │
│                                                                 │
│         📚 来源：《中华人民共和国民法典》第188条                    │
│         策略: provision_first | 文档数: 3                         │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│  💡 快捷问题示例:                                                │
│  [民法典第188条是什么？] [离婚需要什么条件？] [诉讼时效是多久？]     │
└─────────────────────────────────────────────────────────────────┘
```

### 15.5 前端文件

```
frontend/
├── app.py                  # Streamlit主应用
├── requirements.txt        # 前端依赖
├── README.md              # 前端说明
└── .streamlit/
    └── config.toml        # Streamlit配置
```
