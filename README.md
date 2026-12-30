# 法律案件智能研判与 GraphRAG 辅助 Agent 系统

面向法律咨询和案件办理流程的智能研判 Agent。项目最初是面向《民法典》法条与司法案例的 Legal RAG 问答系统，支持法条查询、案例检索和基础法律咨询；后续升级为以案件事实为中心的 Agentic Workflow，将案情结构化、请求权分析、证据缺口识别、法律研究、时效风险、赔偿估算和引用校验串成可追踪的执行闭环。

GraphRAG 在本项目中作为底层法律研究工具之一，为 Agent 提供法条、类案和多跳关系检索能力。

> **公开版本说明**：此仓库不包含原始案例、处理后的案例或图谱数据，以及民法典数据文件；这些材料的来源、再发布授权和个人信息处理需另行核实。完整检索和评测需要自行准备有权使用的数据并建立 Neo4j / Milvus 索引。引用核查目前基于检索结果的文本和条号匹配，不能保证引用的真实性、现行有效性或法律结论正确，结果须由专业人士复核。
>
> 安装依赖：`pip install -r requirements.txt`。按本地环境配置 Neo4j、Milvus 和 `DASHSCOPE_API_KEY`；数据库密码当前为本地演示默认值，部署前必须更改。相关启动脚本为 Linux/macOS shell 脚本。
## 核心能力

- **案件结构化建模**：将用户自然语言案情转换为 `CaseFile`，统一管理事实、证据、争议焦点、请求权和法律要件。
- **多 Agent 协作工作流**：基于 LangGraph `StateGraph` 编排 `Case Builder -> Planner -> Tool Executor -> Citation Verifier -> Case Verifier`。
- **动态任务规划与工具调用**：Planner 根据案件类型、争议焦点和事实要素生成任务计划，Executor 动态调用请求权分析、证据缺口识别、法律研究、诉讼时效计算和赔偿估算等工具。
- **GraphRAG 法律研究**：结合 Neo4j 法律知识图谱与 Milvus 向量库，支持法条、案例、案由、关键词等法律对象的双库协同检索。
- **DeepResearch 复杂问题检索**：将复杂查询拆解为 provision_lookup、case_search、graph_hop 等子任务，并通过覆盖度评估决定是否补充检索。
- **可信输出校验**：Citation Verifier 对法条/案例引用进行一致性检查，Case Verifier 检查任务完整性、证据缺口和需人工复核项。

## Agent 工作流

```text
用户案情
  |
  v
Case Builder
  - 构建 CaseFile
  - 归一化事实、证据、争议焦点
  |
  v
Case Planner
  - 生成 claim_analysis / legal_research / limitation_check
    / damages_estimate / evidence_gap 等任务
  - 标注 priority、depends_on、reason
  |
  v
Tool Executor
  - 按计划和依赖动态调用专业 Agent / Tools
  - 汇总 claims、legal_research_summary、evidence_gaps 等结果
  |
  v
Citation Verifier
  - 校验请求权和构成要件中的法条/案例引用
  - 输出 verified / unverified / needs_human_review
  |
  v
Case Verifier
  - 检查缺失任务、证据缺口、追问问题和返工任务
  |
  v
案件研判结果
```

## 技术栈

- Python
- LangGraph / LangChain
- Neo4j
- Milvus
- Pydantic / TypedDict
- Docker
- Streamlit

## 目录结构

```text
legal-rag-project/
├── agents/                         # Agent 模块
│   ├── case_planner_agent.py        # 案件任务规划
│   ├── case_tool_executor_agent.py  # 动态工具执行
│   ├── case_verifier_agent.py       # 完整性与风险校验
│   ├── citation_verifier_agent.py   # 引用校验
│   ├── claim_element_agent.py       # 请求权与构成要件分析
│   ├── evidence_gap_agent.py        # 证据缺口识别
│   └── case_legal_research_agent.py # GraphRAG / DeepResearch 适配
├── workflows/
│   ├── agentic_case_graph.py        # Agentic 案件研判工作流
│   ├── case_analysis_graph.py       # 轻量案件分析链路
│   └── legal_rag_graph.py           # 原 Legal RAG 工作流
├── case_models.py                   # CaseFile / Claim / Evidence / Citation
├── deepresearch/                    # 复杂问题拆解、并发检索、知识合成
├── tools/                           # 法律工具与标准化能力
│   ├── limitation_calculator.py
│   ├── damages_calculator.py
│   └── legal_standards/
├── rag_modules/                     # Neo4j / Milvus / 路由 / 生成模块
├── evaluation/                      # 评测框架、数据集、baseline
│   ├── datasets/                    # 法条、案例、多跳、意图识别样例
│   ├── baselines/                   # Naive RAG 对照组
│   ├── metrics/                     # 准确率、幻觉、意图、性能评估器
│   └── run_evaluation.py
└── tests/                           # 自动化测试
```

## 评测与测试

项目保留评测框架和样例数据集；完整评测依赖自行准备的语料和数据库，不保证在当前环境复现。仓库不固化历史运行指标，避免不同模型、数据库和运行环境下的结果口径混淆。

当前评测数据覆盖：

| 数据集 | 数量 | 目标 |
| --- | ---: | --- |
| `provision_qa.json` | 30 | 法条问答 |
| `case_qa.json` | 25 | 案例检索 |
| `multi_hop_qa.json` | 25 | 多跳推理 |
| `intent_labels.json` | 100 | 意图识别与路由 |

自动化测试：

```bash
python -m pytest tests -q
```

评测入口：

```bash
python evaluation/run_evaluation.py
```

`run_evaluation.py` 会基于 Naive RAG baseline、LLM-as-Judge 准确率评估、幻觉检测、意图识别和性能统计生成本地评测结果。评测输出目录已加入 `.gitignore`。

## 快速使用

### Agentic 案件研判

```python
from workflows.agentic_case_graph import AgenticCaseGraph

graph = AgenticCaseGraph()
result = graph.analyze(
    case_description="我被公司辞退，工作三年，月薪8000，公司没有支付赔偿。",
    case_type="劳动争议",
    legal_issues=["违法解除", "经济赔偿"],
)

print(result["claims"])
print(result["evidence_gaps"])
print(result["case_verification"])
```

### Legal RAG 查询

```python
from main import LegalRAGSystem

system = LegalRAGSystem()
system.initialize()
result = system.query("民法典第1032条的内容是什么？")
print(result["answer"])
system.close()
```

## 数据与知识图谱

系统围绕民法典法条、司法案例、案由、关键词、裁判理由等对象构建法律知识图谱，并结合 Milvus 向量检索实现混合召回。典型关系包括：

- `Law -> CONTAINS -> Provision`
- `Case -> CITES_PROVISION -> Provision`
- `Case -> HAS_CAUSE -> CaseCause`
- `Case -> HAS_KEYWORD -> Keyword`
- `Case -> SIMILAR_TO -> Case`

## 说明

本项目用于法律智能体和 GraphRAG 工程实践展示，输出内容仅作为法律研究与案件分析辅助，不构成正式法律意见。
