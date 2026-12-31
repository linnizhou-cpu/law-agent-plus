# 衡研 · 法律案件智能研判与 GraphRAG

**输入案情和已有材料，查看哪些请求有证据线索、哪些法条需要复核，以及下一步应问什么。** 本项目从 Legal RAG 检索扩展到 LangGraph 案件分析工作流。公开版附三个虚构案例，可以看见每项结论的依据与局限。

[下载离线案例回放](https://github.com/linnizhou-cpu/law-agent-plus/raw/refs/heads/main/demo.html) · [工作台代码](law_workbench.py) · [检索实现](agents/hybrid_statutes.py) · [核验测试](tests/test_workbench.py)

## 一分钟试用

保存 `demo.html`，用浏览器打开。离线回放展示内置案例的实际运行记录，可以切换案例、点击图中节点、查看庭辩并导出草稿。自定义输入请运行本地工作台。

| 案例 | 观察重点 |
| --- | --- |
| 装修停工 | 预付款 8 万元。打开研判概览，检查为何仍需补损失清单、催告和送达材料。 |
| 劳动争议 | 三项候选请求共八个条号。首轮返回六个候选，再按法名与条号补检。 |
| 历史版本 | 日期设为 2020-09-30。五条民法典引用均未通过筛选。图中虚线指向需另行核对的历史线索。 |

### 本地工作台

Windows 可双击 [start-workbench.cmd](start-workbench.cmd)，需要 uv 或 Python 3.12，首次启动需联网安装依赖。其他平台可在仓库根目录执行以下命令。

```bash
python -m pip install -r requirements-demo.txt
python run_workbench.py
```

打开 [本机工作台](http://127.0.0.1:18766/) 或 [接口文档](http://127.0.0.1:18766/docs)。`POST /api/analyze` 使用 SSE 逐步返回图节点、庭辩发言和最终结果。前端通过流式 fetch 接收数据。页面上的 JSON 保存和载入由用户控制，重新载入会重新运行核验并恢复复核笔记，进度回到待复核。导出的 JSON 和 Markdown 可能包含案情，请自行保管。服务默认仅供本机单人教学使用，请只用虚构或已脱敏的材料。

```bash
curl -N http://127.0.0.1:18766/api/analyze -H 'Content-Type: application/json' \
  -d '{"case_type":"合同纠纷","as_of":"2020-09-30","case_description":"卖方逾期未交货，买方要求解除合同并赔偿损失。","evidence":["买卖合同","催告函"]}'
```

## 能力与边界

| 环节 | 默认可运行行为 | 需要另外准备 |
| --- | --- | --- |
| 事实和请求 | 拆分陈述，按案由、关键词和六组模板匹配候选请求，列出缺失要件 | 人工确认事实与证明力。工伤示例仅覆盖通勤场景。 |
| 混合检索 | BM25 与 TF-IDF 低秩投影（LSA）分别计分，RRF 融合，条号加权及一跳主题关联 | 可加载本地 SentenceTransformer 和 CrossEncoder 权重。 |
| 引用核验 | 独立条文记录、法名、条号、版本区间、精确补检和人工复核。仅确认条号时保留提示。 | 原文匹配须另导入有权使用的条文。按规范化后连续片段检查，无法判断断章取义。 |
| 模拟庭辩 | 按每项请求生成主张、质证和审理追问，默认使用规则。 | 可接入本地 Ollama。各轮独立系统提示词，仅传要件、选中的材料或编号、最多两轮短摘要。生成内容需复核。 |
| 计算与复核 | 未确认时效起点或金额口径时暂停计算。复核优先级依据证据缺口与引用状态生成。 | 计算器所需结构化输入由 Python 接口提供。工作台仅列需补充的信息，不预测胜诉概率。 |
| 全量 GraphRAG | 保留原项目的 Neo4j、Milvus、DeepResearch 与评测模块。工作台默认使用小型内存图。 | 自备合规数据、数据库、索引与模型配置后独立运行。 |

[教学索引](agents/statute_catalog.py) 收录 21 条带来源链接的主题摘要。效力区间按生效日含、截止日不含筛选。缺少可用版本时保留人工复核，日期筛选无法替代过渡规则判断。条号匹配比例仅反映当前候选与索引的一致性。举证线索仅根据材料名称匹配，系统没有审阅原件。

### 选配本地资源

- 本地法规可在 `.law-agent/` 存放 UTF-8 文本和清单。将 `LAW_STATUTES` 设为清单路径。示例清单为 `[{"law":"示例法","file":"example.txt","start":"2020-01-01","end":"","url":"https://example.org/act"}]`。文件相对清单定位。编、章、节、条标题各占一行，每款独占一行，去掉目录。附加条号暂不支持。同名同条的本地记录覆盖教学目录，用户须核对原文来源并提供完整版本区间。
- 选用神经检索时安装 `sentence-transformers>=4`，将 `LAW_ENCODER` 和 / 或 `LAW_RERANKER` 设为已下载的可信模型目录。重排器需要为每对输入输出单个分数。
- 选用模型庭辩时设置 `LAW_LOCAL_MODEL` 为已安装的 Ollama 模型名，使用本机 11434 端口。失败时显示规则回退提示。请勿在含敏感信息的环境中启用外部追踪。
- 运行 `python -m pytest tests -q` 做回归测试。运行 `python build_demo.py` 从三个内置示例重新生成回放，生成前请移除上述可选环境变量。

## 完整工程

原始案例、图谱数据、模型和法规全文均未随仓库发布。完整工程可安装 `requirements.txt` 中的依赖，并按本机环境配置 Neo4j、Milvus 和 `DASHSCOPE_API_KEY`。请更换数据库演示默认密码，避免将凭据或本地材料提交到 Git。

## 核心能力

- **案件结构化建模**：将用户自然语言案情转换为 `CaseFile`，统一管理事实、证据、争议焦点、请求权和法律要件。
- **多 Agent 协作工作流**：基于 LangGraph `StateGraph` 编排 `Case Builder -> Planner -> Tool Executor -> Citation Verifier -> Case Verifier`。
- **动态任务规划与工具调用**：Planner 根据案件类型、争议焦点和事实要素生成任务计划，Executor 动态调用请求权分析、证据缺口识别、法律研究、诉讼时效计算和赔偿估算等工具。
- **GraphRAG 法律研究**：结合 Neo4j 法律知识图谱与 Milvus 向量库，支持法条、案例、案由、关键词等法律对象的双库协同检索。
- **DeepResearch 复杂问题检索**：将复杂查询拆解为 provision_lookup、case_search、graph_hop 等子任务，并通过覆盖度评估决定是否补充检索。
- **可信输出校验**：Citation Verifier 对法条引用进行一致性检查，Case Verifier 检查任务完整性、证据缺口和需人工复核项。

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
  - 校验请求权和构成要件中的法条引用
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
- FastAPI / SSE / Streamlit

## 目录结构

```text
law-agent-plus/
├── demo.html                       # 离线回放
├── law_workbench.py                # FastAPI + SSE
├── frontend/workbench.html         # 工作台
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

from agents.hybrid_statutes import HybridStatutes

graph = AgenticCaseGraph(legal_research_agent=HybridStatutes("2025-03-12"))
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