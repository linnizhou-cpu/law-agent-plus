<div align="center">

# 衡研 · Law Agent Plus

**面向案件初审的法律检索与证据分析工作台**

从一段案情出发，逐项追踪请求权、举证缺口和法条出处，生成可复核的研判草稿。

[**下载交互演示 ↗**](https://github.com/linnizhou-cpu/law-agent-plus/raw/refs/heads/main/demo.html)　·　[本地运行](#本地运行)　·　[LangGraph 工作流](workflows/agentic_case_graph.py)　·　[引用核验](agents/citation_verifier_agent.py)　·　[回归测试](tests/test_workbench.py)

</div>

[![同一案情只改法规筛选日期，五项候选条号从全部未匹配变为全部匹配。两个结果均需复核。](docs/citation-timeline.svg)](tests/test_workbench.py)

## 一天之差，为什么五条引用都变了？

> 卖方逾期未交货，买方要求解除合同并赔偿损失。现有材料包括买卖合同和催告函。

保持案情和材料不变，只改工作台上的「法规筛选日期」。请求权模板两次都提出了五条民法典引用，检索器则根据日期选择当次可用的版本。

| 筛选日期 | 工作台结果 | 复核时看什么 |
| --- | --- | --- |
| 2020-12-31 | **0 / 5** 条号匹配 | 五项候选均未通过版本筛选。关系图用虚线标出五条历史线索，供另查过渡规则。 |
| 2021-01-01 | **5 / 5** 条号匹配 | 五项候选均在教学索引中找到同名、同条号的记录。仍需核对原文、事实和适用条件。 |

这里的分母是模板提出的候选引用数。**5 / 5 只表示五个条号都能定位。** 默认索引包含 21 条带出处的主题摘要，无法凭摘要核准一段引文。日期实验用于复现程序的筛选行为，案件的法律适用需要另行判断。

## 先试三个案例

下载 [`demo.html`](https://github.com/linnizhou-cpu/law-agent-plus/raw/refs/heads/main/demo.html)，保存后用浏览器打开。单文件内嵌三次真实运行的结果，案情均为虚构。可以切换页面、点击关系图节点、记录复核意见并导出草稿。

- **装修停工 · 看证据缺口**　业主已经支付 8 万元，为什么系统仍然追问损失金额？打开「研判概览」，查看转账记录与损失清单分别能说明什么。
- **劳动争议 · 看补检路径**　三项请求提出八条候选引用。首轮检索返回六条，按条号补检找回第 39 条和第 85 条。打开「法条溯源」查看每条记录的来源。
- **历史版本 · 看引用被拦下的原因**　回放使用 2020-09-30。点击关系图中的未命中节点，查看对应历史线索，再对照「文书草稿」里的待核事项。

要修改案情、日期或引用，请启动本地工作台。上方的跨日期实验可通过下方的 Python 示例复现。

## 一次研判如何完成

```mermaid
flowchart LR
    A["整理案情"] --> B["规划任务"]
    B --> C["执行工具"]
    C --> D["核验引用"]
    D --> E["检查缺口"]
    E --> F["模拟庭辩与草稿"]
    F --> G["人工复核"]
```

[LangGraph](workflows/agentic_case_graph.py) 编排前五个节点。[FastAPI 工作台](law_workbench.py)通过 SSE 依次发送节点进度、庭辩发言和结构化结果。浏览器负责展示出处、记录复核意见和导出文件。

| 设计问题 | 实现方式 | 从哪里读代码 |
| --- | --- | --- |
| 哪些请求值得继续分析？ | 按案由和关键词选择请求权模板，逐项关联材料名称。缺少金额口径或时效起点时，计算任务保留为待补充。 | [请求权分析](agents/claim_element_agent.py) · [任务执行](agents/case_tool_executor_agent.py) |
| 检索为什么返回这条记录？ | 先按日期筛选，再融合 BM25 与 LSA 两路排名。通过条号加权和一跳主题关联扩展候选，保存得分与路径。 | [混合检索](agents/hybrid_statutes.py) · [教学索引](agents/statute_catalog.py) |
| 生成的引用能否独立核实？ | 以独立检索记录核对法名、条号和版本。缺失候选按标题补检。指定引文还须命中原文中的连续片段。 | [引用核验](agents/citation_verifier_agent.py) · [原文切分](agents/statute_reader.py) |
| 三方发言如何控制上下文？ | 围绕每个请求分别生成主张、质证和审理追问。选用本地模型时，按角色提供材料名称或编号及最多两轮摘要。 | [模拟庭辩](agents/hearing.py) |

**两个检索入口**　工作台默认使用内存中的小型法条关系图，可独立运行。仓库还保留[基于 Neo4j 与 Milvus 的 GraphRAG 模块](rag_modules/graph_legal_retrieval.py)和 [DeepResearch](deepresearch/)，用于扩展到类案与多跳检索。后者需要自行准备语料、索引和服务配置。

## 本地运行

推荐 Python 3.12。在仓库根目录运行以下命令，或在 Windows 上双击 [`start-workbench.cmd`](start-workbench.cmd)。

```bash
python -m pip install -r requirements-demo.txt
python run_workbench.py
```

启动后打开 [工作台](http://127.0.0.1:18766/) 或 [接口文档](http://127.0.0.1:18766/docs)。默认使用规则推演，无需模型密钥或外部数据库。工作台按材料名称做初筛，不审阅证据原件。请使用虚构或已脱敏的输入。

<details>
<summary><b>复现跨日期实验</b> · 在 Python 中直接调用同一条研判流程</summary>

在仓库根目录、默认教学索引下运行以下代码。

```python
from law_workbench import CaseInput, analyze

for day in ("2020-12-31", "2021-01-01"):
    case = CaseInput(
        case_type="合同纠纷",
        as_of=day,
        case_description="卖方逾期未交货，买方要求解除合同并赔偿损失。",
        evidence=["买卖合同", "催告函"],
    )
    result = list(analyze(case))[-1]["result"]
    report = result["citations"]
    print(day, report["verified_citations"], len(result["research"]["history"]))

# 日期         匹配数  历史线索数
# 2020-12-31   0       5
# 2021-01-01   5       0
```

版本区间包含生效日，不含截止日。缺少有效日期或同一条号有多个可用版本时，需要检查数据。历史条文只作关联线索。

</details>

<details>
<summary><b>调用流式接口</b> · 查看节点事件与最终结果</summary>

服务启动后，在支持 Bash 的终端中执行以下命令。

```bash
curl -N http://127.0.0.1:18766/api/analyze \
  -H 'Content-Type: application/json' \
  -d '{"case_type":"合同纠纷","as_of":"2020-12-31","case_description":"卖方逾期未交货，买方要求解除合同并赔偿损失。","evidence":["买卖合同","催告函"]}'
```

读取每条 SSE 消息的 `data` 字段。图节点事件包含 `node`，庭辩事件包含 `turn`，最终事件包含 `result`。其中 `citations.items` 记录逐条核验原因，`research.documents` 保留候选来源，`review` 汇总待核事项。

页面可导出案件 JSON 和 Markdown 草稿。载入本工作台导出的 JSON 会重新研判、恢复复核笔记，并将状态重置为待复核。

</details>

<details>
<summary><b>扩展本地资源</b> · 法规全文、神经检索与本地模型</summary>

| 环境变量 | 配置 |
| --- | --- |
| `LAW_STATUTES` | 指向 UTF-8 法规清单。正文路径相对于清单所在目录解析。 |
| `LAW_ENCODER` | 指向本地 SentenceTransformer 模型目录，替换 LSA 向量。 |
| `LAW_RERANKER` | 指向本地 CrossEncoder 模型目录，对每个候选输出一个分数。 |
| `LAW_LOCAL_MODEL` | 指定本机 Ollama 已安装的模型名。服务使用 11434 端口，调用异常时回退到规则推演。 |

神经检索需要另装 `sentence-transformers>=4`。法规清单可以放在 `.law-agent/` 下，格式如下。

```json
[{"law":"示例法","file":"example.txt","start":"2020-01-01","end":"","url":"https://example.org/act"}]
```

请准备有权使用的文本，核对来源和生效区间。去掉目录，编、章、节、条标题各占一行，每款独占一行。附加条号暂不支持。导入的同名同条记录会覆盖教学索引中的对应项。

运行完整检索工程时，另行安装 [`requirements.txt`](requirements.txt) 并配置 Neo4j、Milvus 和模型服务。原始案例、完整法条库、模型权重和图谱索引不随仓库分发。

</details>

## 测试与评测

```bash
python -m pytest tests -q
python build_demo.py
```

第一条命令运行回归测试。第二条命令用内置示例重新生成离线回放，运行前需清除上表中的可选配置。重点用例见[工作台测试](tests/test_workbench.py)，涵盖同条号不同法律、版本切换、原文不符、材料不足和 SSE 输出。

[评测数据集](evaluation/datasets/)包含 30 条法条问答、25 条类案检索、25 条多跳问题和 100 条意图标注。完整评测需另配检索服务与模型，测试通过数和数据集规模都不能说明实际办案准确率。

[评测指南](docs/evaluation_guide.md) · [评测入口](evaluation/run_evaluation.py) · [多跳问题示例](docs/multi_hop_test_questions.md)
