# 评测与回归测试说明

本文档说明项目保留的评测框架、数据集和运行方式。仓库不提交历史评测输出文件，避免不同 LLM、数据库、索引版本和运行环境下的指标口径混淆。

## 1. 评测目标

评测体系围绕法律 Agent 的四类能力展开：

| 能力 | 关注点 | 对应模块 |
| --- | --- | --- |
| 法条问答 | 法条召回、事实准确性、引用可追溯 | `provision_qa.json` |
| 案例检索 | 类案召回、裁判规则覆盖 | `case_qa.json` |
| 多跳推理 | 法条、案例、案由、关键词之间的关联推理 | `multi_hop_qa.json` |
| 意图路由 | 查询类别识别、检索策略选择 | `intent_labels.json` |

## 2. 数据集

路径：`evaluation/datasets/`

| 文件 | 样本数 | 用途 |
| --- | ---: | --- |
| `provision_qa.json` | 30 | 法条查询与解释 |
| `case_qa.json` | 25 | 案例检索与裁判规则总结 |
| `multi_hop_qa.json` | 25 | 2-hop / 3-hop 多跳推理 |
| `intent_labels.json` | 100 | 查询意图与检索策略评估 |

QA 数据包含 `question`、`ground_truth`、`difficulty`、`hop_count`、`expected_strategy` 等字段；意图识别数据包含 `true_category` 和 `true_strategy`。

## 3. Baseline

路径：`evaluation/baselines/naive_rag.py`

Naive RAG 用作对照组：

| 维度 | Naive RAG | Legal Agent / GraphRAG |
| --- | --- | --- |
| 检索方式 | 纯向量检索 | 向量检索 + 图谱检索 + 策略路由 |
| 路由 | 固定策略 | 意图识别后动态选择 |
| 多跳推理 | 不支持 | 支持法条、案例、案由、关键词关系扩展 |
| 输出校验 | 无 | 引用校验、证据缺口、完整性检查 |

## 4. 指标模块

路径：`evaluation/metrics/`

- `accuracy_evaluator.py`：使用 LLM-as-Judge，从相关性、完整性、事实准确性三个维度评分。
- `hallucination_detector.py`：拆分回答中的事实声明，检查是否能被标准答案或检索上下文支撑，并结合规则检测错误法条号。
- `intent_evaluator.py`：评估查询类别和检索策略是否命中标注。
- `performance_profiler.py`：统计查询分析、向量检索、图检索、结果融合、生成等阶段耗时与 token 消耗。

## 5. 运行方式

### 自动化测试

```bash
python -m pytest tests -q
```

### 端到端评测

评测依赖 Neo4j、Milvus 和 LLM API：

```bash
python evaluation/run_evaluation.py
```

评测结果默认输出到 `evaluation/results/`，该目录已加入 `.gitignore`，不作为仓库固定指标提交。

## 6. 面试解释口径

可以这样描述：

> 项目建设了覆盖法条问答、案例检索、多跳推理和意图识别的评测集，并实现 Naive RAG baseline、LLM-as-Judge 准确率评估、幻觉检测、意图路由评估和性能统计。仓库保留评测框架和数据集，具体指标由当前模型、数据库和索引版本在本地运行生成。

这样能说明项目具备评测意识和工程闭环，同时避免把不可复现的历史结果当作固定结论。
