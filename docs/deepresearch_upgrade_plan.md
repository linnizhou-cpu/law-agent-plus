# Legal RAG × DeepResearch 模块升级方案

> 作者：架构设计  
> 日期：2026-04-21  
> 版本：v1.0.0

---

## 一、调研结论：选型推荐

### 1.1 候选方案对比

| 维度 | 字节跳动 DeerFlow | 阿里 Qwen-Agent |
|:--|:--|:--|
| GitHub Stars | ⭐ 63.2k | ⭐ 16.1k |
| License | MIT | Apache-2.0 |
| 核心框架 | **LangGraph + LangChain** | 自研 Agent 框架 |
| 语言 | Python 69% + TypeScript 19% | Python 91% |
| 推理模型 | 模型无关（推荐 Doubao/DeepSeek/Kimi） | **Qwen 系列原生优化** |
| Sub-Agent | ✅ 原生支持并行 Sub-Agent | ❌ 单线程链式 |
| 沙箱执行 | ✅ Docker / K8s 隔离沙箱 | ✅ Docker 隔离（Code Interpreter） |
| 长期记忆 | ✅ 跨会话持久化记忆 | ❌ 会话内记忆 |
| MCP 工具协议 | ✅ 完整 MCP Server 支持 | ✅ MCP 支持 |
| RAG 集成 | 外部工具挂接 | ✅ 原生 RAG 支持（含超长文档） |
| 与本项目兼容性 | **⭐⭐⭐ 完全兼容（均用 LangGraph）** | ⭐⭐ 需适配 |

### 1.2 选型决策

**推荐以字节跳动 DeerFlow v2.0 的架构模式为主要参考**，原因如下：

1. **同技术栈**：本项目已基于 LangGraph 构建多智能体图（`LegalRAGGraph`），DeerFlow 同样基于 LangGraph，迁移成本极低；
2. **Sub-Agent 并行**：当前项目最大瓶颈是多跳推理（multi-hop）的串行检索，DeerFlow 的 Sub-Agent 并行架构可直接解决；
3. **Skills 机制**：DeerFlow 的技能模块化设计（SKILL.md）与本项目 `agents/` 目录的 prompt 管理模式高度吻合；
4. **Qwen 模型兼容**：本项目使用 `qwen-plus`，DeerFlow 对 OpenAI 兼容 API 均支持，无需替换 LLM。

同时，参考 **阿里 Qwen-Agent 的 DeepPlanning Benchmark 评测体系**，用于改进本项目的多跳推理评测框架。

---

## 二、现有项目架构分析

### 2.1 当前架构（简化）

```
用户查询
   │
   ▼
SupervisorAgent  ←──────────────────┐
   │ 路由                           │
   ▼                               │
AnalysisAgent                      │
（实体抽取 + 复杂度判断）            │
   │                               │
   ▼                               │
RetrievalAgent                     │
（Milvus向量检索 + Neo4j图检索）    │
   │                               │
   ▼                               │
GenerationAgent ──────────────────→ END
（Qwen-Plus 生成回答）
```

### 2.2 现有技术栈

| 组件 | 技术 |
|:--|:--|
| 多智能体编排 | LangGraph StateGraph |
| 向量检索 | Milvus + BGE-small-zh-v1.5 (dim=512) |
| 图检索 | Neo4j（最大深度3，多跳最多50节点） |
| LLM | qwen-plus（阿里云 DashScope） |
| 记忆 | `memory/` 目录（短期+长期+存储） |
| 评测 | `evaluation/` 目录，含 multi_hop_qa.json（25题） |

### 2.3 现有瓶颈

1. **多跳推理串行**：Supervisor → Analysis → Retrieval → Generation 全串行，复杂问题响应慢；
2. **无自主 Sub-Task 分解**：无法将复杂法律问题拆分为并行子任务；
3. **缺乏深度研究能力**：当前只做单次检索，无迭代式深度检索（搜索→分析→再搜索）；
4. **无网络/外部知识扩展**：检索局限于本地向量库和图数据库，缺乏外部法规库联网能力；
5. **记忆模块未与 Agent 深度集成**：`memory/` 存在但各 Agent 未充分利用跨会话知识。

---

## 三、DeepResearch 模块设计方案

### 3.1 升级后架构

```
用户查询（复杂法律问题）
   │
   ▼
┌─────────────────────────────────────┐
│          DeepResearch Planner        │  ← 新增核心模块
│  （问题拆解 → 子任务规划 → 迭代控制）  │
└──────────────┬──────────────────────┘
               │ 分解为 N 个子任务
       ┌───────┼───────┐
       ▼       ▼       ▼
  SubAgent1 SubAgent2 SubAgent3   ← 并行执行（参考 DeerFlow Sub-Agents）
  法条检索  案例检索  理论分析
       │       │       │
       └───────┴───────┘
               │ 合并中间结果
               ▼
      ┌─────────────────┐
      │  Research Cycle  │  ← 迭代深化（最多 N 轮）
      │  （覆盖度评估）  │
      └────────┬────────┘
               │ 研究完整 or 达到轮次上限
               ▼
       GenerationAgent          ← 现有模块增强
       （深度报告生成）
               │
               ▼
          最终答案 + 推理链 + 引用来源
```

### 3.2 新增模块清单

```
deepresearch/
├── __init__.py
├── planner.py              # 研究规划器：问题拆解、子任务调度
├── research_coordinator.py # 研究协调器：迭代控制、覆盖度评估
├── sub_agent_runner.py     # Sub-Agent 并行执行引擎
├── knowledge_synthesizer.py# 知识合成：多源结果融合
├── coverage_evaluator.py   # 覆盖度评估：判断是否需要继续检索
└── prompts/
    ├── __init__.py
    ├── planner_prompts.py  # 规划器 Prompt
    └── synthesis_prompts.py# 合成器 Prompt
```

---

## 四、核心实现方案（参考 DeerFlow 设计）

### 4.1 DeepResearch Planner（问题拆解器）

**设计来源**：参考 DeerFlow 的 `lead_agent` + 任务分解机制

```python
# deepresearch/planner.py

class DeepResearchPlanner:
    """
    法律深度研究规划器
    将复杂法律问题拆解为可并行执行的子检索任务
    
    参考：DeerFlow lead_agent 的任务分解模式
    """
    
    def plan(self, query: str, hop_count: int) -> List[ResearchTask]:
        """
        Args:
            query: 用户法律查询
            hop_count: 推理深度（2跳/3跳）
        Returns:
            子任务列表，每个子任务独立可并行
        """
```

**子任务类型**：

| 子任务类型 | 对应现有检索模块 | 并行度 |
|:--|:--|:--|
| `provision_lookup` | MilvusLegalIndexModule（法条精确检索） | 高 |
| `case_search` | MilvusLegalIndexModule（案例语义检索） | 高 |
| `graph_hop` | GraphLegalRetrievalModule（多跳图检索） | 中 |
| `concept_reasoning` | GenerationAgent（概念推理） | 低 |
| `cross_reference` | 法条交叉引用分析 | 中 |

### 4.2 Sub-Agent 并行运行器

**设计来源**：参考 DeerFlow Sub-Agents 的并行执行机制

```python
# deepresearch/sub_agent_runner.py

class SubAgentRunner:
    """
    并行 Sub-Agent 执行引擎
    
    参考 DeerFlow: Sub-agents run in parallel when possible,
    report back structured results
    """
    
    async def run_parallel(
        self, 
        tasks: List[ResearchTask],
        max_parallel: int = 3
    ) -> List[ResearchResult]:
        """并行执行多个检索子任务，使用 asyncio.gather"""
```

**与 LangGraph 集成**：在现有 `legal_rag_graph.py` 中增加并行分支节点：

```python
# workflows/legal_rag_graph.py 改动

graph.add_node("deep_research_planner", planner_node)
graph.add_node("sub_agent_runner", parallel_runner_node)   # 并行执行
graph.add_node("knowledge_synthesizer", synthesizer_node)  # 合并结果

graph.add_conditional_edges(
    "analysis",
    route_to_deep_research_or_standard,  # 简单查询走原有流程，复杂查询走 DeepResearch
    {
        "deep_research": "deep_research_planner",
        "standard": "retrieval"
    }
)
```

### 4.3 迭代研究循环（参考 DeerFlow 的 Context Engineering）

**设计来源**：DeerFlow 的 Summarization + 迭代深化机制

```python
# deepresearch/research_coordinator.py

class ResearchCoordinator:
    """
    研究协调器，控制迭代式深度研究
    
    迭代逻辑：
    1. 执行第一轮 Sub-Agent 检索
    2. 评估覆盖度（CoverageEvaluator）
    3. 若覆盖不足，生成补充检索任务
    4. 执行补充检索（最多 max_cycles 轮）
    5. 合并所有结果，交给 GenerationAgent
    """
    
    max_cycles: int = 3  # 最大研究轮次（防止无限循环）
```

### 4.4 知识合成器（参考 Qwen-Agent 的 RAG 聚合）

```python
# deepresearch/knowledge_synthesizer.py

class KnowledgeSynthesizer:
    """
    多源法律知识合成
    
    参考 Qwen-Agent 超长文档 RAG 方案（parallel_doc_qa.py）
    将多个 Sub-Agent 的检索结果合并，消除冗余，构建推理链
    """
    
    def synthesize(
        self,
        results: List[ResearchResult],
        original_query: str
    ) -> SynthesizedKnowledge:
        """
        合并多源检索结果：
        - 法条 → 按编章条顺序排列
        - 案例 → 按相关度 + 时间排序
        - 推理链 → 构建 reasoning_path
        """
```

---

## 五、与现有模块集成

### 5.1 LangGraph 状态扩展

修改 `state/legal_state.py`，新增 DeepResearch 相关字段：

```python
# state/legal_state.py 新增字段

class LegalState(TypedDict):
    # ... 现有字段不变 ...
    
    # DeepResearch 新增字段
    research_mode: str           # "standard" | "deep_research"
    research_tasks: List[dict]   # 子任务列表
    research_cycles: int         # 当前研究轮次
    research_results: List[dict] # 各轮次检索结果
    coverage_score: float        # 覆盖度评分 [0, 1]
    reasoning_chain: List[str]   # 推理链步骤
```

### 5.2 路由逻辑升级

修改 `workflows/conditional_routing.py`，增加深度研究路由判断：

```python
def route_from_analysis(state: LegalState) -> str:
    """
    分析完成后的路由：
    - 简单查询（hop_count <= 1）→ 原有 retrieval
    - 复杂查询（hop_count >= 2）→ deep_research_planner
    """
    hop_count = state.get("query_complexity", {}).get("hop_count", 1)
    if hop_count >= 2 or state.get("research_mode") == "deep_research":
        return "deep_research_planner"
    return "retrieval"
```

### 5.3 记忆模块集成（参考 DeerFlow 长期记忆）

DeerFlow 的核心设计：**跨会话持久化记忆，记录用户研究偏好和累积知识**

升级 `memory/memory_manager.py`，新增研究知识缓存：

```python
# memory/memory_manager.py 新增

class DeepResearchMemory:
    """
    深度研究记忆管理
    
    参考 DeerFlow Long-Term Memory：
    - 缓存高频法条的检索结果（减少重复检索）
    - 记录成功的推理路径（复用于相似查询）
    - 存储用户偏好（如偏好案例引用 vs 理论分析）
    """
    
    def cache_research_result(self, query_hash: str, result: dict) -> None: ...
    def get_cached_result(self, query_hash: str) -> Optional[dict]: ...
    def record_reasoning_path(self, path: List[str], success: bool) -> None: ...
```

---

## 六、评测体系升级

### 6.1 参考 Qwen-Agent DeepPlanning Benchmark

阿里 Qwen-Agent 于 2026.01.27 开源了 DeepPlanning Benchmark（专注多步规划评测），核心指标：

| 评测维度 | 指标 | 说明 |
|:--|:--|:--|
| 规划准确率 | Planning Accuracy | 子任务分解是否正确 |
| 步骤覆盖率 | Step Coverage | 推理路径的完整度 |
| 最终答案质量 | Answer Quality | F1 + 关键词覆盖 |
| 多跳推理成功率 | Multi-hop Success | 2跳/3跳问题的成功率 |

### 6.2 现有评测数据集复用

项目已有 `evaluation/datasets/multi_hop_qa.json`（25题，15道2跳+10道3跳），可直接用于 DeepResearch 模块的性能对比评测：

```python
# evaluation/run_deepresearch_evaluation.py（新增）

class DeepResearchEvaluator:
    """
    DeepResearch 模块专项评测
    
    评测指标：
    1. 多跳推理成功率（vs 原有串行检索）
    2. 平均研究轮次（反映迭代深化效率）
    3. 推理链完整度（reasoning_path 覆盖率）
    4. 响应时间对比（并行 vs 串行）
    """
```

**预期验证目标**：

DeepResearch 的专项评测不在文档中固化历史数值，统一通过
`evaluation/run_deepresearch_evaluation.py` 在当前模型、索引和数据库环境下运行生成。
重点观察以下维度：

| 指标 | 说明 |
|:--|:--|
| 2跳/3跳推理成功率 | 对比 Naive RAG、GraphRAG 和 DeepResearch 的多跳问题完成情况 |
| 推理链完整度 | 检查 reasoning_path 是否覆盖题目期望的关键法条、案例和关系链 |
| 平均研究轮次 | 观察 CoverageEvaluator 是否能减少无效补充检索 |
| 响应时间 | 对比并发子任务与串行检索的端到端耗时 |

---

## 七、实施计划

### Phase 1：基础框架搭建（1周）

- [ ] 创建 `deepresearch/` 目录，搭建基础类结构
- [ ] 扩展 `state/legal_state.py`，新增 DeepResearch 状态字段
- [ ] 实现 `DeepResearchPlanner`（基于现有 AnalysisAgent 外层封装）
- [ ] 修改 `workflows/conditional_routing.py`，接入路由判断

### Phase 2：Sub-Agent 并行化（1周）

- [ ] 实现 `SubAgentRunner`（asyncio 并行执行，封装现有检索工具）
- [ ] 修改 `workflows/legal_rag_graph.py`，新增并行执行节点
- [ ] 集成到 LangGraph StateGraph，保证状态传递正确
- [ ] 单元测试：`tests/test_deepresearch_runner.py`

### Phase 3：迭代研究 + 知识合成（1周）

- [ ] 实现 `ResearchCoordinator`（迭代控制，最大3轮）
- [ ] 实现 `KnowledgeSynthesizer`（多源结果合并去重）
- [ ] 实现 `CoverageEvaluator`（覆盖度打分，触发补充检索）
- [ ] 升级 `GenerationAgent`，接入合成后的结构化知识

### Phase 4：记忆集成 + 评测（1周）

- [ ] 升级 `memory/memory_manager.py`，新增研究知识缓存
- [ ] 开发 `evaluation/run_deepresearch_evaluation.py`
- [ ] 在 `multi_hop_qa.json` 上运行对比评测
- [ ] 生成评测报告，更新 README.md

---

## 八、核心依赖变更

`requirements.txt` 需新增：

```txt
# DeepResearch 新增依赖
asyncio-throttle>=1.0.2    # 并行速率控制
aiohttp>=3.9.0              # 异步 HTTP（可选，外部法规库检索）
# 以下为可选（若接入 DeerFlow 完整沙箱）
# langgraph-sdk>=0.1.0     # 已有依赖
```

> **注意**：不引入 DeerFlow 的完整前后端（TypeScript/Docker 沙箱），只借鉴其架构设计模式，以最小化改动集成到现有 Python 项目。

---

## 九、风险与应对

| 风险 | 可能性 | 影响 | 应对措施 |
|:--|:--:|:--:|:--|
| 并行 Sub-Agent 增加 API 调用成本 | 高 | 中 | 加入 LRU 缓存，相同查询复用结果 |
| 迭代研究轮次失控（无限循环） | 低 | 高 | 硬编码 `max_cycles=3` 上限 |
| LangGraph 状态图改动影响现有功能 | 中 | 高 | 新路由分支独立，不修改现有节点逻辑 |
| Qwen-plus API 并发限制 | 中 | 中 | Sub-Agent 限流，`max_parallel=3` |
| 评测数据集不足（仅25题） | 高 | 低 | Phase 4 扩充评测集至100题 |

---

## 十、参考资料

| 资料 | 地址 |
|:--|:--|
| ByteDance DeerFlow（字节跳动开源） | https://github.com/bytedance/deer-flow |
| DeerFlow 架构文档 | https://github.com/bytedance/deer-flow/blob/main/backend/CLAUDE.md |
| Alibaba Qwen-Agent（阿里开源） | https://github.com/QwenLM/Qwen-Agent |
| Qwen-Agent DeepPlanning Benchmark | https://qwenlm.github.io/Qwen-Agent/en/benchmarks/deepplanning/ |
| Qwen-Agent 超长文档 RAG | https://github.com/QwenLM/Qwen-Agent/blob/main/examples/parallel_doc_qa.py |
| LangGraph 官方文档 | https://langchain-ai.github.io/langgraph/ |
| 本项目多跳推理测试集 | evaluation/datasets/multi_hop_qa.json |

---

> **总结**：以字节跳动 DeerFlow v2.0 的 Sub-Agent 并行架构 + 迭代研究机制为核心参考，结合阿里 Qwen-Agent 的 RAG 优化策略，在不替换现有 LangGraph/Qwen-plus/Milvus/Neo4j 技术栈的前提下，通过新增 `deepresearch/` 模块实现法律深度研究能力升级，重点解决当前多跳推理的串行瓶颈和覆盖度不足问题。
