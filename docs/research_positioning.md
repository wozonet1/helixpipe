# HelixPipe Research Positioning

> 本文记录 HelixPipe 的研究定位、生态位和长期驱动力。它不是 API 契约，
> 也不是短期实现计划；稳定工程概念仍以 `docs/glossary.md` 和
> `docs/project_structure.md` 为准。

## Core Claim

HelixPipe 不是另一个 GNN 框架、图数据库或通用训练平台。它关注的是：

```text
可信生物医学异构图实验视图的构造、诊断、修复、比较与解释。
```

更具体地说，HelixPipe 的长期定位是：

```text
programmable graph experiment compiler
  + scientific observability plane
```

也就是：用户带来自己的 biomedical relation records、外部资源和声明式实验配置；
HelixPipe 负责编译 canonical identity、typed relation facts、physical graph、
augmentation candidates、task / fold views 和 model-specific export views，并在这个
过程中提供科研级下钻、诊断、checkpoint、fold-specific visibility 和 provenance 查询。

HelixPipe 的泛化能力不来自提前内置所有资源，而来自抽象轴的选择。当前 vocabulary
已经把 identity、relation facts、graph views、protocol visibility、audit evidence 和
export projection 拆成相对稳定的概念；因此，新的 PPI、GO、pathway、disease-gene、
protein function 或 gene perturbation 场景应优先通过 domain package / adapter 接入，
而不是重写 core vocabulary。

它的核心问题不是“如何在给定图上训练一个更强模型”，而是：

```text
模型到底是在什么数据图条件下被训练和评估的？
这些条件是否可信、可复现、可比较、可解释？
```

## Why A Compiler Toolchain

HelixPipe 使用“编译器”描述自己，不只是因为 pipeline 会依次运行多个步骤，而是因为它正在
形成一套以稳定中间表示为核心的实验编译工具链：

```text
用户实验语言
  YAML / preset / Selector / Ontology
        ↓
规范化的中间表示
  PipelineDefinition / ComputationHub / GraphViewDefinition / 产物身份
        ↓
转换动作
  采样 / split / 增强 / 可见性分配 / 修复
        ↓
执行后端
  SQL / DataFrame / DuckDB / 索引 / checkpoint / 产物储存
        ↓
目标输出
  不同模型需要的训练、验证和测试格式
```

这里的“中间表示”指已经脱离用户便利写法、但仍不绑定具体储存和模型格式的核心实验语义。
外部实验协议、CV preset 和少量布尔开关先被展开为不可变 policy 与 PipelineDefinition。
`GraphViewDefinition` 表示某种特定条件下对研究子图的全局只读定义；同一个 per-fold
PipelineDefinition 按 fold_key 实例化，FoldPlan 再以稳定 keyed parallel hub 组织已经成立的
PipelineComputations。这些定义可以被编译为 SQL、内存表查询或其他后端操作，但后端选择不能
改变它们的实验含义。

这套结构中：

- Registry 和 Ontology 提供字段、类型、词汇、层级和主体身份，作用类似类型与符号系统；
- Selector 和外部实验协议构成用户可理解的前端语言；
- PipelineDefinition、ComputationHub、GraphViewDefinition 和查询表达式构成稳定的中间表示；
- component 是拥有策略、转换、迭代和写入责任的编译动作；
- exporter 把已经确定的实验 View 转换成不同模型需要的目标格式；
- Audit 和 diagnostics 提供科研级的执行诊断、来源解释和产物检查。

HelixPipe 必须同时拥有足够的前端和后端边界。如果它只解析用户配置，却把 split、fold、
增强和可见性留给各模型仓库重新解释，实验语义仍会漂移；如果它只提供图储存和查询，
却不理解 cold-start、答案角色、背景可见性和泄露控制规则，就无法保证科研实验的合法性。

这种前后端覆盖不意味着 HelixPipe 要重新实现数据库、图训练框架或完整训练运行时。它拥有
的是领域语义、稳定中间表示、转换责任和后端协议；具体储存、查询优化和模型计算继续交给
SQL 引擎、表式后端、DGL / PyG 和模型仓库。

LLVM 提供了一个有帮助的结构类比：二者都依靠稳定中间表示连接多种前端表达与后端目标。
但 HelixPipe 不是 LLVM 的生物医学复刻。LLVM 编译程序指令，HelixPipe 编译的是模型能够
读取的数据世界、答案集合、实验约束和可追溯产物。这个类比用于解释架构，不作为依赖或
宣传口号。

因此，HelixPipe 的关键边界不是某个固定 pipeline 顺序或 DataFrame 布局，而是：

```text
科研实验语义与具体储存、查询和模型执行之间的可编译契约。
```

## Data-Centric Meaning

在 HelixPipe 中，data-centric 不只是“把数据清洗好”。更深的含义是：

```text
数据图不是固定输入，而是可构造、可诊断、可修复、可比较、可审计的实验对象。
```

因此，HelixPipe 关注的对象包括：

- `FullPhysicalGraph`：record-grounded 的事实底座。
- `DiagnosticsSnapshot`：图资产或图视图的可观测状态。
- `RepairPolicy` / `RepairPlan`：对图视图的可解释干预。
- `GraphViewDelta`：数据图变化的结构化比较。
- `Protocol/Fold-conditioned View`：模型实际可见的数据世界。
- seed / policy metadata：实验条件和调参关系的显式记录。
- training result：在特定数据图条件下的模型表现。

这使得研究问题从“哪个模型分数高”扩展为：

```text
什么样的数据图条件让模型能力成立？
哪些 augmentation、pruning、split、seed 和 provenance 条件解释了模型边界？
```

## Ecological Position

HelixPipe 处在一个夹层生态位：

```text
TDC:
  therapeutic ML datasets / tasks / splits / evaluators / leaderboards

OpenBioLink:
  biomedical KG benchmark construction and link prediction evaluation

DGL / PyG:
  graph learning runtime / backend

Neo4j / graph database:
  graph storage and query backend

large-scale production ML pipeline:
  feature store, training orchestration, monitoring, A/B testing

HelixPipe:
  programmable graph experiment compiler + scientific observability plane
```

TDC 降低使用现成 therapeutic ML tasks 和 datasets 的成本。OpenBioLink 提供已构造的
biomedical KG benchmark 和标准 link prediction evaluation。DGL / PyG 可以训练图模型，
Neo4j 等图数据库可以存储和查询图。

HelixPipe 的位置不同：它关注用户自有 records / resources 如何被编译成受控 graph
experiment views，并导出给上述生态消费。TDC dataset 可以成为 HelixPipe 的输入前端；
OpenBioLink-style triples 可以成为一种导出格式；DGL / PyG graph 可以成为 exporter target。
它们不是 HelixPipe 的直接替代物。

通用图工具可以训练或存储图，但不会自动定义可信 DTI / 生物医学异构图实验视图。
大厂 pipeline 可以承载数据流、特征、训练和在线实验，但它们的第一目标通常是线上
业务指标、系统稳定和迭代效率，而不是离线科学 benchmark 的图视图语义、可审计证据链
和 protocol-conditioned graph construction。

因此，HelixPipe 的护城河不是通用工程平台能力，而是：

```text
domain semantics moat
evaluation protocol moat
scientific evidence moat
observability and control moat
```

这意味着 HelixPipe 的价值不只是“更严谨的数据处理”。它的核心承诺是：用户接入自己的
数据和资源后，可以原生继承 identity normalization、relation typing、split / leakage
policy、augmentation visibility、diagnostics、checkpoint 和 exporter projection，而不是为
每个模型仓库重写一次数据加载和实验协议。

## Why This Is Rare

这个方向不一定讨巧。主流论文激励仍然经常偏向：

- 新模型结构。
- 更大预训练 / foundation model。
- 多模态融合。
- SOTA benchmark。
- 更高跑分。

而 HelixPipe 追问的是：

- 数据图本身是否健康？
- split / fold / augmentation 是否引入隐性泄漏？
- 相似边是在帮助泛化，还是制造 shortcut？
- pruning 是移除噪声，还是删掉困难样本？
- seed 是否参与了 policy tuning？
- 最终模型分数对应的 graph view 条件是什么？

这些问题成本高、不容易包装成单个模型模块，也不保证短期跑分最好看。但它们对生物医学
异构图学习的可信评估非常重要。

## Long-Term Paradigm Anchor

HelixPipe 的长期判断不是“某个具体 GNN 架构会一直流行”，而是：

```text
异构关系结构会长期作为生物医学机器学习的实验对象、证据组织方式和计算资源存在。
```

drug、protein、disease、pathway、assay、文献、结构、序列和实验来源并不是单表样本，
也不只是可以被压缩成 embedding 的孤立对象。它们天然通过不同类型的关系和证据相互绑定。
异构图提供的是这类多实体、多关系、多来源、多模态证据的结构层。

因此，HelixPipe 关注的 split、leakage、edge role、entity / relation eligibility、
provenance、fold visibility 和 task view legality，不是某个 GCN/GAT 实现的附属细节。
只要模型真实利用图结构，这些指标就仍然是实验合法性和结果解释的基础约束。

未来模型形态可能从 message passing GNN 演化为 Graph Transformer、GraphRAG、多模态
graph foundation model，或 foundation model + graph adapter 的混合系统。即使如此，只要
图结构参与检索、编码、message passing、结构位置编码、augmentation 或训练上下文构造，
框架仍然需要回答：

- 哪些关系是 label，哪些关系是 context / retrieval / augmentation evidence？
- 当前 fold 中哪些 node / edge / modality 对模型可见？
- 结构编码、相似性边、预训练 embedding 或多模态属性是否跨 split 泄漏？
- isolated node、degree distribution、component structure 和 relation-type distribution
  是否改变了当前任务的训练条件？
- 同一批底层 facts 如何被投影成合法的 physical、augmented、task 或 export view？

换句话说，HelixPipe 抓住的不是“追一个模型热点”，而是：

```text
关系型数据成为学习对象之后，数据语义和实验合法性必须被显式编译、审计和投影。
```

## Relation To AI4Bio And Foundation Models

如果更多大模型或 AI4Science 组进入生物信息、DTI 或药物发现领域，它们更可能默认采用
model-centric 或 foundation-model-centric 叙事，例如更大模型、更强表征、多模态融合、
zero-shot / few-shot 或生成能力。

这些方向可能与 HelixPipe 间接竞争，但不一定直接竞争。HelixPipe 的问题意识是：

```text
这些模型声称的能力，是在什么 graph view、split protocol、augmentation legality 和
provenance 条件下成立的？
```

也就是说，HelixPipe 可以成为 model-centric 工作的可信实验图构造层和评估解释层。

## Explainability

HelixPipe 的可解释性重点不是替代模型内部解释，而是补全 data-side / graph-side /
experiment-side explainability。

它可以回答：

- 某条预测附近的信息来自哪些数据源和 record。
- 哪些边是原始事实边，哪些是 `derived_by` 某个 augmentation policy 的增强边。
- 某条边在当前 fold / protocol 下是否合法可见。
- 哪些增强候选因 leakage policy 被阻断。
- pruning Component 消费了哪个 MetricComputation、采用什么 policy 和 repair reason 改变了模型可见图。
- 某个 source dataset、edge type、node category 对最终 graph view 和预测表现有什么贡献。

因此：

```text
HelixPipe does not only explain model outputs;
it explains the data conditions under which model outputs become possible.
```

## Long-Term Vision

长期来看，每次固定 seed、固定 fold、固定 policy 的 graph view run 都可以成为一条
meta-analysis 样本：

```text
(graph diagnostics, augmentation policy, pruning policy, fold protocol)
  -> model performance
```

这可以支持更进一步的问题：

- 什么样的 graph diagnostics 条件对应更稳定的 DTI 预测？
- 哪些 augmentation 在 CV2 / CV3 / CV4 下仍然合法且有效？
- graph health metrics 与模型方差、错误模式或泛化边界之间有什么关系？
- 是否可以学习或推荐更好的 pruning / augmentation policy？

这个愿景不应成为近期实现负担。它的价值在于说明 HelixPipe 的 data-centric 路线不是简单
工程洁癖，而是在把数据图构造过程本身变成可研究、可比较、可解释的对象。

## Practical Discipline

为了避免愿景膨胀，HelixPipe 的近期实现应保持克制：

- 先服务真实 pipeline step，而不是一次性实现完整理想系统。
- 每个新对象都要明确它是 artifact、diagnostics、repair、delta、task view 还是 exporter adapter。
- Full graph 作为事实底座，protocol / fold-specific 控制优先通过 view / mask / repair plan 表达。
- MetricResult 应成为 graph structure 计算值的 SSOT；Diagnostics 只组织最终观察结果。Repair/prune
  若改变主干，应由 Component 显式消费 MetricComputation 作为 policy evidence。
- Exporter 只做训练运行适配，不拥有实验设计。

核心目标始终是：

```text
构造可信、可诊断、可修复、可比较、可解释的生物医学异构图实验视图。
```
