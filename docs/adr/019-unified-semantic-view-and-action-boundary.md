### **ADR-019: 确立统一语义 View、后端查询编译与动作写入边界**

**状态：** 部分由 ADR-024、ADR-029 与 ADR-032 取代；由 ADR-023、ADR-030 补充
（Partially superseded by ADR-024, ADR-029, and ADR-032; amended by ADR-023 and ADR-030）

**仍然有效：** 统一 query compiler / backend mechanics、Selector 与完整查询职责分离、
Definition -> bound Computation -> Result 分层、只读查询与 owning Component 写动作分离，以及
领域查询语义不绑定具体 DataFrame / SQL / storage backend。

**已不再有效：** Audit 与 graph query 共用同一个领域 `View`、普通主体集合也属于 GraphView、
MetricDefinition 在公式内部选择主体，以及 Pack 外部直接依赖内部 MetricComputationID。

**日期：** 2026-07-13

**Awareness basis：**

- Governing: computation-aware
- Supporting: biology-aware、graph-aware、experiment-aware
- Recorded as: decision-time reasoning；2026-07-17 的修订把 Definition、bound Computation 与
  Result 的关系纳入同一推导。

**对更早 ADR 的修订关系：** 本文部分取代 ADR-014 的固定 split component / Step 结果边界、
ADR-015 的 View / Metric / diagnostics snapshot 边界、ADR-016 的固定 split action 形状，以及
ADR-018 中 Definition 绑定具体冻结图和 FoldPlan 组织 Definitions 的回答。

**修订：** 2026-07-17。GraphViewDefinition 是可复用只读规则，由 GraphViewComputation 绑定具体
数据世界；FoldPlan 收敛为组织 per-fold PipelineComputations 的 parallel dependency hub，
cross-fold binder 先展开 children，再绑定给不认识 FoldPlan 的 Metric；QueryView 与 owning
Component 产生的 Data World Derivation 保持分离。

**后续取代：** [ADR-024](024-graph-view-metric-formula-and-audit-query-boundary.md) 保留本文的
统一 query compiler、Selector 编译、backend mechanics、Definition / bound Computation 分层与
只读 action 边界；取代 Audit 与 graph query 共享同一个领域 `View` 对象、普通主体集合也属于
GraphView，以及 Metric 公式内部可以继续选择主体的回答。当前 Audit 使用 `AuditQuery`；
GraphView 只表示端点闭合的图统计总体；MetricFormula 的当前形式 receiver 与实际 View binding
规则由下面的 ADR-032 进一步取代。以下正文保留当时决定，不据此倒灌改写。

**后续取代：** [ADR-029](029-metric-pack-and-domain-scoped-computation-composition.md) 保留本文的
MetricComputation 内部 DAG 与 evidence dependency；进一步确认 DiagnosticPack 是 Pack 外部的
公共执行、引用与 checkpoint 边界。以下正文中下游直接依赖内部 MetricComputationID 的宽泛表述
不再作为当前公共边界。

**后续取代：**
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 保留统一 query
mechanics、Definition -> bound Computation -> Result 与只读 / 写入分离；将当前图范围声明改称
GraphScopeDefinition，并取代 Formula 消费独立集合 / 上游 Metric outputs 的回答。Formula 当前
声明一个形式 GraphView receiver，自身不绑定具体 Data 或 GraphViewComputation；实际输入
GraphView 由 MetricComputation application 绑定，标准 value 运算由 Result Algebra 承担。

**后续补充：** [ADR-030](030-pack-projection-and-comparison-boundary.md) 保留本文的只读 Projection
与 MetricResult 丰富证据边界；进一步确认双 Pack Comparison 只是 experiment-aware 元 Projection，
不自动执行 subject alignment 或可计算 Delta。

**后续补充：** [ADR-023](023-layer-modes-scope-transitions-and-task-projections.md) 保留本文的
统一 View 核心、Definition / bound Computation 分层和 per-fold 命名 View；进一步固定
LayerMode 在具体 GraphViewComputation 绑定、usage role 来自 owning result 的命名位置、共同
assignment 保证 View partition，以及 owning Pipeline 固定下游模型输入 View 时才建立
Committed Scope Transition（本文正文旧称 Scope Relation）。ADR-023 同时补充只读 Query Scope
Transition。本文正文保留当时表述，不据此倒灌改写。

#### **背景 (Context)**

HelixPipe 当前同时出现了两类只读查询需求：

1. 用户通过审计摘要或 `AuditView`（审计视图）查询 `AuditFact`（审计事实），追问某个
   component（组件）对某个实体或关系
   做了什么、为什么这样做。
2. 采样、划分、增强和修复等图算法需要从物理图、研究子图、fold View 或其他图状态中
   选择本轮输入，再由组件执行计算并产生新的图状态或实验产物。

本文沿用少量项目专有名词：`View` 指只读的“视图查询”；`Selector` 指选择实体或关系的
“主体选择器”；`Component` 指拥有一个完整动作责任的“组件”；`policy` 指组件持有的
“策略规则”；`backend` 指真正保存和查询数据的“后端”。后文保留这些英文名，是为了与
现有代码和其他 ADR 对应，不表示它们是另一套概念。

早期讨论容易把这两类视图理解成两套独立系统：审计视图面向解释，算法视图面向算法。
进一步分析后，我们确认它们的底层本质相同：二者都是对后端数据的只读语义
查询。它们的主要差异是查询对象、上下文字段和结果用途，而不是查询机制本身。

HelixPipe 长期可能把审计事实、实体、关系、图状态、fold 归属、可见性和增强来源保存到
真实数据库或表式后端。用户和组件不应直接依赖具体 DataFrame（内存数据表）、表名、
列名或手写 SQL（数据库查询语句）。系统需要一层稳定的领域查询语言，把主体选择器、
图上下文、实验上下文和只读操作编译为 SQL 或其他后端查询。

这与 ADR-017 的定位一致：HelixPipe 的生态位不是替代 SQL、数据库或图计算框架，而是
连接科研关系数据、图实验语义与底层执行后端。

#### **决策 (Decision)**

HelixPipe 将建立统一的 **语义 View 查询层**。

`View` 表示一份只读、可组合、可重放的领域查询定义。它描述“从哪个图状态或事实集合中，
按什么主体、上下文和只读操作取得什么结果”，但不直接新增、删除或修改底层数据。

View 的目标执行路径是：

```text
用户 / Component
  -> Selector + View 定义
  -> View 编译器
  -> SQL / 后端查询计划
  -> 后端存储
  -> 只读结果集
```

SQL 是重要的目标执行语言，但不是上层语义本身。当前实现可以先使用 DataFrame、内存索引
或其他后端；上层 View 不应依赖某个具体数据库产品。

##### **1. AuditView 与 AlgorithmView 共享同一个 View 核心**

`AuditView` 和面向算法的 View 不建立两套平行查询体系。

- `AuditView` 主要查询 AuditFact、AuditEvent、component context、run context 和相关 producer
  Computation ancestry，用于解释、汇总、下钻和追溯。
- 面向算法的 View 主要查询 entity、relation、edge、graph state、研究子图成员、fold
  membership、role、visibility 和 augmentation provenance，用于向 sample、split、
  augmentation、repair 或 diagnostics 提供只读输入。

二者共享：

- Selector 主体语言；
- View 组合与查询执行框架；
- 后端 schema 编译边界；
- 图状态、运行和实验上下文坐标；
- 只读不变性。

二者可以提供不同的便捷入口、默认投影和允许字段，但这些差异建立在同一个 View 查询核心
之上。

##### **2. Selector 是共享的主体语义，不承担完整查询职责**

`EntitySelector` / `RelationSelector` 继续作为跨 audit、graph、task、export 和 backend
使用的主体选择语言。

Selector 回答“查询的实体或关系是谁”，其稳定字段应描述主体身份和关系语义，例如：

```text
EntitySelector:
  auth_ids, node_types, node_categories, sources

RelationSelector:
  source, target, relation_types, sources, directed
```

同一个 EntitySelector 可以用于：

- 查询作用于某个实体的 AuditFact；
- 查询某个图状态中的实体与关系；
- 作为邻域查询的起点；
- 选择 exporter 输出对象。

Selector 不承担 fold、train/eval role、visibility、graph version、hop count、degree 或
augmentation run 等上下文和图操作语义。这些条件属于 View 的图上下文、实验上下文或
只读操作。

因此，View 查询可以理解为：

```text
View Query
  = Subject Selector
  + Graph Context
  + Task / Experiment Context
  + Read-only Operation
  + Projection
```

具体 Context 和邻域子图 API 的字段形状留待后续设计，不在本 ADR 中提前固定。

##### **2.1 图结构条件是绑定 View 的选择表达，不扩张 SubjectSelector**

`EntitySelector` / `RelationSelector` 描述的是可以跨 audit、graph、task 和 export 复用的
biological subject。degree、hop、neighborhood、component membership 或其他图结构属性则
取决于当前参考图，不能成为主体自身的稳定字段。

因此，长期 View 查询语言应允许一类独立的、绑定参考 View 的图结构条件表达。它可以暂时
理解为 graph predicate / structural selector，但本 ADR 不固定最终名称。它不进入
`SubjectSelector = EntitySelector | RelationSelector`，也不能脱离 View 独立执行。

图结构条件至少需要显式保留：

- 计算属性所依据的 reference View；
- 参与计算的实体与关系范围；
- 有向性、多重边、权重或其他会改变图解释的必要参数；
- 先计算结构属性、再筛选主体的执行顺序。

例如，`degree >= 5` 必须解释为“在指定 reference View 和关系范围中计算 degree，再从候选
主体中选择满足条件的实体”。筛选产生的新 View 默认不反向改变本次 degree 的参考范围；
需要反复重算直到收敛的剪枝属于另一个显式算法或动作，不能隐藏在普通选择表达中。

对已登记事实字段的条件，例如 similarity score、affinity 或 evidence threshold，继续由
SubjectSelector 字段逻辑表达；依赖当前图结构才能得到的 degree、hop、component 等条件由
View 的图结构表达负责。二者可以在同一个 View 查询中组合，但保持不同的类型和执行语义。

##### **3. Definition 声明全集要求，Computation 绑定具体全集**

HelixPipe 将把“在某种实验条件下可以读取研究子图中的什么”表达为不可变的条件图
View。框架内保存这一定义的核心对象命名为 `GraphViewDefinition`。它不是一份实际节点表
或边表，而是一份可组合、可解释、可编译的只读查询定义。

`GraphViewDefinition` 不是可单独执行的数据对象。具体 `GraphViewComputation` 同时绑定作为
Data 的 graph-producing producer ComputationID、作为 Context 的当前
SequentialComputationHubID、Definition、semantic config 和必要实现条件。执行结果由该
ComputationID 索引；
`GraphViewResult` 与可持久化 `GraphViewArtifact` 只是 ResultRecord 的读取面和 storage binding，
不形成供下游依赖的第二套逻辑身份。

Definition 保存有类型的查询规则、返回对象类型、Registry / Ontology / expression semantics 版本，
以及对查询全集的要求，但不绑定某个具体 FrozenResearchGraph、fold 或 backend payload。每个
`GraphViewComputation` 必须绑定明确的具体查询全集。这个全集至少由以下身份共同确定：

- 输入研究子图或其他基础产物的固定版本；
- Registry（注册表）的版本，用于确定已登记的主体、字段和值；
- Ontology（本体系统）的版本，用于确定类型、关系词汇、层级和别名；
- 当前 View 查询的对象类型，例如实体、关系、特征或完整图输入。

因此，取反不能表示没有范围的全局 `NOT`。它必须解释为“在这个已绑定的全集中，排除
满足某个条件的对象”。例如：

```text
research_graph_entities - test_entities
allowed_test_background - test_targets
```

Registry 和 Ontology 使 Definition 的字段逻辑可以机械解释，但它们提供的“字段取值全集”和“已登记
主体全集”不自动等同于当前实验的“研究子图全集”。View 必须显式保留这个范围差异。

长期 View 查询语言采用两层组合：

```text
Selector 表达式：
  对已登记字段和主体条件执行与、或、非

View 表达式：
  在明确的基础 View 上执行并集、交集、差集和引用组合
```

Selector 是 View 的叶子条件，不承担完整 View 的上下文和集合组合。View 的集合运算必须
带有类型；实体集合不能直接与关系集合做差，完整图 View 应通过领域方法组合实体、关系、
特征和派生资产，并检查可见关系的端点是否完整。

这些表达式保存为不可变的查询表达式树，再由机械 capability 编译为 SQL、DataFrame
查询或其他后端操作。该 capability 只负责字段验证、Registry / Ontology 展开、类型检查、
表达式规范化和后端编译，不拥有实验策略或数据写入责任。

完整 DSL（声明式查询语言）的具体语法现在不实现，但上述有类型、绑定全集、可以解释和
可以跨后端编译的方向是长期契约，不只是保留的一种候选方案。

##### **4. FoldPlan 是组织 per-fold PipelineComputations 的并行依赖 hub**

外部实验协议、YAML 配置和 CV preset 是帮助用户声明实验的便利接口。它们应先展开默认值、
模板和布尔开关，并通过 dry-run（只预览、不提交）向用户展示最终语义；解析完成后，框架
内部先由同一个 `FoldTaskGraphPipelineDefinition` 按稳定 fold_key 建立多个独立
PipelineComputation，不要求后续 component 继续理解原始 preset。

`FoldPlan` 不内嵌实际节点表或关系表，也不执行 split。它是一个 thin
`ParallelComputationHub`（并行计算依赖汇合点），保存稳定 keyed mapping：

```text
FoldPlan
  fold_0 -> FoldTaskGraphPipelineComputationID
  fold_1 -> FoldTaskGraphPipelineComputationID
  fold_2 -> FoldTaskGraphPipelineComputationID
```

不能把所有 folds 塞进一个 PipelineResult：每个 fold 都是可以独立恢复、消费、失效和重算的完整
TaskGraph artifact；合并后，单个 fold 变化会迫使整个 bundle 失效，checkpoint 与下游消费边界也
过粗。反过来，各 fold 的动作语义相同，不需要复制多个 PipelineDefinition。因此，框架保存一个
FoldTaskGraphPipelineDefinition，并按 fold_key 实例化多个 PipelineComputations。

keyed mapping 的 list / 展示顺序不进入身份。任一 child 改变会改变 FoldPlanID，但未改变的 child
仍可复用。FoldPlan 不是 Pipeline 或 Computation，没有 Result / checkpoint；fold child 依赖共同
FrozenResearchGraph、split assignment、fold_key 和自身 action / policy，不反向依赖 FoldPlan。

每个 per-fold PipelineResult 可以暴露具有明确字段语义的 `GraphViewDefinition`，例如
`train_inputs`、`train_targets`、`validation_inputs`、`validation_targets`、`test_inputs` 和
`test_targets`。实体或关系的角色仍由它属于哪些命名 View 推导，不要求逐行复制全局角色表。

如果 split assignment 必须一次全局求解，可以建立共享 `SplitAssignmentComputation`，每个 fold
Pipeline 依赖它和自身 fold_key。seed 来自外部 seed policy、master seed、fold_key、随机用途和
版本化固定派生规则；FoldPlan 不向 child 临时注入 seed。

跨 fold 数量、重叠、波动和约束汇总由独立 MetricComputation 计算。Diagnostics binder / orchestrator
先展开 FoldPlan 的 keyed children，再把明确的 per-fold QueryView ComputationIDs 绑定给 Metric；
Metric 本身不读取或解释 FoldPlan。当前工作流停在观察结果，因此属于 Diagnostics，也不是
FoldPlan 的 Result。

##### **5. View 可以执行只读计算，但不能产生新的领域事实**

View 的只读不变性不意味着只能做简单字段过滤。View 可以执行为了确定结果集合所必需的
只读计算，例如：

- 关系过滤；
- 并集 / 交集 / 差集；
- 表连接；
- fold / role / visibility 过滤；
- 邻域展开；
- 只读投影、分组和聚合。

所有 `GraphViewDefinition` 都产生主干之外的 QueryView，不另建“主干 View”类型。QueryView
可以被 Metric 读取，也可以作为 Component 的 policy evidence；只有消费它的完整
ComponentComputation 才能推进 sequential mainline。Metric 即使被 Component 消费，本身仍是
只读 Computation；此时它是 policy evidence，而不是最终 Diagnostics。只有以 QueryView / Metric
为主体并最终停在观察结果的工作流才是 Diagnostics。

判断边界如下：

```text
计算结果只回答“本次选中了什么”
  -> 属于 View

计算结果产生新的边、角色、分数、修复计划或图状态
  -> 属于 Component / Algorithm / Action
```

例如，两跳邻域应由 View 的邻域操作表达，并以 EntitySelector 作为起点；它不是新的
EntitySelector 类型。相似度计算并生成新边则属于 augmentation component，而不是 View。

##### **5.1 Graph / task metric 只能通过 View 查询体系看见图**

Graph / task metric 的输入边界从已经完成 biology -> graph 编译的 canonical graph facts
开始。Relation records 如何去重、冲突消解、聚合、路由或保留为平行边，必须先由明确且可调节
的 compilation policy 决定，并通过 Audit 保存被排除记录的原因或 record-to-edge lineage。
Metric 不重新决定 record 如何成为 edge，也不在 relation fact、resolved relation 和 topology
edge 等编译阶段之间切换；需要追问某条 edge 的 biological 来源时，应通过 provenance 与 Audit
向下钻取，而不是让 metric 回到 record 世界重新解释。

Graph / task metric 是建立在 View API 之上的只读计算程序。`MetricDefinition` 可以声明一个或
多个所需 `GraphViewDefinition`、SubjectSelector、View 图结构条件和显式计算参数；binder 先把
这些规则绑定到明确的 Data producer 与 Sequential Context Hub，形成 QueryView Computations。
真正进入依赖 DAG 的 `MetricComputation` 只引用这些 QueryView ComputationIDs、显式参数和必要的
上游 MetricComputationIDs，不直接消费未绑定 Definition。Metric 内部可以提供自定义计算公式，
但不能直接读取 pipeline context、component 内部状态、底层 DataFrame schema 或具体存储后端。

Physical Graph、candidate research graph、background graph、augmented view、FoldPlan 的
命名字段以及其他 known View 都只是 pipeline 或用户侧快速定位、生成
`GraphViewDefinition` 的坐标。Preset、FoldPlan 和知名 View 的展开完全发生在 metric 系统
之外。无论 View 来自便利模板还是用户显式定义，进入 metric 后都通过同一套 View / Selector
语义执行；metric 不声明自己插入哪个 pipeline 阶段，也不根据阶段名称重新解释输入。

Metric 可以是 graph-aware 和 task-aware：它可以通过 Selector 观察实体类型、关系类型、
来源和其他领域字段，也可以通过多个 View 及其局部计算参数表达 base / comparison、visible /
target 等计算关系。这些名称只描述本次公式中各输入的作用，不把 Physical、Augmented 或 Fold
生命周期角色硬编码进 metric 核心。

Metric 可以读取已经编译到 canonical graph facts 上的注册属性，但不直接解析分子结构、蛋白质
序列、embedding 或其他领域载荷。此类领域计算应由 biology / feature capability 先生成规范
属性或派生关系，再由 graph / task metric 分析其覆盖、分布和图结构影响。

需要 isolated node、零度节点或类型覆盖分母的 metric，必须通过 View 取得明确的实体全集，
不能只从关系端点反推节点。框架负责执行 View、选择或物化合适后端、验证输入类型，并在统一
结果容器中记录实际 View 身份、基础图工件、Selector、参数、公式版本和必要来源；这些运行
坐标不由 metric 自己解释。

后端独立不要求任意用户公式都能自动下推到每一种数据库。标准 View 与图操作可以由后端直接
执行；无法下推的自定义公式可以消费后端生成的标准只读图结果。两种路径不得改变同一 View
查询和 metric 公式的实验语义。

如果未来某项 graph / task metric 的输入不能通过 View 查询体系表达，应先判断 View 是否缺少
必要的只读对象或操作，或该 metric 是否属于另一类模型诊断；不能为此给 metric 增加读取
pipeline 内部状态的逃生口。

##### **5.2 Metric result 是按 View 与主体身份索引的一等只读计算关系**

Metric result 不只是 summary、table 或 plot 的展示容器。除了可选的图级摘要，它还可以保存
或引用 canonical node-level / edge-level 的主体计算值、分组成员和证据集合。第一阶段只要求
node 集合与 edge 集合；path、pair、community 等更复杂的结果主体留待真实用例出现后扩展。

主体级结果必须绑定：

- metric formula 的稳定身份、版本和显式参数；
- 一个或多个实际输入 View 的身份；
- typed subject kind；
- identity space；
- subject ID 到计算值、分组或成员关系的映射。

Summary、分组表和图形是这些主体级结果的便利投影。Metric 是可复用的只读计算机械能力，不因
产生 MetricResult 就自动成为 Diagnostics。某个分量、异常组或用户自定义分组可以
形成绑定本次 metric run 的不可变 member set，并作为后续 View 查询、下游 metric 或 Component
policy 的只读
输入。它不是新的 biological SubjectSelector、Physical / Augmented graph fact 或 graph state；
分组 ID 只在该 metric run 内稳定，其成员继续引用全局主体身份。View 或可视化消费者不得
为了下钻自行重新解释或重复计算 metric 语义。

Metric 之间以及 Component policy 对 Metric 的依赖统一表达为不可变计算计划。下游应显式引用
上游 MetricComputationID，
而不是在自定义函数内部隐藏地重复调用。框架负责检查依赖环、安排执行顺序、复用缓存、验证
formula / 参数 / View 兼容性，并记录完整来源。多个结果默认可以在同一 View 上按 subject ID
组合；跨 View metric 也可以机械对齐多个 View-bound result，但必须通过 typed subject identity
和兼容 identity space 验证。

同一个 finalized Physical Graph 及其全部派生 View 应共享一个版本化 identity space。当前
`LogicID` 可以作为该空间内的紧凑执行索引；结果不能只保存脱离 identity space 的裸整数。
跨 identity space 比较必须通过 canonical identity 显式映射，不能假设相同 LogicID 表示
同一主体。Node 与 edge 使用不同的 typed identity space。

Metric 不声明固定的 relation comparison level，也不增加 `compare_by=fact/resolved/topology`
一类生命周期参数。Graph / task metric 的主体只能是已经完成 record -> graph 编译的 canonical
node / edge；SubjectSelector 与 GraphPredicate 再决定本次 View 中的具体成员。跨 View 比较只
接受身份语义兼容的 node / edge 结果。Relation record、冲突解决和聚合过程属于 graph 编译及
Audit 世界，不作为 metric 可切换的对象层级。

语义上，View membership 与 metric result 都可以表示为“identity space + typed subject IDs +
可选主体级值”。物理上可以使用数据库表、数组、bitmap、Parquet、内存集合或其他索引形式。
HelixPipe 拥有身份空间、类型、View 绑定、兼容性和来源契约；join、intersection、difference、
数值对齐和存储优化可以编译给成熟后端执行。

##### **6. Component 拥有策略、执行、迭代和写入责任**

算法执行路径保持：

```text
用户声明
  -> Policy
  -> Component
  -> 构造 / 执行只读 View
  -> Algorithm
  -> 产生新 graph state / membership / role / plan / artifact
  -> Storage Backend 提交
```

Component 理解并持有 policy，负责：

- 构造算法需要的 View；
- 调用 sample、split、augmentation、repair 或其他算法；
- 检查结果是否满足 policy conditions / MetricComputation evidence；
- 必要时重复或渐进式执行；
- 产出可追踪的新数据、图状态或实验产物；
- 生成必要的 audit evidence。

View 不隐式触发写入。即使后端未来可以使用 `INSERT ... SELECT ...` 一类 SQL 优化，语义上
仍由 component / action 拥有写入，View 只定义其读取部分。

##### **7. 图状态的逻辑身份与物理存储方式解耦**

Physical Graph、Frozen Research Graph、base / augmented visibility branch 和 Fold View 首先是
逻辑上可区分、可重建的图状态，不要求分别对应固定的 Python class、DataFrame 或数据库表。

底层可以选择：

- 统一边表，并通过边来源、派生来源和图状态条件查询；
- 物理边与增强边分表；
- 基础图加新增 / 隐藏索引；
- 完整 checkpoint；
- 基础 checkpoint 加差异记录；
- 其他能保持语义等价的存储方式。

完整物理图文件可以按需落盘，但逻辑 checkpoint 身份不能缺失。系统必须能够回答：

- 某次 View 基于哪个输入图状态；
- 某条边是物理事实还是派生事实；
- 某条派生边由什么 component、policy 和输入 View 生成；
- 如何重建增强前的物理事实集合；
- 如何重建某个 fold 或实验阶段的模型可见图。

`source_dataset = computed` 只能说明边来自计算，不能独自承担完整来源链路。具体字段布局
留给后端 schema 设计，但语义上必须保留输入图身份、生成责任和 policy 身份。

##### **8. 算法执行与 Audit 观察保持分离**

算法主线不依赖 AuditFact 承载正常数据或控制流程：

```text
主干派生路径：
用户策略 -> owning Component -> Algorithm
         -> 新 data world / artifact -> 新 producer / Sequential Hub

只读证据依赖：
QueryView / MetricComputation -> Component policy decision

观察路径：
Component -> AuditFact -> AuditView -> 用户
QueryView / Metric -> terminal Diagnostics -> MetricResult / Report -> 用户
```

Algorithm 将领域产物和机械执行证据返回 owning Component。只有当这些证据解释 source record
的命运，或解释 data-affecting Component 所做的实质改变时，Component 才 author 相应的
data-change AuditFact；其他运行统计、约束结果和结构证据进入 Result、provenance 或 Metric。
Terminal Diagnostics 不追加 data-change AuditFact。

MetricComputation 始终是只读的 graph-aware Computation。若 Component 消费其结果并推进主干，
MetricResult 是 policy evidence；产生 Data World Derivation、推进 Sequential Hub 和 author
AuditFact 的责任仍属于 owning Component。QueryView 临时过滤出较小结果也不改变主干；只有
Component / Pipeline 把同一 FrozenResearchGraph 中较小的 frozen membership 子集固定为新的
下游数据世界时，输入、输出之间的 Scope Relation 才是 `narrow`。

进入图实验阶段后，sampled、assigned、visible、blocked、ignored 等 research-scope / task
visibility 决策不表示 record 或 physical fact 无效，应进入 PipelineResult manifest、provenance
或 Metrics，而不是 fold-scoped data-change AuditFact。真正创建或改变 graph facts 的 owning
Component 仍可以按 ADR-021 author 对应 AuditFact，但不能借此把正常范围选择伪装成 drop。

AuditFact 的具体 event 扩展由 ADR-021 负责。本 ADR 只固定：Audit 是统一
View 体系下的观察对象，不是算法执行控制面。

##### **9. HelixPipe 是 SQL 与图实验语义之间的桥梁**

底层 SQL / 表式后端擅长过滤、表连接、分组、聚合、索引和持久化，但不理解：

- CV / cold-start / fold 语义；
- physical、augmented 与 task graph 的事实边界；
- background / augmentation visibility；
- Selector 的 biological subject 语义；
- component ownership、policy provenance 和 audit explanation。

HelixPipe 负责把这些领域概念编译成后端可执行的查询与动作。它不替代 SQL，也不把 SQL
泄漏为用户必须手写的实验接口。

#### **非目标 (Non-Goals)**

本 ADR 不立即规定：

- View Context、Neighborhood View、Graph Context 或 Task Context 的最终类名和字段；
- 声明式 View DSL 的具体语法、Python 运算符和 YAML 字段；
- Registry / Ontology 的最终 API、扩展注册方式和版本存储格式；
- 未知字段值的取反语义、Ontology 子类型的默认展开规则；
- AuditView 中 Relation 集合按原始记录还是规范关系判断身份的最终约定；
- SQL 方言、数据库产品或表式后端；
- 两跳邻域的具体执行算法；
- View 图结构条件表达的最终名称、类型层级和第一批操作目录；
- sample / split / augmentation / repair 的具体 policy；
- GraphViewDefinition、GraphViewResult、GraphViewArtifact、FoldPlan 或 checkpoint 的最终 API；
- metric 注册、参数声明、结果容器和后端下推的最终 API；
- metric dependency plan、member set、identity space 和主体级结果索引的最终类名与物理格式；
- AuditFact 的新增 event code 和 detail schema；
- 现有 DataFrame 实现的迁移计划。

这些结构应在真实 View 查询需求和 backend 原型中逐步确定，不能反向改变本 ADR 的只读
View、动作写入、Selector 共享与存储解耦边界。

#### **后果 (Consequences)**

**正面影响：**

- AuditView 与算法查询不再重复设计 Selector、过滤、上下文和后端执行机制。
- Selector 保持小而稳定，同时能跨 audit、graph、task、export 和 backend 复用。
- View 可以用独立、绑定参考图的结构条件表达 degree、hop、component 等筛选，而不把这些
  上下文属性污染为 biological subject 的固定字段。
- 每个 per-fold PipelineResult 可以用少量不可变 GraphViewDefinition 表达模型在各阶段可读的完整
  数据世界；FoldPlan 只以 keyed hub 组织 per-fold computations，不要求给全部实体和关系复制
  逐行角色状态。
- Graph / task metric 不再与 pipeline stage、preset、知名 View 名称或存储后端耦合；用户显式
  View 与便利模板展开后的 View 共享同一条执行路径。
- Metric result 可以保留或引用按主体索引的证据集合，供查询与下钻；View 和其他 metric 的
  不可变依赖计划引用 producer MetricComputationID，并在执行时读取结果。summary 和 plot 不再
  是唯一结果事实。
- 同一 Physical Graph 派生的多个 View 可以在共享 identity space 中高效比较，而跨 identity
  space 的结果必须经过 canonical identity 映射。
- Registry / Ontology 驱动的有类型 View DSL 可以把用户领域语言稳定编译到不同后端，并在
  dry-run 中解释 preset 展开、取反范围和最终查询结构。
- Sample、split、augmentation 和 repair 可以共享只读数据入口，但仍由各自 component
  拥有业务策略、迭代和写入责任。
- Physical / augmented / fold 语义不再绑定具体 DataFrame 或表布局，未来可迁移到
  DuckDB、Parquet、SQLite 或其他后端。
- HelixPipe 的生态位更清楚：向上提供图实验领域语言，向下编译为 SQL 与后端执行。

**负面影响/权衡：**

- View 核心需要同时服务审计表与 graph / task 表，对 schema 编译边界要求较高。
- 邻域、递归关系和图结构查询可能无法只靠简单 SQL filter，需要递归查询、索引或图计算
  backend 配合。
- 图结构条件必须明确 reference View、关系范围和执行顺序，否则 degree、component 等派生
  属性会因筛选后的图变化而产生循环或歧义。
- MetricComputation 成为可组合依赖后，框架必须检查依赖环、缓存一致性、身份空间兼容性和跨
  View 对齐规则；执行时由 resolver 读取其 MetricResult，不能让下游直接依赖 result、相同裸 ID
  或同名输出列。
- 统一 View 核心如果过早扩展为完整脚本语言，会引入语法、类型检查、优化和兼容负担；
  因此近期应从小型 Python 查询对象和真实用例开始。
- View DSL 的跨后端一致性依赖固定 Registry / Ontology 版本、明确的查询全集和稳定的对象
  身份；这些语义不能交给各后端自行猜测。
- 逻辑 graph state 与物理存储解耦后，checkpoint 身份、来源链路和写入一致性必须成为
  明确契约，不能依赖临时 DataFrame 状态。

#### **关联文档**

- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md`
- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- `docs/adr/017-programmable-graph-experiment-compiler.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
- `docs/adr/022-frozen-research-graph-augmentation-branches.md`
- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/architecture/decision_map.md`
