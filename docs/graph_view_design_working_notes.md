# Graph View 设计临时工作记录

> 状态：临时讨论记录，不是正式 ADR，也不作为最终 API 契约。
>
> 本文件保存自 2026-07-13 起已经达成共识的设计边界，避免后续专题讨论丢失上下文。
> 具体内容应如何分配到 ADR、glossary、design principles 和执行计划，留待后续统一整理。

## 1. View policy 前置编译

用户提供的实验协议、预设和便利开关，应先被编译为不可变的 split / visibility policy、
`FoldTaskGraphPipelineDefinition` 与必要 `GraphViewDefinition`。同一个 PipelineDefinition 按
fold_key 实例化为独立 per-fold PipelineComputations，再由 FoldPlan 以 keyed parallel hub 组织。
这相当于把 component 原本可能在运行时推导的 policy 提前生成，从而允许用户在正式执行前进行
dry-run，检查框架最终理解的实验语义。

后续 component 消费已经解析的计划，不重新解释原始 CV 名称、YAML 或便利布尔开关。

## 2. 不设置通用 View component

`GraphViewDefinition` 应能导出后端无关的结构化查询表达。查询 capability 负责把这个表达
机械转换为 SQL、DataFrame 查询或其他具体后端操作，并返回标准化结果。

```text
Data: graph-producing producer ComputationID
  + Action: GraphViewDefinition
  + Context: current SequentialComputationHubID
  + semantic config / behavior conditions
  -> GraphViewComputation
  -> 后端无关查询表达
  -> 查询 capability
  -> 具体 backend
  -> ResultRecord[GraphViewComputationID]
```

不需要为了执行 View 再设置一个通用 View component。Sampler、Augmenter、task view builder、
Exporter 或其他领域 component 可以直接调用同一个查询 capability。

`GraphViewDefinition` 不应自行维护多套 `to_sql()`、`to_dataframe()` 等后端实现；具体后端
语法仍由 capability 负责。

## 3. Splitter / task view builder 可以很薄

未来的 split 动作不再逐条计算并保存一张永久的全局 train / validation / test 角色状态表。角色由
每个 per-fold PipelineResult 中具有明确字段含义的 `GraphViewDefinition` 推导。

运行时 component 可以只负责：

1. 读取已展开的 split / visibility policy；若当前协议要求全局 assignment，再读取共享
   SplitAssignmentComputation；
2. 绑定当前 fold_key，取得相应 View 定义；
3. 调用查询 capability；
4. 检查数据相关的跨 View 约束；
5. 形成可独立 checkpoint 的 FoldTaskGraph artifact。

这个 component 可以很薄，但仍拥有明确的 pipeline 衔接、输入输出和产物生命周期责任。

## 4. Audit 在物理事实底座处结束其主要职责

Audit 的主要用途，是解释为什么少量原始 record 没有进入后续 backend。被过滤或拒绝的
record 不会继续保存在物理事实底座中，因此需要 `AuditFact` 保存它们的缺席原因。

进入物理事实底座以后，sample / select / freeze、split、fold visibility 和模型输入差异通常
不再把有效 physical fact 解释为 invalid，而是：

- 通过 View 选择或忽略已有事实；
- 生成带完整来源信息的计算事实；
- 形成新的图产物、成员索引或检查点。

这些阶段不应继续为全部节点和关系生成 record-level `AuditFact`。它们应主要使用：

- per-fold `GraphViewDefinition` 与 FoldPlan child coordinates 解释可见性和实验用途；
- provenance 解释计算事实的算法、参数、输入范围和版本；
- diagnostics 解释已经形成的图或任务产物是否健康；
- artifact manifest / checkpoint 解释产物如何重建。

因此，旧的 `split_records` fold-scoped `AuditFact` 方向已经取消。

## 5. 未达到阈值的候选不是被丢弃的事实

增强计算产生的关系表示：在明确算法、输入数据和阈值下成立的合法计算事实。它不等同于
生物学上的绝对真相，但可以作为具有完整来源链路的派生事实使用。

没有达到阈值的节点对从未成为关系事实，因此不应被描述为被 drop 的关系，也没有必要为
所有这类节点对生成 `AuditFact`。框架应保存算法、阈值、输入范围、数据版本和必要的总体
统计；这些属于 provenance 与 diagnostics。

## 6. 用户检查属于 pipeline 外的复现与检查系统

正常 pipeline 不需要支持用户在没有预先声明的情况下随时查看任意临时状态。用户若希望
检查中间产物，应提前启用明确的 dump、checkpoint 或 breakpoint，并在 component / stage
衔接处保存可复现产物。

研究子图选择可以是实验协议中明确存在的用户决策点，因此允许 pipeline 在该处暂停。普通
View 查看不是决策点，不应自动打断 pipeline。

pipeline 外的复现与检查系统可以共同读取：

- View 定义与执行结果；
- pipeline checkpoint 与 dump；
- `FoldPlan`；
- `AuditLedger`；
- 计算事实来源；
- diagnostics snapshot；
- exporter manifest。

## 7. 后半段需要面向科研问题的图诊断与可视化

前半段 Audit 面对的是记录为什么被保留或丢弃，适合用计数、表格、原因和样例表达。后半段
面对的是连通性、度数分布、增强覆盖、局部邻域、路径和多个 View 的结构差异，仅靠 summary
难以让用户形成清晰判断。

因此，图诊断与可视化应成为 View API 的重要只读消费者，而不是附属的整图绘制界面。大图
不应一次性全部画出；系统应根据科研问题提供全局统计、中间尺度结构、局部邻域、事实来源和
View 差异等逐层下钻表达。

第一批用途应围绕当前研究任务展开：

- 比较多个候选研究子图的物理结构健康度；
- 比较候选子图内部的增强条件；
- 对比无增强与有增强 View；
- 找出增强关系主要影响的实体、区域和局部邻域；
- 检查 train / validation / test View 的结构和可见性差异。

具体科研问题、诊断指标、呈现方式和保存产物应作为一个单独的小专题继续设计。

本专题新增 View、diagnostics 或可视化抽象时，统一采用 `docs/design_principles.md` 第 9 节的
必要性检验：新增层必须保存可指出的实验语义；通用算法、集合操作、后端查询和绘图能力优先
复用成熟工具。本临时记录不重复展开该原则。

## 8. Metric 与结果下钻的当前工作结论

> 更新时间：2026-07-14。本节是当前讨论快照，待结果契约与 identity / storage 原型稳定后，
> 再统一修订 ADR-019、glossary 和 decision map。

### 8.1 Metric 从 canonical graph fact 边界开始

Biological records、graph facts 和 task 使用条件不应形成互相冲突的三套真理。框架先通过
明确、可调节的 compilation policy 完成 canonical identity、deduplication、conflict
resolution、relation routing、score normalization 和必要的 record aggregation，再形成
具有稳定 node ID / edge ID、biology attributes 和 provenance 的 canonical graph facts。

这段 biology -> graph 编译受到 Audit 保护：

- 被排除的重复或无效 record 记录 drop / duplicate 原因；
- 多条 record 聚合为一条 edge 时，保留 record-to-edge lineage，而不是把仍提供证据的
  record 简单解释为 drop；
- policy 决定保留平行边时，graph 层看到具有不同 edge ID 的 multiedges。

Graph / task metric 不重新决定 record 如何成为 edge，也不在 relation fact、resolved relation
和 topology edge 层级之间切换。它只查询已经编译完成的 canonical nodes / edges；需要追问
某条 edge 的 biological 来源时，由 provenance 与 Audit 提供跨回 record 世界的下钻路径。

### 8.2 GraphViewDefinition 保存规则，GraphView Computation 绑定明确图组合

Graph 与 task diagnostics 共享同一个 View / metric 查询视角。Task 只是 canonical graph
facts 在目标、可见性、答案和 fold 条件下的使用方式，不形成第二套 metric 系统。

`GraphViewDefinition` 不应以 `physical`、`augmented`、`task` 或
`fact / resolved / topology` 作为自身固定层级。Physical、Augmented、FoldPlan 字段和其他
known View 只是 metric 系统外部快速定位或生成具体 View 的坐标。

具体 GraphView Computation 仍必须同时绑定作为 Data 的 graph-producing producer ComputationID
与作为 Context 的当前 SequentialComputationHubID，并由 resolver 得到确定的 graph universe、
identity space 和版本，否则取反、孤立节点分母、degree、component 与跨 View 比较都没有确定
含义。可复用的 GraphViewDefinition 本身不绑定 C1 / F1 / A1 等数据对象；当前边界可以概括为：

```text
Definition 保存规则；
Computation 绑定 Data producer + sequential Context hub。
```

Metric 的自由度来自内部查询语句。它只通过 `GraphViewDefinition`、biology-aware
SubjectSelector、绑定 reference View 的 GraphPredicate、GraphOperator、上游 metric result
和显式参数选择与计算图。Metric 可以查询已经对齐到 canonical graph facts 的 node type、
edge type、source、evidence 等属性，但不拥有这些属性的生成或冲突解决 policy。

#### 8.2.1 当前统一使用的暂定术语

后续讨论先统一使用以下名称，但不据此固定最终 Python 类名、模块位置或 DSL 语法：

- `SubjectSelector`：现有 biology-aware 主体选择语言，即
  `EntitySelector | RelationSelector`。它回答“是谁、是什么类型、来自哪里、是什么关系”，
  不把 degree、hop、component 等依赖具体图的派生属性变成主体固定字段。
- `GraphOperator`：在明确 graph universe / reference View 上执行的原子只读图计算，例如
  degree、connected component、neighborhood、path 或其他可以交给图算法后端执行的机械能力。
- `GraphPredicate`：基于 `GraphOperator` 结果形成的 View-bound 图结构条件，例如
  `degree >= 5`、位于小分量中、距离某个 seed 不超过两跳。它不是第三种
  `SubjectSelector`，不能脱离 reference View 独立成立。
- `GraphViewDefinition`：组合 SubjectSelector、GraphPredicate、View 集合运算、task 条件和返回
  内容的不可变只读查询规则；实际数据范围由 GraphView Computation 同时绑定的 Data producer
  ComputationID 与 Sequential Context Hub ID 确定。

当前概念关系是：

```text
SubjectSelector 选择 biology-aware 候选主体
GraphOperator    在 reference View 中计算结构属性
GraphPredicate   根据结构属性继续筛选主体
        ↓
GraphViewDefinition 组合并保存完整只读查询
```

GraphPredicate 必须显式或可追溯地确定 reference View、参与计算的实体 / 关系范围，以及会改变
结果的有向性、多重边、权重和执行顺序。普通条件默认先在 reference View 中计算结构属性，
再筛选主体；需要筛选后反复重算直到收敛的过程属于显式 graph algorithm / action，不隐藏在
GraphPredicate 中。

对 canonical graph facts 已有字段的条件，例如 node type、edge type、source、evidence、
score threshold，仍由 SubjectSelector 字段逻辑表达；只有依赖当前图结构才能得到的条件进入
GraphOperator / GraphPredicate。两类条件可以在同一个 GraphViewDefinition 中组合。

#### 8.2.2 Metric-facing facade 与纯公式边界

Metric 不直接消费 `InteractionStore`、DataFrame、数据库连接或暴露 canonical ID 的记录。
框架应在 View executor 与 metric formula 之间提供一个类似不可变 Store 的只读查询 facade。
该 facade 内部保留 canonical node / edge identity，供框架执行、跨 View 对齐、结果索引和
下钻，但 metric 只操作抽象 SubjectSet / graph expression，不解释 auth ID、LogicID 或 edge ID
对应的具体对象。

Metric-facing facade 至少需要允许 metric 以声明式方式：

- select、group、aggregate 和 compare；
- 调用 GraphOperator，并用 GraphPredicate 继续筛选；
- 以显式 seed 对任意中间 SubjectSet 采样；
- 查询抽象主体的注册属性，例如 node type、edge type、source、provenance 和 task properties；
- 把中间 SubjectSet 或主体级值标记为 MetricResult evidence。

Metric 不应根据具体 auth / logic ID 编写分支或进一步筛选。如果研究问题围绕指定实体，调用方
应先在完整 View API 中用 identity-aware Selector 构造 anchor SubjectSet，再把该抽象集合作为
metric 输入。Metric 可以返回 sampled / selected SubjectSet，由框架在结果投影和下钻时附加
用户可识别 auth ID；公式本身不解释这些 ID。

Graph / task metric 可以使用已经编译到 canonical graph facts 上的 biology attributes，但不
直接解析分子结构、蛋白质序列、embedding 或其他 domain payload。此类计算属于 biology /
feature capability；它们可以先生成规范属性或派生 edge，再由 graph metric 分析其覆盖和结构
影响。

MetricDefinition 应尽量接近纯数学公式。它接收不可变 graph / subject expressions、显式参数
和上游 metric result expressions，并返回 scalar、主体级值、member set 或 evidence expression。
Metric 内部的 select、degree、component、aggregate 等调用只构造不可变表达式，不亲自向后端
发起查询。Metric 不执行 I/O，不读取 pipeline context、数据库、文件、当前时间或未声明的
全局状态；采样 seed 与 metric dependencies 必须显式进入不可变计算计划。

当前职责链暂定为：

```text
MetricDefinition
  纯公式 / 表达式构造

MetricBinding
  将 View rules / Selector 绑定为 QueryView Computations，
  再绑定其 IDs、参数和上游 MetricComputationIDs

Immutable MetricPlan
  可检查、可重放的完整计算表达式

MetricExecutor
  选择后端、lazy 执行、缓存、物化与身份恢复

MetricResult
  summary、主体级结果和 evidence reference
```

#### 8.2.3 统一计算计划不等于单条 SQL

View / Selector 保证 metric 计算可以表示为统一、后端无关的计划，但不保证整个计划都能翻译
为一条普通 SQL。字段筛选、集合运算、join、group、degree 和常见聚合通常可以下推 SQL；
connected components、多跳邻域、PageRank、community、centrality、spectral metric 或论文中的
自定义图算法可能需要递归 SQL、图数据库、NetworkX / igraph 或内存算法。

同一个 MetricPlan 可以按能力拆成三种执行形态：

1. `SQL-native`：全部表达式由 SQL / table backend 执行；
2. `hybrid`：Selector、join 和 aggregate 在 SQL，GraphOperator 在图后端执行，再按隐藏
   canonical identity 对齐结果；
3. `materialized pure function`：View 先生成标准不可变输入，再调用用户纯 Python 公式。

三种形态共享相同 View、identity space、MetricPlan 和 MetricResult 语义。HelixPipe 负责表达式
边界、类型、身份恢复与执行路由，不负责重新实现 SQL optimizer 或通用图算法。Predicate
pushdown、join ordering、索引选择和数据库内部缓存交给具体 backend；无法下推的自定义公式
仍可保持纯函数，但需要物化输入，不能承诺 lazy 或 SQL 优化。

用户自定义算法若逐渐成为常用能力，可以从 materialized pure function 提升为注册
GraphOperator，并为 SQL、NetworkX、igraph 或其他 backend 分别提供实现。是否在第一版提供
完整 pure Python fallback、GraphOperator backend protocol 的最终形状，以及哪些表达式必须
支持 pushdown，当前不固定。

### 8.3 Metric result 是按 node / edge identity 索引的可组合结果

Metric result 不只是 summary、table 或 plot。它可以保存或引用 node-level / edge-level 的
计算值、分组和不可变 member set，并绑定 formula、参数、实际输入 View、identity space 和
来源。下游 metric 可以显式依赖上游 MetricComputationID，并在执行时读取对应 MetricResult；
这些依赖应统一编译为不可变计算计划，由框架检查依赖环、执行顺序、缓存和身份兼容性。

同一个 graph universe 派生的不同 View 可以按共享 node / edge identity 机械比较。跨 identity
space 时必须通过 canonical identity 显式映射，不能直接比较裸整数 ID。Metric 不固定某个
生命周期层级；它只对调用方提供的一个或多个 View-bound result 执行查询、对齐和公式计算。

### 8.4 下钻是一条客户端到后端的连续只读查询协议

支持下钻的 summary / table row / plot element 应关联 machine-readable evidence reference。
它不必是字面 URL，但必须至少绑定：

- metric run identity；
- input View identity；
- subject kind；
- result group 或 result condition。

客户端点击链接、表格行或图形区域时，只把这份 reference 交还后端。后端查询 MetricResult
的主体级索引，按需返回分页 node / edge members、局部 Graph View、属性、provenance 或下一层
可查询 reference。Web、Python、CLI、Notebook、MCP 和未来可视化工具都应消费同一协议，
客户端不得重新计算 metric、component membership 或 graph semantics。

典型下钻链是：

```text
Metric summary
  -> MetricResult node / edge members
  -> local Graph View
  -> canonical node / edge detail
  -> provenance
  -> source records and Audit evidence
```

MetricComputation 可以成为后续 View 与 metric 的只读依赖；resolver 再从其 MetricResult 读取
member set，但该 Result 本身不进入依赖哈希，也不会自动生成新的 graph state。需要按需计算还是
物化主体级结果属于 storage / performance policy，不改变上述语义。

### 8.5 MetricResult 是统一 View API 下的一等可查询结果关系

Metric summary 不应由每个 metric 单独维护一套面向前端的字段映射。它与 audit summary 的
原则相同：底层保存可查询结果，summary、table、plot-ready data、sample、下钻和 dump 都是
对该结果的只读 projection。

AuditFact 与 MetricResult 不是同一种事实，也不要求进入同一张表：

- `AuditFact` 是数据编译过程中由 component 写出的 append-only 过程证据；
- `MetricResult` 是绑定 metric formula、参数和实际输入 View 的派生计算关系。

二者可以查询不同 source schema，但共享统一 View 核心提供的 subject selection、filter、
group、aggregate、sample、pagination 和 evidence reference 机制。前端、Notebook、CLI、MCP
和 dump exporter 都消费这一结果查询协议，不直接理解某个 metric 的内部数据结构，也不维护
metric-specific 的 frontend-to-backend 映射。查询 MetricResult 只投影已经产生的结果，不隐式
重新执行 metric formula。

为保持用户扩展能力与运行期身份恢复之间的边界，需要区分以下阶段：

```text
MetricDefinition
  用户编写的纯公式，只操作框架提供的 SubjectSet / graph expression

MetricBinding + Immutable MetricPlan
  框架将 View rules / Selector 绑定为 QueryView Computations，
  再绑定其 IDs、参数、seed 和上游 MetricComputationIDs

MetricExecution / MetricRun
  框架拥有的运行实例，解析 backend subject identity、执行计划并恢复结果身份

MetricResult
  按 typed subject identity 保存或引用 scalar、主体级值、group 和 member set

MetricResult View / Projection
  生成 summary、table、plot-ready data、下钻结果和 dump
```

这里的“运行实例可以看见身份”只指框架拥有的 executor、identity resolver 和 result
materializer 可以访问 backend identity、canonical identity 与 AuthID 映射。用户编写的
MetricDefinition 不获得 AuthID / LogicID / edge ID accessor，也不能按某个具体 ID 编写分支。
否则 metric 会从可复用公式退化为依赖特定数据对象的特殊程序。

身份恢复也不应由每个 metric 分别实现。Metric 只声明结果的 subject kind 与值形状，例如
scalar、node values、edge values、node member set 或 edge member set。统一结果身份层根据：

```text
identity_space + typed subject ID
```

恢复 node 的用户可识别身份，或恢复 edge identity、端点身份和 relation type。这样 degree、
connected component、hub、coverage 和其他 metric 不需要各自维护到 AuthID 的转换。

MetricResult dump 可以直接提供真实、用户可识别的 AuthID，但不应只保存脱离命名空间和图身份
的裸字符串。为了可重放和避免不同 ID 系统碰撞，dump projection 应同时保留或能够追溯：

- metric run 与 input View identity；
- identity space 与 subject kind；
- canonical / backend subject identity；
- preferred AuthID 及其 namespace；
- node type，或 edge identity、两端实体与 relation type；
- 本次 result value、group 或 member relationship。

因此，AuthID 转换是框架结果层的一次集中式 identity projection，不是前端转换层，也不是
metric-specific adapter。所有 summary、可视化、下钻和 dump 都以同一个 MetricResult 关系为
SSOT。

### 8.6 源输入、逻辑 artifact 与物理内容的身份边界

HelixPipe 借用 Git / IPFS 的哈希引用思想，但不建设源数据版本仓库、通用 CAS、分布式缓存或
跨格式数据资产等价系统。框架只对用户明确交付的输入提供确定性编译、Audit、逻辑身份和精确
复用；原始文件保存、数据集版本治理、格式管理以及“两份不同输入是否属于同一个科研实验”的
判断属于用户责任。

以下身份职责必须分开：

- `SourceSnapshotID` 标识框架本次实际读取的源输入。源数据没有 HelixPipe 内部 producer，因此
  必须在进入可信边界时按内容建立根身份；文件内容或格式变化可以形成新的 snapshot；
- `ComputationID` 标识已经绑定输入对象、Definition、semantic config、seed 与必要实现条件的
  完整计算，用于执行前精确查询已有结果；
- `ResultRecord / ResultBundle` 记录某个 Computation 执行后产生的载荷、checkpoint、完整性信息
  和用户可读结果面。它由 `ComputationID` 单向索引，但不取得另一份科研身份，也不成为下游
  Computation 的依赖节点；
- `RunID` 标识一次真实发生的执行事件；相同 ComputationID 的多次运行仍可有不同 RunID；
- `LogicID` 是某个 IdentitySpace 内的局部连续坐标，不承担跨 space 的永久主体身份；
- `payload_checksum` / storage dedup key 在执行后校验物理载荷完整性、发现隐藏的非确定性或
  共享完全相同的后端内容，但不构成第二套科研身份，也不成为下游主要依赖。

概念上的 graph compilation 等式是：

```text
SourceSnapshotID
+ Compilation Definition / Policy / Semantic Config
+ behavior-affecting Implementation Profile
    -> CompilationComputationID

result_index[CompilationComputationID]
    -> CompilationResultRecord {
           semantic_product: compiled_graph_world
           facets: audit_segment / ledger_reference + identity_space + graph_universe
           payload_bindings
       }
```

依赖图只引用 `CompilationComputationID`。`audit_segment / ledger_reference`、`identity_space` 和
`graph_universe` 是同一个完整编译产物的不同结果面，用于读取、恢复和解释，而不是三个可以
各自进入下游哈希的 ResultRef。Computation 在执行前已经成立；Result 可以尚未产生、被删除后
重新物化，或迁移到另一种等价存储，而不改变任何下游 Computation 身份。

这里进一步固定一套贯穿编译与图实验世界的 computation-aware 拆解方法：

```text
Computation
  = Data
  + Action / Policy
  + Context / Composition
  + behavior-affecting conditions
```

其中 `Action` 不是一般事件，而是具有数据处理语义的完整动作。Policy computation 把声明式规则
编译为本次具体策略，execution 只负责机械执行；两者可以在代码上拆开，但共同属于同一个
Computation 身份。`Context / Composition` 是不物化数据的 thin direct-dependency object，表达
当前数据读取世界由哪些主干计算成立，不是 UI 中的 plan 位置或物理 worker 顺序。

这套拆解在两侧分别表现为：

```text
Compilation world:
  Data    = SourceSnapshot
  Action  = ComponentDefinition + bound policy
  Context = previous SequentialComputationHub

Canonical graph world:
  Data    = graph-producing Computation
  Action  = GraphViewDefinition for a read-only QueryView
  Context = current SequentialComputationHub
```

`Component` 因而不是任意 action，而是可能改变 record 命运或后续数据世界的最小可审计
Computation。当前所有 Component 都具有这种潜在数据影响，因此每个 ComponentComputation 都会
在逻辑上推进 sequential hub，即使某次执行恰好没有改变任何 record。Metric 是只读计算机械能力；
以 QueryView / Metric 为主体并最终停在观察结果的工作流才是 Diagnostics。若 Component 消费
MetricComputation 并改变主干，该 Metric 是 policy evidence。不要再用“叶子 Computation”作为
对象类别。Audit 是 Component 结果的一部分，不是 Component。旧 `CompilationComposition` /
`GraphComposition` 的准确迁移 class、字段和 API 暂不在
本工作笔记中固定。

AuditLedger 是 compilation 的一等输出，不只是附带报告，但单条 `AuditFact` 不是脱离编译上下文
独立存在和复用的 content-addressed object。它表示某个 component computation 在本轮输入上
执行时产生的局部行为记录，必须携带可解析到 component、policy 和当时
sequential hub 的上下文。
两个 payload 看似相同的 facts 若来自不同 component input 或因果位置，仍是不同 compilation
行为证据；按 fact 内容合并会抹去“为什么在这里发生”的责任与依赖关系。
时间戳、worker、日志文本、存储路径、展示 sample 和分页坐标等运行信息可以保留，但不进入
ComputationID，也不能改变结果的科研身份。

Audit 与 GraphUniverse 是 compilation result 中解释上的互补输出，而不是 record 与 edge 的
集合互补：Universe 保存成立的 canonical graph facts，Audit 解释不能仅从最终图恢复的排除、
合并、resolve 和特殊处理；多条 record 可以聚合成一条 edge，resolved record 也可能同时产生
图输出与 AuditFact。正常接受行为仍默认静默，因此 AuditLedger 不能脱离 component execution
status、输入输出统计和 provenance 单独证明某条 record 已被接受。

策略阶段必须先把 component 定义、policy 与因果编排顺序编译为确定的 Computation DAG；物理
worker 完成顺序不属于语义，但 `normalize -> validate` 与 `validate -> normalize` 这样的依赖差异
必须改变 computation identity。每个 component computation 联合产生不可分割的 result bundle：

```text
ComponentResultBundle {
    data_output
    audit_segment
    provenance
    necessary_statistics
}
```

这里的“块状复用”指与可跳过执行边界一致的 computation-sized bundle，不是 FastCDC 一类任意
字节分块，也不是把越细的内容散列误认为越高效。一个 cache / identity key 只有同时满足两个
条件，才能真正减少计算：它必须能在执行前由已声明依赖算出；一次命中还必须覆盖一块可以整体
跳过的工作。单条 AuditFact 的内容只有 component 执行并产生 fact 后才知道，逐 fact digest
至多在事后减少重复存储，还会增加规范化、比较和索引成本，不能跳过产生这些 facts 的主要计算。
整个 compilation 是可复用的较大边界，component computation / result bundle 则是能够安全跳过
局部执行的自然最小边界。

复用发生在整个 compilation 或 component result bundle 粒度，而不是单条 AuditFact 粒度。后一
个 component 仍绑定同一个 SourceSnapshot，并通过更新后的 `CompilationComposition` 间接依赖
此前全部 policy 与执行结果；resolver 在物理执行时可以把它解析为前一个 bundle 的 data output，
但公共语义身份不直接绑定临时 DataFrame、表名或 checkpoint。上游变化沿 DAG 传播，框架可以在
执行前决定复用完整前缀还是从第一个变化节点重算，不需要先产生 facts 再逐条比较哈希。
AuditLedger 由这些 audit segments 按 compilation plan 组合形成。

这种联合复用还保护 Audit 与业务结果的一致性。Audit 不是可逆的中间数据日志：normalize、
deduplicate、resolve、aggregate 等 component 可能改写或合并 records，不能普遍通过
`raw data - audit facts` 重建某个中间状态；该式只适合作为纯过滤场景的形象理解。若单独复用
audit segment，而 data output 来自另一次执行，就可能让解释与实际输入输出错配。因此 data、
Audit、provenance 和必要统计必须作为同一 producer Computation 的原子 result binding 命中、
失效和恢复。

因果编排 DAG 使这种失效无需扫描 payload：第 i 个 component 的 ComputationID 依赖
SourceSnapshot、自身 Action / Policy、此前的 `CompilationComposition` 与必要实现条件。某个
filter policy 改变时，其前缀 Composition 保持不变，该节点及所有依赖它的后缀 ID 自动改变；
框架可以复用前缀并重算后缀。这个执行前可判定的传递失效，才是逻辑寻址节省计算的主要收益；
执行后的 payload checksum 仍只负责完整性、非确定性检查和可选物理去重。

SourceSnapshot 发生变化时，默认使相关 component computations 失效。框架可以保留更细的 source
asset fingerprints 帮助解释 delta，但不能因为某个 component 看似只读取一个未变化文件就自动
复用：新增或删除其他输入可能通过 resolve、deduplicate、aggregate 或此前 Composition 改变既有
对象的结果。跨 snapshot 局部复用只属于未来显式支持的 exact delta run；它必须证明结果与完整
重放等价，无法证明时回退到完整重算。

HelixPipe 默认只进行 exact ComputationID 复用。不同 SourceSnapshot、policy 或 computation
拥有不同的 `CompilationComputationID`，即使执行后 payload checksum 完全相同，框架也不据此
自动宣布它们属于同一个科研实验。后端可以让多个 Computation 的 ResultRecord 共享同一物理
内容，但 source、Audit、provenance 和实验路径仍由各自 Computation / Run 保存。若用户
未来需要声明两个来源科研等价，应由显式用户声明及其证据表达，不能由框架猜测。

IdentitySpace 不只是“允许哪些 entity 进入”的集合。框架必须保存一等、可查询的 canonical
identity 与外部用户可读 AuthID 之间的身份映射，至少支持：

```text
AuthID + namespace <-> canonical entity identity <-> LogicID
```

一个 canonical entity 如有多个外部身份，可以进一步区分 preferred AuthID 与 aliases。该映射
属于 IdentitySpace 的核心 artifact，而不是 summary、dump 或前端临时维护的展示 metadata。
IdentitySpace 的 producer Computation 必须绑定 canonical entity 规则、AuthID mapping policy
和 LogicID assignment version；LogicID 通过对 canonical entity identity 进行规范排序后连续
分配，因此同一个 Computation 可以确定性重建同一套 LogicID，不同 IdentitySpace 中的 LogicID
则允许变化。跨 space 对齐使用 canonical identity，不依赖 LogicID。

GraphUniverse output 在 IdentitySpace 之上继续提供 canonical relation / edge facts 与图语义
版本。凡是能够被 Selector、View 或 Metric 读取、并可能改变其结果的 canonical node / edge
集合、类型、方向或可见属性发生变化，其 producer Computation 或上游依赖都必须变化。原始
record 冲突、去重过程、聚合过程和 lineage 仍属于此前受 Audit 保护的 graph 编译世界，不因
结果寻址而被重新塞入 GraphUniverse。

Compilation 的逻辑身份与执行后结果通过单向 result index 连接：

```text
CompilationResultRecord {
    producer_computation: C1
    semantic_product: compiled_graph_world
    result_facets:
        audit_ledger
        identity_space
        graph_universe
    payload_bindings
}
```

同一个 C1 再次执行必须产生 checksum 一致的语义结果，否则属于隐藏输入或确定性契约错误；
不同 CompilationComputationID 可以合法绑定到相同物理 payload。后续 View、Metric 和 task
logic 只引用 C1，由框架拥有的 resolver 查询 ResultRecord，再隐式取得 IdentitySpace、Universe、
backend handle 与 AuthID mapping。ResultBundle 内可以使用稳定的局部 role / key 区分多个读取面，
但这些 key 不形成新的依赖身份。

artifact manifest（产物清单）只负责连接 producer Computation、结果面、物理 storage reference、
schema version 和可选 payload checksum；它不是实际图数据、第二套 summary 或依赖身份。
第一阶段只需要小型 manifest 与本地 `ComputationID -> ResultRecord` 索引，并在昂贵计算前给出
exact hit、失效原因或可复用结果提示。FastCDC、块级 Merkle DAG、通用 block store、跨机器
共享缓存、垃圾回收、跨输入等价推断和细颗粒度部分结果重算均延后；它们不是当前身份契约成立
的前提。

### 8.7 Computation、单向依赖与逻辑身份

后续统一使用 `Computation` 表示“已经绑定具体数据对象、语义配置和必要实现条件的动作”。
View 是一种核心只读 Computation，而不是 FoldPlan 的附属对象：

```text
GraphViewID = ComputationID(
    operation = GraphViewDefinitionID,
    data = graph-producing ComputationID,
    context = current SequentialComputationHubID,
    semantic config,
    behavior-affecting implementation profile
)
```

GraphView 不知道自己被哪个 FoldPlan 或 per-fold PipelineResult 暴露，也不因 train / validation /
test 等读取面名称改变身份。FoldPlan 只组织已经成立的 per-fold PipelineComputations；真正改变
可见主体、关系、label、mask 或 evaluation scope 的条件进入 View definition / semantic config。

逻辑寻址对象遵守单向依赖与直接依赖最小化原则：父对象只引用直接组成部分，不向已经建立
身份的子对象临时注入语义，也不重复平铺所有间接依赖。影响子对象身份的 policy / config 必须
先成为稳定、不可变的小对象；父对象通过子对象 ID 间接依赖它们。间接依赖变化沿 ID 引用链
自然传播到父对象，不形成 Plan 与 child 之间的循环依赖。

Fold 随机性采用框架约束的显式 SeedPolicy。用户提供 master seed；框架按版本化固定规则从
`master seed + fold_key + random purpose` 派生各 fold、各随机用途的 seed。派生 seed 可以写入
manifest 供检查，但因为可以重新计算，不作为第二份独立身份事实。每个 per-fold PipelineComputation
直接依赖 SeedPolicy 与 fold_key；只有协议要求一次全局求解 assignment 时，才额外依赖共享
SplitAssignmentComputation。FoldPlan 只通过 child IDs 间接传播变化，不能反向给 child 注入 seed。
外部可用 `(FoldPlanID, fold_key)` 定位 child，不要求全局 FoldID。

Computation 的结果由其完整输入与语义条件唯一决定，因此结果查询采用单向索引：

```text
ComputationID -> ResultRecord
```

下游逻辑依赖只引用 producer ComputationID 或 non-executing ComputationHubID；resolver 在执行或
读取 Computation 结果时通过这个索引取得已物化 Result。结果载荷可以保存 `payload_checksum`
以检查文件损坏、传输错误和未声明的非确定性，
但 checksum 不构成第二套科研身份。同一个 ComputationID 产生不同 checksum 属于隐藏依赖、版本遗漏或
确定性契约破坏，应当报错，而不是接受为两个合法 MetricResult。

公开概念继续使用 `ID` 表示身份职责，不把实现机制写成 `*Hash`：`ID` 用于对象或计算身份，
`Key` 用于局部坐标，`Ref` 用于复合引用，`Digest` / `Checksum` 用于物理载荷完整性。ID 的编码
可以携带对象类型、schema / canonicalization 版本和哈希算法，但不采用暗示完整 IPFS 协议的
`CID` 命名。

大数据身份遵守“单次内容锚定，之后传递式逻辑寻址”：没有 HelixPipe producer 的外部数据只在
进入可信边界时建立一次内容身份；后续 IdentitySpace、Universe、View、FoldPlan、Metric 和
summary 都以 producer Computation 取得科研身份，只散列直接输入 ID、规范化逻辑
表达、semantic config 与必要实现条件，不为建立身份而重新扫描、执行或物化派生图。ComputationID
绑定的是 HelixPipe 后端无关的规范逻辑计划，不是原始 SQL 文本或某个物理执行计划；SQL 下推、
图后端、lazy execution 和 materialization 可以变化而不改变科研身份，只要其可观察语义严格
等价。若后端、近似算法、随机数实现或库版本会改变结果，它们就不再只是物理细节，必须进入
Definition、semantic config 或 implementation profile。

### 8.8 ComputationHub、主干收紧与只读旁支

HelixPipe 的实验对象组成一个 typed Computation DAG。此前暂称 `GraphComposition` /
`CompilationComposition` 的对象，本质上都是为下游压缩并传递依赖的 thin hub（薄依赖汇合点）。
现在需要进一步区分 hub 内部记录的关系；最终 class 名与 API 仍延后：

- `ParallelComputationHub` 表达互不依赖、可以并行成立的成员组合。它采用稳定 key 的不可变映射，
  成员顺序不进入身份；成员必须彼此不冲突、可交换，或具有显式且确定的合并规则。
- `SequentialComputationHub` 表达有因果先后的主干依赖。前后顺序进入身份；下游只依赖最新 hub，
  再通过 DAG 下钻完整 ancestry。
- 二者可以属于同一个 `ComputationHub` 对象族，但不能因为都承担“依赖 hub”功能而抹平并行与
  时序语义。Hub 不执行动作，也没有 ResultBundle。

Step 可以帮助用户组织任意层编排，但 PipelineDefinition 最终必须编译为规范的 Component / Hub
DAG。Step 名称、嵌套和展示顺序不进入身份。一个最小形状是：

```text
H0: previous SequentialComputationHub
C1 = Component(data, action_1, context=H0)
C2 = Component(data, action_2, context=H0)
P1 = ParallelComputationHub {slot_a: C1, slot_b: C2}
H1 = SequentialComputationHub(previous=H0, transition=P1)
C3 = Component(data, action_3, context=H1)
H2 = SequentialComputationHub(previous=H1, transition=C3)
```

如果两个动作会写入同一个语义位置且结果相互影响，就不能仅因为处在同一个 Step 而放进并行
hub；它们应改为时序依赖，或合并为一个拥有完整冲突策略的 Component。

`GraphViewDefinition` 产生的 QueryView 始终只读，不更新主干 hub。Metric 同样是可复用的只读
计算机械能力，而不是 Diagnostics 本身。以 QueryView / Metric 为主体、最终停在观察结果的组合
才是 Diagnostics workflow。若 MetricComputationID 被 Component 消费并据此推进新的
SequentialComputationHub，它就是 policy evidence；Metric 仍不成为主干写入者。当前跨 fold 汇总
停在观察结果，因此属于 Diagnostics workflow。

Owning data-affecting Component / Pipeline 通过 `Data World Derivation` 产生新的主干数据世界。
这个派生可以排除、转换或增加数据，不预设变化方向。另一个独立维度 `Scope Relation` 只比较
同一 FrozenResearchGraph 的可比 lineages 为后续承诺使用的 frozen membership：

```text
scope(next) = scope(previous)  -> preserve
scope(next) ⊂ scope(previous)  -> narrow（后一个范围只保留前一个范围中的一部分）
```

Scope 不包含 augmentation layer visibility 或 derived fact 数量。普通 QueryView 可以任意分叉
查询，但不会因此改变后续共同输入；只有 Component / Pipeline 把较小的 frozen membership 子集
固定为新下游数据世界时，Scope Relation 才是 `narrow`。这些都是语义关系，不新增同名通用
action / class / ID。

Augmentation 通过 `Sibling Fork` 与数据世界派生共同表达，而不是同一主干的 scope 扩张：

```text
common base producer
  |- base lineage: reuse base producer
  `- augmented lineage:
       AugmentationComponent(base producer) -> layer / delta
```

研究子图候选选择必须能看见可用的 task-independent augmentation facts，因此这些 augmentation
layers 已随 FrozenResearchGraph 的自洽产物保存；freeze 后无增强 / 有增强实验由
`GraphViewDefinition` 决定是否可见，而不需要再次执行 augmentation 或建立单独的通用
Augmentation Pipeline。每个 sibling lineage 随后分别遵守 preserve / narrow Scope Relation。
Fold-specific 或 leakage-constrained augmentation 留在对应 FoldTaskGraph Pipeline 内，必要时以
task-local delta 表达。不同 fold 也是共享同一 FrozenResearchGraph 的平行分支，彼此不要求存在
包含关系。

这一模型同时固定三种不能混淆的“不可见”：

```text
Source records
  -> compilation + Audit
PhysicalGraph
  -> sample / select / freeze
FrozenResearchGraph
  -> fold / task visibility
FoldTaskGraph
```

- 在 compilation 中因有效性、可信度、阈值或冲突规则被排除的 record 进入 Audit evidence，从未
  成为 PhysicalGraph fact，同一运行的后续研究子图或 fold 不得把它当作隐藏图事实复用。
- 已进入 PhysicalGraph、但未被本次研究子图选中的 fact 仍是有效物理事实；它不是 drop AuditFact，
  其他研究子图 Pipeline 可以选择它。
- 已进入 FrozenResearchGraph、但在某个 fold 中不可见的 fact 仍是共同研究事实；它只是 task
  visibility 的结果，不是无效事实。

候选选择依据、未选候选和 fold visibility 应保存在对应 PipelineResult 的 manifest、provenance
或 diagnostics 中；不要把它们伪装成 data-change AuditFact。

### 8.9 Step、Pipeline 与复现边界

`Component` 是具有严格数据处理语义的原子 Computation；`Step` 是可以嵌套任意层的组合编排器，
可以组织 Components 或其他 Steps。最内层同一 Step 直接拥有的 Components 是组合关系，不读取
彼此输出；若一个动作必须消费另一个动作的结果，应把它们合并为一个完整 Component，或放入
具有单向依赖的前后 Steps。Step 之间可以形成可分支、可合并但无循环的 DAG。

Step 不提供稳定复现边界，也不拥有科研语义上的 StepResultBundle。实现可以让 Step 返回临时
运行时对象，帮助父级编排器传递数据和收集 facts，但重命名、重新嵌套或调整不改变真实依赖的
Step 分组，不应改变 Component / Pipeline ComputationID。Step path 属于可查询的 plan / run
编排坐标，不进入 Component 的核心哈希依赖。

`Pipeline` 是根级组合 Computation。其边界不由“包含多少 Step”决定，而由是否产生一个语义
自洽、可被下游独立消费并具有完整逻辑 checkpoint 的产物决定。Physical Graph、Frozen Research
Graph 和需要独立恢复的 per-fold TaskGraph 各自由一个 Pipeline 产生。PipelineDefinition 已包含
规范化后的完整 Component / Hub DAG；PipelineComputation 不再另外散列一个所谓 final semantic
composition，因为那只是内部 DAG 的冗余重复。最终数据世界属于 PipelineResult，而不是新的
上游依赖输入。一个 Pipeline 只有一个主要自洽语义产物；Audit、provenance、manifest 和 storage
bindings 是该 Result 的不同读取面，不是多个逻辑依赖输出。

下一个 Pipeline 只把上一个 PipelineComputationID 作为直接上游，不展开其内部 Step、Component
和 Composition。上游 ID 传递式承诺完整 ancestry；与此同时，框架必须保存可查询的
ComputationRecord，使用户能够从该 ID 下钻到内部 DAG、Audit、policy 和 SourceSnapshot。Hash
本身不能反向解析上下文，“封装”不等于删除 provenance。

Pipeline 的完整 checkpoint 是逻辑完整而非物理全量复制：后端可以用 base checkpoint、scope、
delta 和 manifest 恢复完整数据世界。PipelineResultBundle 由 PipelineComputationID 索引，负责
储存、恢复、完整性检查和用户可读投影；它不是下游依赖节点。ComponentResultBundle 同理属于
执行结果层。若中间 ComponentResult 未通过预设断点或缓存保存，则当前需要从最近 Pipeline
checkpoint 重放；未来 exact delta run 可以复用相同前缀并执行变化部分，但不得建立第二套身份。

当前图实验的主干 Pipeline 边界收敛为：

```text
PhysicalGraph Pipeline
  -> FrozenResearchGraph Pipeline
      -> FoldTaskGraph PipelineComputation[fold_key]
```

先 sample / select / freeze，再 split。所有 fold 共享同一个 FrozenResearchGraph；fold 之间只因
split assignment、mask、visibility、cold-start、leakage policy、fold-specific negative sampling
或 task-local augmentation 不同。不能为了每个 fold 重新采样研究子图，否则跨 fold 比较混入了
frozen membership 变化。模型实际可见图可以不同，但都是同一 FrozenResearchGraph 的投影。

同一个 `FoldTaskGraphPipelineDefinition` 按稳定 `fold_key` 实例化为多个独立
PipelineComputation。把全部 folds 塞进一个 PipelineResult 会让失效、恢复和消费边界过粗；反过来，
也不需要复制多个 PipelineDefinition。每个 per-fold checkpoint 在逻辑上完整，物理上可以由共享
FrozenResearchGraph checkpoint 加 masks、labels、task delta 与 manifest 恢复。

如果 split assignment 必须一次全局求解，可以先建立共享 `SplitAssignmentComputation`；每个
fold Pipeline 依赖它和自己的 `fold_key`。seed 由外部 seed policy、master seed、fold_key、用途
和版本化固定规则确定。fold 不反向依赖 FoldPlan。

`FoldPlan` 不是 Pipeline 或 Computation，也没有 Result / checkpoint。它是
`ParallelComputationHub` 的一个领域化用途，以稳定 keyed mapping 组织已经成立的 per-fold
PipelineComputationID。list 顺序不进入身份；任一 child 改变会改变 FoldPlanID，未改变的 child
仍可复用。跨 fold diagnostics binder 先把该 hub 展开为明确的 per-fold QueryView ComputationIDs，
再绑定给 Metric；Metric 本身不读取 FoldPlan。当前工作流停在观察结果，因此属于 Diagnostics，
不是 FoldPlan 的输出。

### 8.10 当前明确延后的内容

- GraphPredicate、member set 和 metric dependency plan 的最终类名；
- metric-facing immutable facade、SubjectSet 和 expression node 的最终类名与 API；
- GraphOperator backend protocol、能力发现和执行路由规则；
- node / edge subject result 的最终 schema；
- summary field 与 evidence reference 的具体 API；
- eager materialization、lazy replay、缓存和分页策略；
- SourceSnapshotID 覆盖的文件角色、外部 checksum、parser / schema 与多文件 snapshot 契约；
- component / pipeline result bundle、AuditFact context、audit segment 与 run envelope 的最终 schema；
- manifest、storage reference 与多个逻辑 artifact 共享物化内容的具体格式；
- ComputationHub 对象族、旧 GraphComposition / CompilationComposition 迁移、freeze computation
  和 task-local artifact 的最终类名与 API；
- 用户指定 base run 的增量比较运行：未来可以复用相同 component 前缀并重跑变化后缀；更细的
  record-level delta 只由具有显式增量契约的 component 提供。base run 只是执行提示与比较坐标，
  不进入新 ComputationID，增量路径必须与完整重跑语义等价；当前阶段不以实现该能力为主；
- identity space、edge identity 和 record-to-edge provenance 的物理储存；
- task target、negative sample 和 visibility 在统一图查询中的最终字段形状；
- 具体 Web / notebook / MCP 界面与交互。

ADR-019 第 5.1 / 5.2 节、glossary 的 Diagnostic Metric / Metric Result 和 decision map
D19 / D20 已同步当前结论：metric 只处理完成 record -> graph 编译后的 canonical node /
edge；relation record 的去重、冲突解决、聚合与 lineage 属于受 Audit 保护的 graph 编译世界。
Metric-facing facade、表达式节点和后端协议仍保留在本临时记录中，待真实 API 设计时再正式化。

## 9. 尚未正式敲定

以下内容不应从本临时记录直接推导为最终契约：

- 上述结论应分别归入哪些 ADR，以及是否需要新 ADR；
- `GraphViewDefinition` 导出的后端无关查询表达的最终对象名和 API；
- 实体选择与关系选择冲突时的图闭合规则；
- task view builder / splitter 的最终 component 名称和文件边界；
- 复现与检查系统、图诊断和图探索工具的最终模块边界；
- 第一版图可视化专题的具体科研问题与交互形式。
