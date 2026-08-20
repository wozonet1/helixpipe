### **ADR-032: 确立实验表达树、图锚定与 Computation 提升边界**

**状态：** 部分由 ADR-033 取代；由 ADR-034 补充
（Partially superseded by ADR-033; amended by ADR-034）

**仍然有效：** Typed Expression Tree、节点内部规范表达式、Computation 提升、唯一形式 GraphView
receiver、GraphScopeDefinition、GraphViewExpression、Result Algebra、Graph Anchor、exact replay
与 Pack evidence 边界。

**已不再有效：** 第 6 节中“类别、来源、关系层、端点角色和阈值等所有相对具体选择都必须在
Formula 外形成输入 View”的过宽回答。

**当前规则：** 见
[ADR-033](033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md)。缩小图算法可读
universe 仍由上游 GraphView 表达；Formula 可以用固定 graph-formal attribute axis 的不透明绑定值
推导评价主体或其他非图值数学局部，但不得据此隐藏 graph scope 变化。

**后续补充：**
[ADR-034](034-result-rooted-replay-and-partition-mapped-formula-application.md) 保留 Formula 不调用
Formula、ResultID 不进入 dependency DAG、冻结表达树、Graph Anchor 与自动 promotion；新增
result-rooted nearest-graph replay 和 application-level Partition mapping。Mapped application 的
动态 groups 只形成一个 MetricResult 内的评价轴，不动态改变 Pack / Computation topology。

**决策形成日期：** 2026-07-23

**正式记录日期：** 2026-07-23

**Awareness basis：**

- Semantic authority:
  - author-aware 主导实验声明怎样在运行前展开为完整、可解释的类型化表达结构，以及不同公共
    小型语言怎样保持各自责任；
  - graph-aware 主导 GraphView、GraphScopeDefinition、MetricFormula 与图值中间表达式各自能够
    看见和产生什么形式结构；
  - computation-aware 主导表达结构怎样提升为 Computation、怎样形成依赖 DAG、图锚点与确定性
    重放；
  - experiment-aware 主导为什么组合这些声明、哪些根属于同一次实验计划，以及比较和解释坐标。
- Supporting: biology-aware 只通过既有 canonical identity、provenance 与 Audit drill-down 提供
  事实回查，不进入不感知具体 ontology 的图表达式选择和计算。
- Recorded as: decision-time reasoning；本 ADR 定义的是一个显式 cross-awareness root model，
  每种 awareness 仍对自己的原生问题保留语义主导权。

**修订关系：**

- 部分取代 ADR-019：保留统一 query compiler / backend mechanics、Definition -> bound
  Computation -> Result 与只读 query / owning write action 分层；取代 Formula 消费独立集合或
  上游 Metric outputs，以及 GraphViewComputation Action 只能来自范围 Definition 的回答。
- 部分修订 ADR-020：保留 `Data + Action / Policy + thin Context / Hub + behavior conditions`、
  Computation / Result 分离、Hub 无 Result、Pipeline checkpoint 与复用颗粒度；修订
  GraphViewComputation 的 Action 只能是 GraphViewDefinition，以及 Hub 承载完整只读推导顺序的
  回答。
- 部分取代 ADR-024：保留 GraphView 端点闭合、Formula 不绑定具体 subject identity、Selector
  位于 Formula 外、丰富 MetricResult 与 AuditQuery 分层；取代 Formula 隐式读取 bound
  GraphView 完整总体、可选 `universe`、独立 value producers 与纯 Metric / Hub ancestry 的回答。
- 部分取代 ADR-028：保留 MetricFormula 对形式图结构的计算、有序返回、FormulaDescription 与
  RegisteredFormula；取代 Formula 可以脱离形式图 receiver、把上游 Mapping / Partition /
  MetricResult 当作普通形式输入，以及 binding 负责把任意 Result producer 接入 Formula 的回答。
- 部分修订 ADR-029：保留 Metric 是最小有效统计证据、DiagnosticPack 是公共 checkpoint、
  MetricComputationID 是内部复用和下钻单位；修订 Pack 的完整计算 ancestry 只能是
  Metric / Hub DAG，以及 Metric 之间只能通过 Result-shaped 输入继续计算的回答。
- 部分修订 ADR-030：保留双 Pack Comparison 只并列、自动 alignment / Delta 延后；修订
  Projection 完全不能调用任何标准结果运算的回答。
- 部分修订 ADR-031：保留 GraphWorldEnvelope、正向范围选择、Factory 展开后消失、allowed /
  present content 与唯一 root View；将 GraphViewDefinition 当前术语取代为
  GraphScopeDefinition，并明确 Factory 与完整 allowed-content hierarchy 都在运行前静态展开。

#### **背景 (Context)**

ADR-028 至 ADR-031 已经建立 Formula、Metric、Pack、Projection、GraphWorldEnvelope、正向
GraphView 和 Factory 的第一版边界。但把真实连通性指标带入这套模型后，出现了四个相互关联的
不对称。

第一，MetricFormula 一方面被要求尽可能接近数学图算法，另一方面又允许不绑定图、消费任意上游
Metric outputs，并用另一个 Formula 完成普通聚合或差值。结果是“图算法”和“结果容器运算”被
放进同一抽象；Formula 不再能说明自己始终是在什么图上进行计算。

第二，GraphViewDefinition 被描述为产生 GraphView 的唯一 Action，但 Formula 内部同样可能先
得到一个有明确图语义的子图，再从该图提取 EntitySet、Partition 或 Scalar。若只保留最后的
value payload，用户从连通分量成员下钻时只能猜测诱导子图，无法精确恢复当时的方向、关系层、
端点闭合和中间图条件。

第三，Pack 被规范化为纯 Metric / Hub DAG，Metric 之间只允许消费前序 Metric evidence。但合法
计算可能是：

```text
Metric
  -> Formula 中可追溯的图值节点
  -> 后续 Metric
```

如果把这个图值强行伪装成 MetricResult 的局部 payload，后续计算无法使用普通 GraphView 能力；
如果把每个 Formula 内部 operator 都提升为独立 Computation，又会把执行细节错误升级为科研
身份。

第四，Factory、preset、表达式、Computation DAG 与 Hub 都曾被部分用于表示“计算顺序”。这混淆
了作者怎样声明实验、编译器怎样保存完整推导、哪些节点值得独立复用，以及运行时究竟执行哪些
依赖。特别是配置在运行前已经冻结、GraphWorldEnvelope 与 Scope Transition 又持续传播 allowed
contract 时，Factory 没有理由等待实际 payload 才决定 Pack topology。

这些问题不是某个后端或 API 的局部缺口，而是缺少一套从作者表达、类型化图计算、Computation
identity 到 Result 下钻的一致编译模型。

#### **决策 (Decision)**

##### **1. 运行前形成不可变的类型化实验表达树**

每个实验声明在运行前完成 preset、Factory 和静态 policy 展开，形成完整的
`Typed Expression Tree`（类型化表达树）。它保存作者声明的原始推导结构和每一步为什么存在，
不是运行时根据 payload 临时补出的执行计划。

表达树中的节点可以具有 `GraphView`、`EntitySet`、`RelationSet`、`Partition`、`Mapping` 或
`Scalar` 等基础返回类型。它覆盖：

- GraphWorldEnvelope 与 GraphScopeDefinition 的静态绑定；
- MetricFormula 的图根植表达式及其局部图 / value 节点；
- Pack 中预先声明的 Metric、图值派生和 Metric 依赖；
- Result Algebra 的标准读取运算；
- Factory / preset 展开后的规范声明；
- 作者为实验步骤提供的解释性 annotations。

运行开始后，不允许根据 present members、Formula 结果或模型结果新增、删除或重新连接表达树
节点。运行时只负责执行、materialization、cache hit、warning、disposition 和等价 backend
选择。若未来开放类别无法由冻结 ontology / registry / Envelope allowed contract 表达，必须另行
设计动态计划机制，不能静默放宽当前不变量。

整个实验可以有多个 Pipeline 与 DiagnosticPack terminal roots。冻结表达计划可以列出这些根及其
依赖，但当前不新增覆盖所有 roots 的 `ExperimentComputation`；每个 Pipeline 和 DiagnosticPack
继续拥有自己的公共 checkpoint 与生命周期。

##### **2. 实验表达树、节点内部表达式与 Computation DAG 分层**

三个结构承担不同责任：

```text
Experiment Typed Expression Tree
  = 作者 / 编译器视角的完整逐步推导

node-local normalized expression
  = 单个声明或 Action 内部的规范计算

bound Computation DAG
  = 被提升为独立身份、依赖、复用和 checkpoint 的执行节点
```

实验表达树保持作者原意和完整层级，不因为局部运算满足交换律、结合律或后端优化条件就重排。
只有每个节点内部的表达式可以在不改变可观察语义时规范化、简化或路由到等价 backend。

从 Result 下钻时，表达式视角沿结果向输入回溯，回答“这个结果由哪一步图表达式产生”；执行时，
Computation DAG 从 producer 向 consumer 前向传播，回答“哪些已经绑定的计算必须先成立”。二者
是同一冻结实验声明的两种投影，不是两套互相竞争的科研身份。

表达树可以包含没有独立 ComputationID 的内部节点，因此表达树能表达的结构多于 Computation
DAG。反过来，每个正式 Computation 必须能映射回其拥有的表达节点和直接 producer dependencies。

##### **3. Computation 提升继续遵守可复用、可依赖且颗粒度足够大的标准**

表达式节点只有满足以下至少一种条件时，才提升为独立 Computation：

- 产生一个会被后续正式表达式依赖的 GraphView；
- 一次正式 MetricFormula 调用产生最小独立有效统计证据；
- 被另一个 Pipeline、DiagnosticPack、Component policy 或 Comparison 明确依赖；
- 需要作为独立 checkpoint / replay 起点恢复；
- 被多个上层计算共享，并且共享的是完整语义结果而不是一次后端临时优化；
- 结果会被用户反复独立读取，且其颗粒度达到 Metric 或根级 artifact 的语义单位。

Formula 内部某次集合过滤、某个 GraphOperator 调用、标量加法、单条 AuditFact 或 renderer 的
局部步骤不因可缓存就自动成为 Computation。后端仍可做 common-subexpression elimination、
predicate pushdown 或临时缓存；这些优化不产生新的科研身份。

作者不需要手工指出两个相同 View / Selector expression 应共享。规范化后的语义和依赖相同，
编译器就应识别同一个可提升节点或共享机械执行；语义不同而 payload 偶然相同，仍是不同
Computation。

##### **4. GraphScopeDefinition 取代 GraphViewDefinition**

`GraphScopeDefinition`（图范围定义）是在 bound GraphWorldEnvelope 或输入 GraphView 上正向声明
当前可见范围的 author-aware Definition：

```text
GraphScopeDefinition
  = positive entity selection clauses
  + positive relation selection clauses
  + endpoint closure
```

它定义的是“可以看见哪部分图”，不是 GraphView 这个 value 本体。它不绑定具体 Data、Envelope、
LayerMode、fold、Context 或 backend，也不执行。应用 GraphScopeDefinition 才是 Action，执行结果
是 GraphView。

该名称取代 GraphViewDefinition，是为了消除“Definition 定义 GraphView 对象全部语义”的误解，
不是把声明对象命名为英语动词。历史 ADR 中的 GraphViewDefinition 保留原文，并由状态指针说明
当前名称。

##### **5. GraphView 是图值，GraphViewExpression 是返回图值的表达式类别**

`GraphView` 是 identity-neutral、端点闭合、保持 canonical entity / relation identities 的只读
图值。它是名词和类型，不等同于产生它的 Definition 或 Computation。

`GraphViewExpression`（图视图表达式）表示任何返回类型仍为 GraphView 的类型化表达式节点。
它可以来自：

- GraphScopeDefinition 应用于输入图；
- MetricFormula 内部尚未执行最终 value extraction 的图值前缀；
- 一个已经声明的 Result coordinate 所指向的图值表达式节点；
- 其他保持当前 GraphView 不变量的只读图操作。

`GraphViewExpression` 是语义类别，不要求第一版建立同名公共 class。一个图值表达式只有在需要
正式依赖、复用、恢复或反复读取时才提升为 `GraphViewComputation`。

因此，GraphViewComputation 的 Action 不再限定为 GraphScopeDefinition：

```text
GraphViewComputation
  = input graph-valued producer
  + normalized graph-valued Action / expression
  + Envelope / scope conditions
  + thin Context / dependencies
  + behavior-affecting conditions
```

第一版公开图值表达式只允许产生同一 GraphWorldEnvelope 内 identity-preserving、endpoint-closed、
preserving / narrowing 的 GraphView。凝聚图、line graph、quotient graph、社区压缩图或产生新
relation identity 的 metapath projection 不属于 GraphView；它们暂以 `DerivedGraph` 作为未来问题
边界，不在本 ADR 定义身份、provenance 或 API。

##### **6. MetricFormula 是与具体 Data binding 解耦的图根植统计图算法定义**

MetricFormula 是与具体 Data 和 GraphViewComputation 解耦、可独立定义并通常通过
RegisteredFormula 注册复用的计算 Action。它声明对一个形式 GraphView receiver 叠加怎样的图
算法，但自身不绑定任何实际 GraphView，也不因应用于不同 GraphView 而改变 Formula identity。
Formula 可以在内部组合不感知具体 ontology 的 GraphOperators、集合 / 图结构运算和局部变量，
并预声明有序返回签名及其中的主要结果位置。实际 MetricComputation 绑定 Formula 与输入
GraphView 后执行该签名，框架再把返回值封装为相应 MetricResult evidence。

Formula：

- 声明且仅声明一个形式 GraphView receiver，不绑定具体 graph producer；
- 只能认识不带具体 ontology 角色的 graph topology、EntitySet、RelationSet、Partition、Mapping、
  Scalar 和参数；
- 不认识 drug、protein、ligand、PPI、DTI、source、LayerMode、fold、具体 identity 或 Pack root；
- 不使用 ontology-aware SubjectSelector 选择类别；
- 不把上游 MetricResult、Mapping 或 Partition 当作脱离图的普通 Formula receiver；
- 不调用另一个 Formula。

类别、来源、关系层、端点角色和阈值等相对具体的范围选择，必须在 Formula 之前由
GraphScopeDefinition 或其他 graph-valued preparation expression 形成输入 View。Formula 内部的
复杂拓扑和统计算法本身才是目的。

ADR-028 的 `universe` 表面关键词可以继续作为未来 DSL 候选，但不再表示可选、可缺失的 graph
receiver。当前语义要求 Formula 声明且仅声明一个形式 GraphView receiver；每次
MetricComputation application 再把它绑定到一个实际 input GraphView。该关键词、属性访问和最终
API 延后。

##### **7. MetricComputation 绑定已经准备好的输入 View，而不认识 Pack root**

具体 MetricComputation 由以下条件确定：

```text
MetricComputation
  = input GraphViewComputationID
  + normalized MetricFormula Action
  + normalized parameters
  + thin Metric Context / dependencies
  + behavior-affecting conditions
```

Pack 可以先从自己的唯一 root GraphView 生成 Formula 所需的 preserving / narrowing input View，
再把该 View 绑定给 MetricFormula。MetricComputation 只看到自己的 immediate input
GraphViewComputationID，不知道 Pack root 的 graph producer、Factory 来源、兄弟 Views 或呈现
位置。

Metric 继续是最小独立有效统计证据和可复用 Computation 单元。Formula 内部的图值节点若只用于
本次计算，保留在 Metric Action 内；若已经声明会被后续 Metric 消费，就在编译时提升为独立
GraphViewComputation。

##### **8. Result Algebra 承担标准 value 运算，Formula 不消费 Formula 结果**

`Result Algebra`（结果代数）表示 Result 类型自带的标准、有类型基础运算。例如对既有
MetricResult 的标量读取、计数、简单聚合、排序、集合交并和已定义的容器级变换。

Result Algebra：

- 由 Result 的基础类型和已注册标准运算定义；
- 可以被 Projection 调用；
- 不重新执行 MetricFormula；
- 不改变 Formula 的科研总体、分母、方向或 missing 语义；
- 不因为一次 accessor / aggregation 就建立新的 MetricFormula、MetricComputation 或
  MetricResult；
- 继承输入 Result 的 graph anchor 与 provenance。

因此 Projection 可以做“已有 evidence 的标准读取计算”，但不能接受任意 renderer lambda、发明
新的图算法、主体 alignment、科研分母或 Delta 语义。若一个计算需要新的图结构算法或独立科研
解释，它必须在运行前声明为 Metric；若需要跨 Pack 主体配对或差异语义，仍遵守 ADR-030 的显式
Comparison / Delta 延后边界。

第一版 Result Algebra 只服务读取和呈现，不作为后续 Metric 的 Data language。若未来真实需求
要求复用复杂 value-derived evidence，应重新判断它是标准代数、独立 Metric，还是新的
Computation 类别。

##### **9. 所有 MetricResult 都图锚定，固定表达式树支持按需精确重放**

`Graph Anchor`（图锚点）表示 Result 可以通过冻结表达树和 Computation ancestry，准确定位产生
它的 Formula application、输入 GraphView、内部表达式坐标与完整计算路径。标量、集合、Mapping
和 Partition 都保留图锚定；图锚定不表示它们的 payload 本身就是一张图，但引擎可以重新执行
产生它们的任意内部表达式。

下钻不得从当前 Set / Partition members 猜测一个 induced subgraph，也不得把 Result payload
反向解释成新的 GraphScopeDefinition。正确过程是：

```text
Result coordinate
  -> 沿类型化表达树定位 bound Formula、输入 GraphView 与所需内部表达式坐标
  -> 回到最近可恢复 checkpoint
  -> 沿 Computation DAG 与冻结的局部规范表达式前向重新执行
  -> 精确复现所请求的计算状态、evidence 或 GraphView
```

这种 exact replay 保留当时的 entity / relation membership、方向、关系层、endpoint closure 和
GraphOperator 语义。若用户从 Partition 的某个 group 下钻，引擎重新执行产生该 Partition 的
Formula 内部表达式，并在同一次重放中定位该 group 对应的成员和图上下文，再暴露相应局部
GraphView；作者和用户不需要预先保存或声明一个额外图值分支。Scalar 同样可以重放完整计算并
查看输入图与图值中间状态；只是 scalar payload 本身不被反向猜测为一个新的局部子图。

仅用于交互下钻的任意内部表达式节点都可以按表达谱系临时回放，不修改原 Computation DAG。
已经在运行前声明会被后续正式计算依赖的图值结果，必须在编译时把相应表达式节点提升为
GraphViewComputation。

当作者声明某个 Metric 的可重放图值结果会作为后续 Metric 的输入时，中间
GraphViewComputation 依赖上游 MetricComputationID 与规范 expression coordinate，或直接复用
已经提升的等价图值 ancestor；它不依赖 MetricResultID。Result 仍只是由 producer
ComputationID 索引的执行读取面。

##### **10. Pack 的正式 evidence 只包含 Metric，完整计算依赖可以经过中间 GraphView**

DiagnosticPack 继续是默认公共执行、依赖、checkpoint、summary 和查询边界。它对外组织的是
可以独立解释的 Metric evidence，因此 Pack evidence Hub 的正式 children 仍是
MetricComputations 或同域 nested Hubs：

```text
Pack evidence Hub
  ├─ Metric A
  └─ Metric B
```

中间 GraphViewComputation 是数据依赖，不是新的 Metric evidence，因此不作为 Pack evidence
Hub child。但 Metric 背后的完整 typed Computation ancestry 不再限制为纯 Metric / Hub DAG。
例如 Metric A 的固定 Formula 内部图值结果已经声明会被 Metric B 使用时，编译器把相应表达式
节点提升为 GraphViewComputation；正向数据与执行关系是：

```text
Pack root GraphView
  -> Metric A
  -> promoted GraphViewComputation
  -> Metric B
```

从 Metric B 向上回查 producer ancestry 时，同一关系表现为：

```text
Metric B
  -> GraphViewComputation
  -> Metric A
  -> Pack root GraphView
```

Metric B 绑定的是 GraphViewComputation，不是 Metric A 的 MetricResult。Hub 只组织 Pack 的正式
Metric evidence 及真实 Metric 因果 grouping，不保存表达树、不承担人类语义，也不因为某个 View
在时间上先执行就把它加入 Sequential Hub。直接 producer dependencies 已经完整表达图值链的
因果关系。

Pack result 继续通过 MetricComputationID 与 Formula 有序返回位置定位 evidence；表达式 source
mapping 和 graph anchor 支持从该位置回到完整图计算 ancestry，但这些读取坐标不形成
Result-level 依赖身份。

##### **11. Factory、preset 与 allowed-content 推导完全静态展开**

GraphWorldEnvelope、GraphScopeDefinition、Scope Transition 与上游 compilation 同时传播冻结的
allowed-content contract。只要 ontology / registry、Envelope axes、Definitions、Pack 声明和
配置在运行前不可变，Factory 就能在编译开始时根据静态契约展开。

“绑定 root View 后展开 Factory”表示编译期先解析该 root View 的符号 allowed contract，再完成
枚举和 binding；不表示先执行 root View、读取 present payload 后再展开。Factory 仍是展开后消失
的 authoring 语法糖，规范记录只保存完整类型化表达树与提升后的 Computation / Hub 结构。

若多个 Factory 或显式声明形成相同规范 GraphView / Metric 语义，编译器按规范 identity 自动
合并或共享；Factory 来源、调用次序和枚举路径不形成计算位置或冲突规则。

##### **12. 人类说明与计算结构平行，并通过 source mapping 连接**

不同作者对象负责说明自己的原生语义：

- GraphScopeDefinition 说明选择了什么图范围；
- FormulaDescription 说明 Formula 的数学目的、参数与有序结果；
- Result Algebra 的注册说明解释标准容器运算；
- 实验表达树 annotations 说明为什么在本次实验安排这一步。

这些说明不进入数学或图计算 identity。编译器保留作者声明到规范表达节点、Computation 和 Result
coordinate 的 source mapping，使定义端和呈现端能够使用同一说明来源；呈现端不需要重新解析
Formula 来猜测科学含义，计算端也不需要读取自然语言模板。

#### **不变量 (Invariants)**

1. 实验声明、Factory、preset 与静态 policy 在运行前完整展开；运行时 payload 不改变表达树或
   Computation DAG topology。
2. 实验表达树保留作者原始推导；只允许节点内部表达式在语义等价条件下规范化。
3. 只有足够大、可复用、可依赖、可恢复或反复读取的语义单位提升为 Computation；内部表达式
   optimization 不产生科研身份。
4. GraphScopeDefinition 定义输入图上的可见范围；GraphView 是图值；GraphViewExpression 是返回
   GraphView 的表达式类别，三者不得混称。
5. MetricFormula 是与具体 Data binding 解耦、声明一个形式 GraphView receiver 的可注册统计图
   算法定义；实际 GraphView 由 MetricComputation application 绑定。Formula 不消费上游
   MetricResult 作为普通 value input，也不认识 ontology 或具体 identity。
6. Metric 是最小独立有效统计证据；Result Algebra 的标准读取运算不伪装成 Formula 或新 Metric。
7. 每个 MetricResult 都可沿冻结表达结构图锚定；局部 View 必须通过回溯和精确重放恢复，不能从
   value payload 猜测。
8. Pack 的正式 evidence children 仍然只有 Metrics 或同域 Hubs，但这些 Metrics 的完整 producer
   ancestry 可以经过提升后的中间 GraphViewComputation；Pack Hub 不保存中间 View 或人类解释。
9. Result、expression coordinate、materialization 和 backend handle 不成为第二套逻辑依赖身份。
10. 第一版 GraphView 必须保持 canonical identities、同一 Envelope 与 endpoint closure；产生新
    identity 的 DerivedGraph 明确延后。

#### **拒绝的路径 (Rejected Alternatives)**

- **把 GraphScopeDefinition、MetricFormula 与 Result Algebra 合成一个万能 DSL：** 三者分别主导
  范围选择、图统计算法和 value 读取；统一表面语法会让类型权限与科学责任重新混在一起。
- **让 Formula 消费任意 MetricResult 并承担聚合、作差和呈现计算：** 普通容器运算会膨胀成大量
  没有独立图算法意义的 Metrics，并让 Formula 失去稳定图根。
- **把 Formula 内每个 expression / operator 都提升为 Computation：** 执行细节会污染科研身份，
  形成过细 checkpoint 和难以理解的 DAG。
- **只保存 Computation DAG，不保存作者表达结构：** 规范化、共享和 backend lowering 会丢失
  原始推导层级，无法解释某个 Result 对应作者声明中的哪一步。
- **让 Hub 保存实验语义或全部时序步骤：** Hub 是依赖压缩对象；把 View、Factory 和说明塞入
  Hub 会重新混淆依赖、内容与呈现。
- **从 Set / Partition payload 重建 induced subgraph：** 无法保证恢复原方向、relation layers、
  endpoint closure 和局部 GraphOperator 条件，会产生看似合理但语义不同的图。
- **等 root View 执行后再按 present kinds 展开 Factory：** Pack topology 与 identity 会依赖运行
  结果，并掩盖 allowed-but-absent 与未声明检查的区别。
- **现在新增 ExperimentComputation：** Pipeline 与 DiagnosticPack roots 已经提供 checkpoint 和
  跨根依赖；额外 wrapper 尚未保护新的生命周期或外部依赖不变量。
- **把凝聚图、line graph 等新身份图继续称为 GraphView：** 它们不再是 canonical graph 的
  identity-preserving 子图，需要新的 identity 与 provenance 规则。

#### **后果 (Consequences)**

**正面影响：**

- 作者声明、静态编译、Computation identity、Result 查询和图下钻使用同一条可追溯链。
- GraphScopeDefinition 与 MetricFormula 可以共享类型检查和 backend kernel，而不抹平各自
  公共语义。
- Pack 可以让上游 Metric 的可重放图值结果成为后续 Metric 的正式输入，同时保持 Metric
  evidence 与 Hub responsibility 清楚。
- Result 基础聚合不再制造伪 Formula，Formula 也不再承担任意 value programming language。
- 后端能够自动共享相同规范 View / expression，不要求用户在顶层手工声明缓存关系。

**负面影响 / 权衡：**

- 编译器需要同时保留作者表达 source mapping 和规范 Computation DAG，而不能只保存一份扁平
  plan。
- MetricResult 查询必须理解 graph anchor 与 replay coordinate，单独保存 payload 不足以支持精确
  下钻。
- 旧文档中的 GraphViewDefinition、可选 universe、Metric-to-Metric value inputs 和纯
  Metric / Hub DAG 术语需要通过状态与 living docs 渐进收敛。
- Result Algebra 必须保持小而标准；一旦允许任意用户代码，它会重新成为隐藏 Formula 系统。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 合法 MetricFormula 必须脱离任何 GraphView，只对任意 value inputs 计算，且 Result Algebra 或
  另一类明确 Computation 无法表达；
- 真实实验必须在运行时根据开放动态类别或 present payload 改变计划 topology，静态
  allowed-content contract 无法预先表达；
- 多个根必须作为一个不可拆分的外部依赖和生命周期 checkpoint 被引用，现有 Pipeline /
  DiagnosticPack roots 与普通依赖无法满足；
- 第一版研究问题必须产生新主体或新关系 identity，identity-preserving GraphView 无法表达；
- 标准 Result Algebra 持续不足，而复杂 value-derived evidence 又不具有独立 Metric 科研语义；
- 保存作者表达结构与规范 Computation DAG 被证明无法建立稳定 source mapping 或确定性重放。

#### **明确延后 (Deferred)**

- Typed Expression Tree、GraphViewExpression、Graph Anchor、Result Algebra、source mapping 和
  replay coordinate 的最终 class、field、schema 与 API；
- GraphScopeDefinition 的具体 selector / bool DSL、Python 表面语法和从
  GraphViewDefinition 的代码迁移；
- MetricFormula 的最终 receiver 关键词、表达式节点、局部变量、类型系统和 GraphOperator
  protocol；
- expression normalization、common-subexpression elimination、backend lowering、缓存、
  materialization 和 checkpoint 的机械实现；
- Result Algebra 的精确 operator catalog、版本和扩展注册边界；
- DerivedGraph 的 identity、provenance、Envelope、Scope 与 Metric 兼容设计；
- 动态 Factory、运行时开放类别和增量计划修改；
- 可计算 Comparison / Delta、跨 Pack subject alignment 与多图联合 evidence；
- summary、report、Notebook、CLI、Web、MCP 和可视化交互。

#### **关联文档**

- `docs/adr/017-programmable-graph-experiment-compiler.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/adr/026-author-aware-public-language-and-extension-boundary.md`
- `docs/adr/028-metric-formula-registration-and-runtime-binding.md`
- `docs/adr/029-metric-pack-and-domain-scoped-computation-composition.md`
- `docs/adr/030-pack-projection-and-comparison-boundary.md`
- `docs/adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
- `docs/current_focus.md`
- `docs/notes/design/metric_execution.md`
- `docs/notes/design/graph_diagnostics.md`
