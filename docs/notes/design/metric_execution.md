# Metric 执行与结果查询延后工作记录

> 状态：延后的实现设计线索，不是 ADR，也不是当前 Metric API、backend protocol 或结果 schema
> 契约。
>
> 更新时间：2026-08-04。
>
> 本文件从已退役的 `graph_view_design_working_notes.md` 中保留尚未被正式文档接管、但未来设计
> Metric 执行层时仍可能有用的内容。当前科研指标设计应先读
> `graph_diagnostics.md`；只有进入 Metric API、执行路由或结果查询专题时，
> 才需要读取本文件。

## 1. 已由正式文档拥有的前提

本文件不重复论证以下结论：

- MetricFormula 是与具体 Data binding 解耦、声明唯一形式 GraphView receiver 且不感知具体
  ontology 的统计图算法定义；具体 MetricComputation 绑定 immediate GraphViewComputationID、
  参数和行为条件；
- Formula 预声明参数和有序返回的基础结构类型；完整有序返回共同形成一个主要输出；
- FormulaDescription 独立承担开放的人类可读名称、说明与文字模板，并与 MetricFormula 共同组成
  RegisteredFormula；它不改变计算 identity；
- GraphScopeDefinition 取代 GraphViewDefinition 当前术语，负责在 Envelope 或输入 View 上正向
  声明范围；GraphView 是图值，GraphViewExpression 是所有返回合法 GraphView 的表达式类别；
- 运行前由全部声明、Factory、preset 与静态 policy 展开形成不可变 Typed Expression Tree；实验
  树保留作者推导，单个节点内部可以规范化，Computation DAG 只提升可依赖、复用或恢复的语义
  节点；
- Metric 是最小有效统计证据单元，MetricFormula 是其内部 Action，不新增 FormulaComputation；
- GraphWorldEnvelope 联合 population 与 relation-layer 条件，表示具体 View 的最大可读图世界；
  GraphScopeDefinition 在 bound Envelope 或输入 View 内以正向 entity / relation clauses 与 endpoint closure
  描述实际可见总体；
- 具体 Pack 绑定的 root GraphView allowed content 决定第一版 Factory 的稳定候选空间，present
  content 只提供实际证据与处置；
- Factory 是 Pack authoring 阶段展开后消失的 preset / 语法糖，不是 Computation、Hub child、
  Metric 位置或 Comparison identity；
- 每个具体 DiagnosticPackComputation 绑定唯一 root GraphViewComputation，并以正式 Metric /
  ComputationHub evidence 结构形成默认公共执行、引用、checkpoint 与读取边界；完整 typed
  ancestry 可以包含 Metric -> GraphView -> Metric，GraphViewComputations 通过普通 dependencies
  存在；MetricComputationID 用于 Pack 内失效、复用和下钻；
- MetricResult 由 producer MetricComputationID 索引，Result 不进入逻辑依赖 DAG；
- MetricResult 可以保存或引用主体级值、完整 member sets 与 partitions，并通过 Graph Anchor
  绑定实际输入 GraphViews、typed subject kind、identity space 和表达谱系；
- 任意 Result leaf 先沿 Graph Anchor 恢复唯一最近 GraphView，再用 evidence-indexed select 与显式
  context select 查询直接主体和更多图上下文；payload 不自动产生局部图；
- application 层可以把 typed Partition return coordinate 声明为动态 axis，将一个 Formula 应用于
  每个实际 group；整个 application 形成一个 Metric computation 和 keyed MetricResult，per-group
  executions 不形成动态 Computations 或 Hub children；
- Pack 必须保证 Metric evidence 与 bound universe 可读取或确定性恢复；per-Metric 物化属于内部
  storage / performance policy，不建立公共 Result identity；
- Pack Projection 可以调用 Result Algebra 对已有 evidence 做标准、有类型读取；
  ComparisonProjection 只并列两个 PackResults，不执行 Formula、不产生新 Result，也不自动
  subject alignment；可计算 Comparison / Delta 延后；
- GraphView、Metric 和终止于观察结果的 Diagnostics 保持只读；只有 owning Component /
  Pipeline 能推进主干；
- Audit 使用 AuditQuery，不与 GraphView 共享领域对象名；
- HelixPipe 拥有实验身份、范围、可见性、来源和结果解释契约，成熟后端拥有查询优化和机械
  图算法。

这些边界当前由 ADR-019、ADR-020、ADR-024、ADR-028、ADR-029、ADR-030、ADR-031、ADR-032、
ADR-033、ADR-034、glossary、decision map 和 awareness model 共同表达。
如本文件与正式文档冲突，以正式文档为准。

## 2. Formula、factory 与 executor 的当前边界

`MetricFormula` 是声明怎样在一个不带具体 ontology 角色的形式输入图上计算统计证据的不可变图
算法 Action；Formula declaration 本身不绑定实际 GraphView。它不直接消费 `InteractionStore`、
DataFrame、数据库连接、文件、pipeline 内部状态或上游 MetricResult，也不解释具体主体、
GraphScopeDefinition 或 backend identity。

Pack 先通过 GraphScopeDefinition 或其他 graph-valued preparation expression 形成 Formula 所需的
input GraphView，再由 MetricComputation 绑定该 immediate GraphViewComputationID。Formula 内部
可以使用匿名 GraphOperator、EntitySet、RelationSet、Mapping、Partition 与 Scalar 局部节点，但
缩小 graph operator 可读 entity / relation universe 的 ontology-aware Selector、type、category、
source、task role 和 relation-layer 条件位于 Formula 之外。Formula 可以用固定 graph-formal
attribute axis 的有类型不透明绑定值推导评价主体或其他非图值数学局部，但不能用它形成隐式局部
GraphView。ADR-028 的 `universe` 可以继续作为未来表面关键词候选，当前只固定 Formula 声明且仅
声明一个形式 GraphView receiver；实际 input GraphView 由 MetricComputation application 绑定。

Binding 只负责 input View 类型检查、参数规范化和 capability requirement 检查；不执行 View、
枚举实际成员、检查空集、过滤关系、改变方向、对齐 identity spaces 或根据 payload 改写 Formula。
执行器解析实际输入后，按 Formula 已经声明的有序返回签名以及 empty、zero、undefined 与
not-applicable 行为产生一个主要输出。

Factory 与 binding 不再是同一个概念。Factory 是参数化枚举策略：Pack authoring 根据具体 root
GraphView 的冻结 allowed-content contract、作者指定的 RegisteredFormulas、图值准备规则与枚举
参数，在运行前展开成零个或多个规范 MetricComputations 及其 preserving / narrowing
GraphViewExpressions；present content 不改变 children。Factory 不能回到上游 graph producer 枚举
sibling Envelopes。展开后 Factory 消失，Pack 保存完整 Typed Expression Tree、提升后的
GraphView / Metric Computation ancestry 与正式 Metric / Hub evidence 结构。

Formula 可以调用注册的 GraphOperator，从输入 GraphView 推导邻域、端点、
ConnectivityPartition、路径、局部 GraphView 或其他匿名 value。GraphOperator 不拥有具体 identity、
ontology-aware Selector 或隐藏的 receiver scope 收窄；它可以在 ADR-033 的受限边界内根据不透明
axis value 推导评价主体。

`FormulaDescription` 为 Formula 整体、输入 GraphView、参数和有序结果提供可自定义名称、说明或
文字模板。它与 MetricFormula 共同组成 RegisteredFormula。框架不固定 `reference_graph` 等科研
角色词表，也不从最终集合自动推断参照总体；同一纯 Formula 可以拥有多个不同说明的注册包装。

不再需要 MetricDefinition 或 FormulaComputation。第一版不支持 Formula 调用 Formula，也不让
Formula 消费上游 MetricResult 做普通聚合；标准 value 运算使用 Result Algebra。Formula 中需要
被后续正式计算消费的 graph-valued node 在编译时提升为 GraphViewComputation，Pack 因而可以具有
Metric -> GraphView -> Metric ancestry。最终 Pack facade、Factory、RegisteredFormula registry、
expression node、GraphOperator、GraphPredicate 与 Result Algebra 的类名、调用语法和规范化计划
仍未决定。

Partition-mapped Formula application 是 application 层组合，不是 Formula composition 或动态
Factory。其静态声明保存 source MetricComputationID、typed Partition return coordinate、group
binder、graph context binding、Formula 与处置规则；运行时 group keys 只形成一个 mapped
MetricResult 的动态 axis。每个 group-local GraphView 与 Formula execution 保持 node-local，除非一
个静态 graph-valued expression 真正跨出当前 Action 成为独立 Metric receiver，才由编译器自动
promotion。

## 3. 统一计算计划不要求单一执行后端

统一、可重放的 DiagnosticPack plan 不保证整个类型化表达结构与 Computation ancestry 能够翻译
为一条普通 SQL。未来执行路由至少可能
出现三种形态：

1. `SQL-native`：字段选择、集合运算、join、group 和常见聚合由 table backend 执行；
2. `hybrid`：可下推部分由 table backend 执行，connected components、neighborhood 或其他
   GraphOperator 由图算法后端执行，再通过隐藏的 canonical identity 对齐；
3. `materialized pure function`：GraphView 先形成标准不可变输入，再调用用户纯 Python 公式。

这些形态必须保持相同的 GraphView、MetricComputation、MetricResult 与 Pack checkpoint 可观察
语义。HelixPipe 负责表达式边界、类型、身份恢复和执行路由；predicate pushdown、join ordering、
索引选择、数据库缓存和成熟图算法实现仍交给具体后端。

未来若某个用户算法成为常用能力，可以评估是否注册为 GraphOperator 并提供多个 backend
实现。是否提供完整 Python fallback、如何发现 backend 能力、哪些操作必须支持 pushdown，
当前均未决定。

## 4. MetricResult 查询与下钻方向

Summary、table、plot-ready data、sample 和 dump 都应从 Pack result 进入相应 MetricResult，并
通过 Result Algebra 做标准读取；局部图则必须使用 Graph Anchor 回到准确 GraphViewExpression
并精确重放。它们都不能各自维护一套 metric-specific 事实、重新解释 Formula，或从 Set /
Partition payload 猜测 induced subgraph。

规范下钻先恢复 leaf 唯一最近的 graph-valued ancestor，再把已经成立的 membership、distance、
partition 或其他 evidence 编译为 subject select；incident、induced、N-hop、path witness 等更多图
上下文必须由显式 context condition 决定。该读取 normal form 不把原始 Formula / GraphOperator 的
数学计算改写成普通过滤。

支持下钻的投影元素未来需要携带 machine-readable evidence reference。其最小语义至少应能
定位：

- producer DiagnosticPackComputationID；
- MetricComputationID、Formula ordered return position、表达式 source mapping 与内部 ancestry；
- 实际 input GraphViewComputationID 与相关 GraphViewExpression coordinate；
- typed subject kind；
- result group、member condition 或其他结果内坐标。

具体字段和编码尚未决定。客户端只应把 evidence reference 交回统一查询入口；后端据此读取
MetricResult 的主体级索引，按需返回分页 node / edge members、局部成员集合、属性、provenance
或下一层 reference。需要图值时，后端先沿表达树回溯到准确图值节点或 checkpoint，再沿
Computation DAG 与节点内部表达式前向重放。客户端不得重新计算 ConnectivityGroup membership、metric
formula、局部子图或 graph semantics。

典型下钻方向当前是：

```text
DiagnosticPack summary
  -> MetricComputationID + Formula ordered return position
  -> MetricResult node / edge members + Graph Anchor
  -> exact GraphViewExpression replay / subject query
  -> canonical node / edge detail
  -> provenance
  -> source records and Audit evidence
```

主体级结果是按需物化、缓存还是重放，属于 storage / performance policy，不改变这条只读
查询语义。

两个 Packs 的默认 Comparison 是这一读取模型上的 experiment-aware 元 Projection。两侧使用相同
MetricFormulaID、相同规范参数且候选关系唯一时并列呈现；同一 Formula 多次绑定造成歧义时，
不按 Factory 路径、生成顺序或显示名称猜测。单边或歧义 Metric 分别呈现。每侧 evidence
reference 仍独立指回自己的 Pack，当前不构造联合 subject-level 结果。完整决定见 ADR-030 与
ADR-031。

## 5. 当前明确延后

- DiagnosticPack facade、Pack result、FormulaDescription、RegisteredFormula registry、
  GraphScopeDefinition、expression node、mapped application、result/context select、Result Algebra
  和 GraphOperator backend protocol 的最终 API；
- immutable Typed Expression Tree、Computation lowering、source mapping 与能力发现；
- node / edge result、member set、Graph Anchor、replay coordinate 和 evidence reference 的最终
  schema；
- eager materialization、lazy replay、缓存、分页和 dump 格式；
- summary、table、plot-ready projection 与客户端查询协议；
- 可计算 Comparison / Delta、跨 Pack subject alignment、missing policy 与联合 evidence 协议；
- 用户可读 identity projection、edge identity 和跨 identity space 对齐的物理实现；
- task target、negative sample 和 visibility 在统一查询中的最终字段；
- Web、Notebook、CLI、MCP 和可视化消费者的具体接口。

重新进入本专题时，应先从已经确认的科研指标和真实查询用例反推最小表达能力，不从本文件
直接生成完整类层次或通用 DSL。
