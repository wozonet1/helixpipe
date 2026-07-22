# Metric 执行与结果查询延后工作记录

> 状态：延后的实现设计线索，不是 ADR，也不是当前 Metric API、backend protocol 或结果 schema
> 契约。
>
> 更新时间：2026-07-22。
>
> 本文件从已退役的 `graph_view_design_working_notes.md` 中保留尚未被正式文档接管、但未来设计
> Metric 执行层时仍可能有用的内容。当前科研指标设计应先读
> `graph_diagnostics.md`；只有进入 Metric API、执行路由或结果查询专题时，
> 才需要读取本文件。

## 1. 已由正式文档拥有的前提

本文件不重复论证以下结论：

- MetricFormula 是不绑定具体 GraphView 的抽象表达式 Action；具体 MetricComputation 把
  GraphViewComputationID 绑定为唯一 `universe` receiver，并把匿名局部集合或上游 Metric outputs
  绑定到显式形式变量；
- Formula 预声明显式输入、参数和有序返回的基础结构类型；完整有序返回共同形成一个主要输出；
- FormulaDescription 独立承担开放的人类可读名称、说明与文字模板，并与 MetricFormula 共同组成
  RegisteredFormula；它不改变计算 identity；
- Metric 是最小有效统计证据单元，MetricFormula 是其内部 Action，不新增 FormulaComputation；
- DiagnosticPack 是 Metric / ComputationHub DAG 的根级组合，也是默认公共执行、引用、checkpoint
  与读取边界；MetricComputationID 用于 Pack 内依赖、失效、复用和下钻；
- MetricResult 由 producer MetricComputationID 索引，Result 不进入逻辑依赖 DAG；
- MetricResult 可以保存或引用主体级值、完整 member sets 与 partitions，并绑定实际输入
  GraphViews、typed subject kind 和 identity space；
- Pack 必须保证 Metric evidence 与 bound universe 可读取或确定性恢复；per-Metric 物化属于内部
  storage / performance policy，不建立公共 Result identity；
- Pack Projection 只读取已有 evidence；ComparisonProjection 只并列两个 PackResults，不执行
  Formula、不产生新 Result，也不自动 subject alignment；可计算 Comparison / Delta 延后；
- GraphView、Metric 和终止于观察结果的 Diagnostics 保持只读；只有 owning Component /
  Pipeline 能推进主干；
- Audit 使用 AuditQuery，不与 GraphView 共享领域对象名；
- HelixPipe 拥有实验身份、范围、可见性、来源和结果解释契约，成熟后端拥有查询优化和机械
  图算法。

这些边界当前由 ADR-019、ADR-020、ADR-024、ADR-028、ADR-029、glossary、decision map 和 design
principles 共同表达。
如本文件与正式文档冲突，以正式文档为准。

## 2. Formula、factory 与 executor 的当前边界

`MetricFormula` 是怎样计算统计证据的不可变抽象表达式 Action。它不直接消费
`InteractionStore`、DataFrame、数据库连接、文件或 pipeline 内部状态，也不解释具体主体、
GraphViewDefinition 或 backend identity。

Formula 可以使用规范化的 `universe.graph`、`universe.entities` 与 `universe.relations` 读取当前
receiver 的三个完整根对象；receiver 只在 MetricComputation 中绑定具体 GraphViewComputationID，
每个 Formula 至多一个。Formula 还可以声明匿名 Graph、EntitySet、RelationSet、Mapping 或
Partition 等显式变量。Formula 内部不使用
ontology-aware Selector；type、category、source、task role 与其他局部集合先由公式外部的
identity-neutral query / producer 确定。

显式变量以 producer ComputationID 作为 MetricComputation 的 Data dependency。Binding / factory
只负责基础结构检查、producer wiring、参数规范化和 capability requirement 检查；不执行 View、
枚举实际成员、检查空集、过滤关系、改变方向、对齐 identity spaces 或根据 payload 改写 Formula。
执行器解析实际输入后，按 Formula 已经声明的有序返回签名以及 empty、zero、undefined 与
not-applicable 行为产生一个主要输出。

Formula 可以调用注册的 GraphOperator，从完整 GraphView 与已经绑定的局部集合推导邻域、端点、
连通分量、路径或其他局部集合。GraphOperator 不拥有 Selector、identity、type 或 source 选择
逻辑；这些仍在公式外部。

若科研问题围绕指定实体，调用方必须先在 Metric 系统外解析具体 identity，并产生匿名集合
producer。Formula、metric-facing query 和 binding 都不能根据具体主体 identity 选择或特化主体；
用户可读身份只在结果 projection 和下钻时恢复。

`FormulaDescription` 为 Formula 整体、每个显式输入、参数和有序结果提供可自定义名称、说明或
文字模板，并可以用 `{universe}` 空位呈现实际 bound graph。它与 MetricFormula 共同组成
RegisteredFormula。框架不固定 `reference_graph` 等科研角色词表，也不从最终集合自动推断参照
总体；同一纯 Formula 可以拥有多个不同说明的注册包装。

不再需要 MetricDefinition 或 FormulaComputation。第一版不支持 Formula 调用 Formula；独立有效
中间统计通过同一 Pack 内显式 Metric dependencies 表达，纯机械复用继续使用局部表达式与
GraphOperator。最终 Pack facade、Factory、RegisteredFormula registry、anonymous set query、
expression node、GraphOperator 和 GraphPredicate 的类名、调用语法与规范化计划仍未决定。

## 3. 统一计算计划不要求单一执行后端

统一、可重放的 DiagnosticPack plan 不保证整个 Metric / Hub DAG 能够翻译为一条普通 SQL。未来
执行路由至少可能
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

Summary、table、plot-ready data、sample、dump 和局部图都应从 Pack result 进入相应
MetricResult 的只读 projection，而不是各自维护一套 metric-specific 事实或重新执行公式。

支持下钻的投影元素未来需要携带 machine-readable evidence reference。其最小语义至少应能
定位：

- producer DiagnosticPackComputationID；
- Pack 拥有的 Metric / return coordinate，以及内部 MetricComputationID ancestry；
- 实际输入 GraphView ComputationIDs 与匿名集合 producer IDs；
- typed subject kind；
- result group、member condition 或其他结果内坐标。

具体字段和编码尚未决定。客户端只应把 evidence reference 交回统一查询入口；后端据此读取
MetricResult 的主体级索引，按需返回分页 node / edge members、局部成员集合、属性、
provenance 或下一层 reference。客户端不得重新计算 component membership、metric formula 或
graph semantics。

典型下钻方向当前是：

```text
DiagnosticPack summary
  -> Pack-owned Metric / return coordinate
  -> MetricResult node / edge members
  -> local graph / subject query
  -> canonical node / edge detail
  -> provenance
  -> source records and Audit evidence
```

主体级结果是按需物化、缓存还是重放，属于 storage / performance policy，不改变这条只读
查询语义。

两个 Packs 的默认 Comparison 是这一读取模型上的 experiment-aware 元 Projection。对应 Pack
metric coordinate 使用相同 MetricFormulaID、相同规范参数且没有歧义时并列呈现；单边或歧义
Metric 分别呈现。每侧 evidence reference 仍独立指回自己的 Pack，当前不构造联合 subject-level
结果。完整决定见 ADR-030。

## 5. 当前明确延后

- DiagnosticPack facade、Pack result、FormulaDescription、RegisteredFormula registry、SubjectSet、
  expression node 和 GraphOperator backend protocol 的最终 API；
- immutable Pack plan 的节点类型、规范化和能力发现；
- node / edge result、member set 和 evidence reference 的最终 schema；
- eager materialization、lazy replay、缓存、分页和 dump 格式；
- summary、table、plot-ready projection 与客户端查询协议；
- 可计算 Comparison / Delta、跨 Pack subject alignment、missing policy 与联合 evidence 协议；
- 用户可读 identity projection、edge identity 和跨 identity space 对齐的物理实现；
- task target、negative sample 和 visibility 在统一查询中的最终字段；
- Web、Notebook、CLI、MCP 和可视化消费者的具体接口。

重新进入本专题时，应先从已经确认的科研指标和真实查询用例反推最小表达能力，不从本文件
直接生成完整类层次或通用 DSL。
