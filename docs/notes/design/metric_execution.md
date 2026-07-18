# Metric 执行与结果查询延后工作记录

> 状态：延后的实现设计线索，不是 ADR，也不是当前 Metric API、backend protocol 或结果 schema
> 契约。
>
> 更新时间：2026-07-18。
>
> 本文件从已退役的 `graph_view_design_working_notes.md` 中保留尚未被正式文档接管、但未来设计
> Metric 执行层时仍可能有用的内容。当前科研指标设计应先读
> `graph_diagnostics.md`；只有进入 Metric API、执行路由或结果查询专题时，
> 才需要读取本文件。

## 1. 已由正式文档拥有的前提

本文件不重复论证以下结论：

- Metric 只通过已绑定 QueryView Computations 读取 canonical graph nodes / edges；
- MetricDefinition 声明所需 View rules、显式参数和上游 Metric 依赖，MetricComputation 依赖
  已绑定 QueryView ComputationIDs；
- MetricResult 由 producer MetricComputationID 索引，Result 不进入逻辑依赖 DAG；
- MetricResult 可以保存或引用主体级值与 member set，并绑定实际输入 View、typed subject kind
  和 identity space；
- QueryView、Metric 和终止于观察结果的 Diagnostics 保持只读；只有 owning Component /
  Pipeline 能推进主干；
- HelixPipe 拥有实验身份、范围、可见性、来源和结果解释契约，成熟后端拥有查询优化和机械
  图算法。

这些边界当前由 ADR-019、ADR-020、glossary、decision map 和 design principles 共同表达。
如本文件与正式文档冲突，以正式文档为准。

## 2. Formula-facing facade 的待实现方向

用户编写的 MetricDefinition 应尽量接近纯公式或不可变表达式构造，不直接消费
`InteractionStore`、DataFrame、数据库连接、文件或 pipeline 内部状态。框架可以在 QueryView
executor 与 metric formula 之间提供只读 facade，使公式操作抽象 graph / subject expressions，
而不解释 AuthID、LogicID、edge ID 或具体 backend identity。

旧工作记录保留下来的候选能力包括：

- select、group、aggregate 和 compare；
- 调用注册的 GraphOperator，并以 GraphPredicate 继续选择；
- 使用显式 seed 对中间 SubjectSet 采样；
- 查询 node type、edge type、source、provenance 和 task properties 等注册属性；
- 把中间 SubjectSet、主体级值或 member set 标记为 MetricResult evidence。

这些能力只表示未来 API 需要覆盖的科研表达范围，不固定 facade、SubjectSet、expression node、
GraphOperator 或 GraphPredicate 的最终类名与调用语法。

MetricDefinition 不应根据某个具体 AuthID、LogicID 或 edge ID 编写数据对象专用分支。若科研
问题围绕指定实体，调用方应先通过 identity-aware QueryView 构造 anchor subjects，再把已绑定
的抽象主体输入 MetricComputation。用户可读身份由框架在结果 projection 和下钻时恢复。

## 3. 统一计算计划不要求单一执行后端

统一、可重放的 Metric plan 不保证整个计算能够翻译为一条普通 SQL。未来执行路由至少可能
出现三种形态：

1. `SQL-native`：字段选择、集合运算、join、group 和常见聚合由 table backend 执行；
2. `hybrid`：可下推部分由 table backend 执行，connected components、neighborhood 或其他
   GraphOperator 由图算法后端执行，再通过隐藏的 canonical identity 对齐；
3. `materialized pure function`：QueryView 先形成标准不可变输入，再调用用户纯 Python 公式。

这些形态必须保持相同的 QueryView、MetricComputation 和 MetricResult 可观察语义。HelixPipe
负责表达式边界、类型、身份恢复和执行路由；predicate pushdown、join ordering、索引选择、
数据库缓存和成熟图算法实现仍交给具体后端。

未来若某个用户算法成为常用能力，可以评估是否注册为 GraphOperator 并提供多个 backend
实现。是否提供完整 Python fallback、如何发现 backend 能力、哪些操作必须支持 pushdown，
当前均未决定。

## 4. MetricResult 查询与下钻方向

Summary、table、plot-ready data、sample、dump 和局部图都应是对 MetricResult 的只读
projection，而不是各自维护一套 metric-specific 事实或重新执行公式。

支持下钻的投影元素未来需要携带 machine-readable evidence reference。其最小语义至少应能
定位：

- producer MetricComputationID；
- 实际输入 QueryView ComputationIDs；
- typed subject kind；
- result group、member condition 或其他结果内坐标。

具体字段和编码尚未决定。客户端只应把 evidence reference 交回统一查询入口；后端据此读取
MetricResult 的主体级索引，按需返回分页 node / edge members、局部 QueryView、属性、
provenance 或下一层 reference。客户端不得重新计算 component membership、metric formula 或
graph semantics。

典型下钻方向仍是：

```text
Metric summary / group
  -> MetricResult node / edge members
  -> local QueryView
  -> canonical node / edge detail
  -> provenance
  -> source records and Audit evidence
```

主体级结果是按需物化、缓存还是重放，属于 storage / performance policy，不改变这条只读
查询语义。

## 5. 当前明确延后

- facade、SubjectSet、expression node 和 GraphOperator backend protocol 的最终 API；
- immutable Metric plan 的节点类型、规范化和能力发现；
- node / edge result、member set 和 evidence reference 的最终 schema；
- eager materialization、lazy replay、缓存、分页和 dump 格式；
- summary、table、plot-ready projection 与客户端查询协议；
- AuthID projection、edge identity 和跨 identity space 对齐的物理实现；
- task target、negative sample 和 visibility 在统一查询中的最终字段；
- Web、Notebook、CLI、MCP 和可视化消费者的具体接口。

重新进入本专题时，应先从已经确认的科研指标和真实查询用例反推最小表达能力，不从本文件
直接生成完整类层次或通用 DSL。
