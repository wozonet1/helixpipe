# HelixPipe Design Principles

> 本文件记录跨 ADR 反复出现的设计原则。它不替代 `glossary.md`、ADR 或
> `project_structure.md`；它的作用是帮助维护者和 agent 理解为什么 HelixPipe
> 经常选择更严格的语义边界，而不是只追求短期实现方便。

---

## 1. Boundary Design Should Make Misuse Uninteresting

**Rule:** 通过正确拆分对象、责任和坐标，让错误的跨边界查询、复用或聚合自然失去统计意义。

### What It Means In HelixPipe

HelixPipe 不只依赖文档提醒用户“不要误用”。更理想的状态是：当 step、component、
event、graph view 和 exporter 边界被拆对后，跨这些边界做粗暴聚合本身就很难产生有意义的
科学解释。

例如，`event_code` 默认是 component-local。若用户跨 step 或跨 component 聚合同名
`event_code`，通常不应得到一个可直接解释的指标。更合理的跨边界查询应基于
`event_type`、context、subject selector 或显式 projection grouping。

### Common Wrong Move

- 把 `event_code` 设计成全局 ontology，导致不同 component 被迫共享看似相同、实则语义不同的 code。
- 为了方便 dashboard，把多个 step 的局部 summary 强行合并成一个全局统计口径。
- 在 exporter 或 diagnostics 中重新解释 record 生命周期，而不是回到拥有该责任的 component audit。

### Current Examples

- ADR-013: `AuditFact` 使用 `context + subject_selector + event + metadata`。
- ADR-016: event spec 是 component-scoped，用户自定义 grouping 只属于 projection 层。
- ADR-015: task/fold-local view 不回写 physical graph facts。

---

## 2. Rich Facts, Thin Projections

**Rule:** 底层事实应尽量丰富、可查询；中层 summary 和 report 应保持薄 projection。

### What It Means In HelixPipe

`AuditStepSummary` 和 `AuditComponentSummary` 是当前可用的审计接口，但长期不应承载所有
语义自由度。复杂业务证据应进入 `AuditFact.event.detail`，未稳定信息才进入
`AuditFact.metadata`。`DropEvent`、counts、samples、tables 和 report 都应逐步被理解为
facts 的 materialized views。

更进一步说，summary 不应长期作为流程内原生对象定义 audit 语义。Pipeline、step 和
component 的核心职责是产生领域数据、artifacts 和 record-level `AuditFact`；summary
应被理解为流程外、框架内的自动化 view recipe / projection 结果，类似 SQL view 或
materialized query result。这样事实层保持扁平、稳定、可重放，用户和框架通过 View API
决定如何观察、聚合和展示这些事实。

### Common Wrong Move

- 为每个 step 在 summary 顶层新增专属字段。
- 把稳定业务证据塞进自由 metadata，导致 View API 无法可靠查询。
- 把 report renderer 里的展示需求反向塑造成事实层 schema。
- 让 component / step 自己拥有不可替换的 summary 语义，而不是只写 facts 并交给
  View API projection。

### Current Examples

- Molecule property filtering 的 failed criteria 应成为 event detail，而不是 summary 顶层字段。
- `drop_reason_counts` 是常用 projection，不是唯一事实来源。
- 旧 `AuditStepSummary` / `AuditComponentSummary` 是待废除的过渡 projection 结构，
  不是未来事实层，也不是长期兼容 API。

---

## 3. Component Owns The Auditable Action

**Rule:** 复用完整 auditable action，谨慎复用 action 内部的 policy helper。

### What It Means In HelixPipe

Component 不是纯 executor。它可以包含 policy computation、policy artifact 和 execution，
并对最终 audit 语义负责。若另一个调用方需要相同行为，应优先复用或扩展完整 component /
action，而不是把内部 policy builder 抽出去给多个 executor 共享。

### Common Wrong Move

- 把 `*_policy.py` 当成自由 helper 在不同 action 之间 import。
- 让 policy computation 单独成为 component，制造“只思考不行动”的 audit unit。
- 让 capability 理解 `FilteringConfig`、source policy 或 component audit 语义。

### Current Examples

- Molecule filtering 使用 component 内部 source-aware criteria policy + mechanical evaluator capability。
- Task graph split 中 partitioner、label splitter 和 background leakage filter 各自拥有自己的 action responsibility。

---

## 4. Record Semantics Come Before Graph Artifact Semantics

**Rule:** Audit 系统首先解释 entity record 和 relation record 的命运；graph layer 是受控投影和视图语境。

### What It Means In HelixPipe

`data_layer` 在 audit context 中表示当前 awareness / pipeline concern 的主导语境，不表示
`AuditFact` 自己必须看见 graph edge 或 artifact。v0 的 `subject_selector` 应描述 entity
record 或 relation record，并且直接使用 `EntitySelector | RelationSelector`，不额外套
subject wrapper。若未来需要 artifact-level diagnostics run metadata，应走 diagnostics/report
metadata 或专门的 projection，而不是把所有东西都升格为 AuditFact subject。

Selector 也不应有兜底 metadata。它描述的是框架应能稳定理解的 biological subject，而不是
component-local 扩展面。稳定选择字段应该结构化；缺字段是数据/schema 问题，不是允许各
component 自由定义 selector metadata 的理由。

### Common Wrong Move

- 把 relation record、resolved edge、task label edge 都混成 audit subject 的不同本体类别。
- 为 relation selector 引入以 row id / graph edge id 为核心的身份模型，而不是从两端 entity、relation type 和 source / evidence 解释它。
- 给 selector 加自由 metadata 字段，导致同一类 entity / relation 的选择语义由不同 component 临时定义。
- 在 task graph 阶段把 fold-local visibility 决策回写成 physical graph validity。
- 把 graph artifact metadata 当成 record-level audit fact。

### Current Examples

- ADR-015: PhysicalGraph 是 factual base，TaskGraph 表达 protocol / fold-conditioned view。
- ADR-013: `subject_selector` 不另起 `AuditSubject` schema。

---

## 5. Framework-Level Query Freedom, Not Step-Local Schema Freedom

**Rule:** 用户自由度应来自框架级 selector、event selector 和 projection，而不是每个 step 自己设计厚重中层结构。

### What It Means In HelixPipe

Step 和 component 可以声明自己的 events、metadata 和 samples，但这些信息应进入受控事实层或
projection。View API 可以提供 recipes、helper 和未来 DSL；component 不应通过自定义 summary
schema 来创造只有自己能解释的中层对象。

### Common Wrong Move

- 每个 step 自己发明一套 query/report 字段。
- 让普通用户直接面对底层 selector DSL，而没有 recipes。
- 把用户自定义 grouping 固化进基础 event 结构，而不是作为 projection 层配置。

### Current Examples

- `fact_selector = context selector + subject selector + event selector`。
- 普通用户入口应是 dropped records、warnings、leakage blocks、fold assignments 等 recipes。

---

## 6. Compatibility And Compensation Are Not Core Semantics

**Rule:** 兼容层、用户自定义 grouping 和跨边界聚合可以存在，但不应反向定义核心事实模型。

### What It Means In HelixPipe

有些聚合是特殊分析，有些是对历史设计或组件拆分不够理想的补偿。它们可以在 projection /
view 层显式配置，但不应为了它们在 `AuditEvent` 基础结构中加入默认 `event_family` 或全局
event class。

### Common Wrong Move

- 因为一个 dashboard 需要跨 component 展示，就把 event taxonomy 做成全局稳定层。
- 为了保留旧接口，把 legacy aggregate projection 当作未来事实层继续扩展。
- 把“用户偶尔想一起看”误认为“框架核心语义上同类”。

### Current Examples

- `DropEvent` 是 legacy aggregate projection，不是 `AuditFact`。
- `event_family` 不进入 v0 event；用户 grouping 属于 projection 层。
