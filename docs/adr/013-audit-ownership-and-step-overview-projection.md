### **ADR-013: 确立 audit ownership 与 fact-ledger projection 规则**

**状态：** 已接受，已按 `AuditLedger` / `AuditFact` 方向修订

**日期：** 2026-07-02

**修订：** 2026-07-06。旧 `AuditTrail` / `AuditStepSummary` /
`AuditComponentSummary` / `DropEvent` / `AuditCollector` 已从实现主线删除。
本 ADR 中关于旧 summary 三层模型的描述只保留为迁移背景；当前实现主线以
`AuditLedger` 和 record-level `AuditFact` 为准。

#### **背景 (Context)**

HelixPipe 的 data-centric 目标要求系统不仅产出训练数据，还能解释每个编译步骤保留了什么、丢弃了什么、为什么，以及由哪个责任来源导致。

早期实现中，audit summary 既可能由 pipeline 直接构造，也可能由 service 局部生成。随着 `validate_entities` 和 `split_records` 被 component / step 化，我们需要稳定以下边界：

1. `AuditLedger` 是 run-level fact 容器，不能被 component 私自持有。
2. `AuditPipelineContext` / `AuditStepContext` / `AuditComponentContext` 只是坐标 helper，不能变成运行状态容器。
3. `AuditFact` 是当前最小可查询事实单元；component 负责产出 record-level evidence。
4. Step overview / counts 不应机械求和 component 中间流量；它们是 projection 或临时
   ledger metadata，不是事实层。
5. Diagnostics 可以消费 audit，但不应把 diagnostics run metadata 混入 data-change audit。

如果这些边界不明确，audit 会逐渐变成一组临时统计字段，失去解释 data compilation 过程的稳定语义。

#### **决策 (Decision)**

HelixPipe 当前实现采用 `AuditLedger -> AuditFact` 的事实账本模型。旧的
`AuditTrail -> AuditStepSummary -> AuditComponentSummary` 分层审计模型已经删除，
不作为敏捷期兼容 API 保留。Step overview、counts、samples 和 report-ready tables
都应由 facts 之外的 query / projection 生成；迁移窗口内可以暂时保留少量
ledger metadata 承载尚未重做的 overview。

##### **1. AuditLedger 由 run orchestrator 或 pipeline 拥有**

`AuditLedger` 表示一次 data compilation run 的事实账本。它不是一个新的 pipeline stage，
而是 append-only 的 `AuditFact` 集合和必要 run metadata。

所有权规则如下：

- run orchestrator，例如 `main_pipeline`，创建或接收 run-level `AuditLedger`。
- 会追加 data-change facts 的 compilation pipeline，应接收可选 `audit_ledger` 并返回它。
- standalone pipeline 在没有收到外部 ledger 时，可以创建 local ledger。
- component / service 不应持有、缓存或直接管理 `AuditLedger`。

这样可以避免 component 在局部隐藏 run-level 副作用，也让审计结果能按 run 统一序列化和查询。

`Trail` 强调沿流程移动的叙事轨迹，容易把审计误导回 summary tree。当前实现直接使用
`AuditLedger` 表示事实账本语义；旧 `AuditTrail` 不保留为长期别名。

##### **2. Audit context 只是不可变坐标 helper**

`AuditPipelineContext`、`AuditStepContext` 和 `AuditComponentContext` 只负责填充坐标：

```text
data_layer -> pipeline_step -> component
```

它们不持有 `AuditTrail`，不负责生命周期，不保存运行状态，也不替代 component 的业务判断。

Pipeline 可以创建 `AuditPipelineContext(data_layer=...)` 并派生 step context；step 再派生 component context。Context 的职责到此为止。

##### **3. Component summary 是当前最小责任来源接口**

`AuditComponentSummary` 记录一个 component 作为责任来源的默认汇总，例如：

- input / output / dropped count
- drop reason counts
- output group counts
- dropped group counts
- sample records
- component-local metadata

Component summary 的生成责任属于 component 内部。无论采用哪种方式，component 都应在自己的执行过程中完成 summary 构造，并通过 component result 的 `audit_summary` 字段返回给 step。Step 只消费 component result，不应接收 component 的 side table 后替 component 生成 summary。

Component 内部可以采用两种生成方式：

- collector-derived：component 在内部整理 input/output/rejected side table，并调用 `AuditComponentContext` / `AuditCollector` 统一计算 counts、samples 和 group summary。
- component-authored：复杂 component 在内部通过统一模板 / factory 生成 summary，用于保留靠近该组件业务条件的 metadata。Metadata 不是私有黑盒；它是受控扩展面，step-level view API 和未来更高层用户接口可以基于它查询、聚合或展示。后续可以通过注册 schema、metadata spec 或 `AuditFact` 让这些字段更直接地暴露给顶层用户。

Component summary 的顶层 schema 应稳定；audit 扩展性来自受控
`metadata`、`DropEvent` 和未来 `AuditFact` 层，而不是随意新增顶层字段。

##### **3.1. AuditFact 是未来 view API 的细颗粒度事实底座**

`AuditFact` 指 component 对某个可定位 subject 产生的可查询语义事实。它不是
runtime log，也不等同于当前 `DropEvent`。`DropEvent` 仍表示聚合后的 dropped-record
projection；`AuditFact` 则用于承载更细颗粒度的 record-level 证据，使未来 view API
可以通过统一查询机制进行过滤、分组、下钻和投影。

建议的最小字段方向如下：

```text
context,
subject_selector,
event,
metadata
```

其中：

- `context` 复用现有 audit context 的坐标语义，包含 `data_layer`、
  `pipeline_step`、`component` 和必要时的 `fold_id`。它仍然只是不可变坐标 helper，
  不持有 `AuditTrail`，不负责生命周期。`data_layer` 表示当前 awareness /
  pipeline concern 的主导语境，不意味着 audit fact 自身看见 graph edge 或 artifact。
- `subject_selector` 是 selector-shaped record descriptor，用于描述这条 fact 作用于
  哪个 entity record 或 relation record。v0 不引入独立 `AuditSubject` schema，也不额外
  套 `EntitySubjectSelector` / `RelationSubjectSelector` wrapper；`SubjectSelector`
  应理解为 `EntitySelector | RelationSelector`。Selector 是 HelixPipe 的 biological
  subject language，不应长期保留 `Config` 后缀，也不应从属于 store 或 IDMapper。
  `EntitySelector` 的核心身份字段是 `auth_ids`，`LogicID` 属于 IDMapper / graph /
  training 后端转换结果。`RelationSelector` 由 source entity、target entity、
  relation type、source / evidence 等显式 biological fields 描述，不以 row id、record id
  或 graph edge id 作为核心身份。`RelationSelector.directed: bool = False` 表示默认可以
  无向匹配；当 source -> target 顺序有语义时显式设为 `True`。
  Selector 不提供兜底 metadata：它是 subject 的事实性描述语言，不是 component 的扩展面。
  若某个字段对选择 entity / relation 具有稳定语义，应显式进入 selector schema；若数据中
  缺少该字段，应优先作为数据补齐或 schema 演进问题处理。
- `event` 描述 component 对 subject 发生了什么动作或非默认命运变化。它包含
  `event_type`、`event_code`、可选 `condition_code` 和 `detail`。`event_type` 是少数
  可跨 component 查询的通用动词；`event_code` / `condition_code` 是 component-local
  机器码，常规查询应绑定 `pipeline_step` / `component` 使用，不应假设跨 component
  同名 code 具有统一统计意义。`detail` 是 component 承诺的稳定结构化证据，例如
  failed criteria、observed values、thresholds、resolved target、split role 或
  leakage rule。
- `metadata` 是 `AuditFact` 的兜底扩展面，用于尚未稳定成公共 event detail 的
  component-local 或过渡信息。`event` 自身不再另设 metadata。

这条边界的第一性原则是：底层事实应足够丰富，中层 summary 应保持薄 projection，
上层自由度应主要来自框架级 view API，而不是每个 step / pipeline 自行发明厚重的
中层结构。

因此，未来 `fact_selector` 应被理解为：

```text
context selector + subject selector + event selector
```

其中 subject selector 复用 / 扩展 HelixPipe 已有 selector 语言，event selector 默认
服务 component 内部或 component-scoped 查询。跨 step / component 的聚合应优先使用
`event_type`、context、subject selector 或显式 projection grouping，而不是把
`event_code` 当作全局 ontology。

这一限制不是临时省略，而是 HelixPipe 的边界设计原则：理想情况下，step、component
和 event code 的拆分应让跨 step / component 的 `event_code` 聚合天然缺少统计意义。
如果用户仍然需要这种聚合，应先判断它是特殊分析、projection 层显式 grouping，还是现有
component 边界没有把真实语义拆清楚。View API 可以提供补偿机制，但不应把这种补偿反向
写进基础事实模型。

Selector 的落地也应遵循同一原则：selector 先表达 biological subject，再由 IDMapper、
InteractionStore、TaskGraph 或 exporter 转换到 `LogicID`、store row、mask 或训练 ID。
不要为了某个后端的定位方便，把 storage id 或 graph id 提前提升为 audit subject 的核心语义。

##### **4. Step summary 是用户视角 overview projection**

`AuditStepSummary` 回答的是：“这个用户可理解的 step 整体对数据做了什么？”

这是一种 projection，而不是事实层。目标不是让每个 step / component 在流程内永久
拥有自己的 summary 语义，而是由流程写入 `AuditFact`。`AuditStepSummary` /
`AuditComponentSummary` 不应作为目标架构继续扩展；默认展示可以之后由流程外、框架内的
view 机制从 facts 查询得到。

它可以包含多个 component summaries，但顶层 `input_count`、`output_count` 和 `dropped_count` 不总是 component counts 的简单求和。

当 component 是平行同构来源时，例如多个 processor 同时执行 `load_records`，默认求和通常合理。

当 component 是顺序依赖或紧密互补时，例如：

```text
TaskRecordPartitioner
  -> EvaluableLabelSplitter
  -> BackgroundLeakageFilter
```

简单求和会把中间流量当成用户层总流量，造成误导。此时 step builder 应显式提供 overview count override，让顶层 count 表达该 step 的主语义，而 component summaries 保留内部流量和责任来源。

##### **5. Step builder 应靠近拥有该语义的 step**

`AuditStepSummary` 不应在业务代码中随意裸构造。Step 可以使用通用模板，也可以使用靠近业务语义的薄 builder，但 builder 应保护公共字段含义。

例如：

- `build_validate_entities_audit_summary(...)` 可以知道 entity validation overview 应表达总输入实体和最终 valid entities。
- `build_split_records_audit_summary(...)` 可以知道 fold view summary 应表达 sampled input、final train/test view 和 dropped background。

这种 domain-specific builder 是有意设计，不是重复样板。它避免抽象过早膨胀成完整 query DSL，同时让真实 step 的用户视角先稳定下来。

Step summary 可以携带通用 `warnings` 字段，用于记录 step 编排、dispatch、contract 衔接或 overview projection 中观察到的非正常情况。

这些 warnings 不是常规业务 drop 通道，不应替代 component summary，也不应自动并入 `drop_reason_counts`。如果某个 warning 长期稳定出现，并且代表可预期的数据处理或筛除逻辑，应优先补上游 validation / processor component，或把该逻辑提升为正式 component。

##### **5.1. View recipe 是流程外 projection 机制，可延后实现**

未来 View API 应区分三层对象：

```text
AuditView API   = 查询执行框架
AuditViewRecipe = 可复用、可覆盖的查询定义
AuditProjection = recipe 执行后的物化结果
```

`AuditViewRecipe` 可以读取 `AuditLedger` 中的 facts、必要 artifacts 和 context metadata，
按 context selector、subject selector、event selector、grouping、metrics 和 samples
生成 `AuditProjection`。它应该是只读、可重放的查询定义，不改变 pipeline 控制流，
也不追加或修改 audit facts。

但 recipe 不需要在 v0 抢先实现。当前优先级应是先把 `AuditFact` / `AuditLedger`
做扎实；默认展示可以先由少量硬编码 query helper 或测试辅助函数验证。等 facts 的字段和
真实查询稳定后，再引入可保存、可覆盖的 built-in recipes。Artifact join 也应推迟到
facts 查询闭环稳定之后。

##### **6. Diagnostics 消费 audit，不写入 data-change audit**

Diagnostics 的职责是观察已经确定的 artifact 或 graph view 是否健康；audit 的职责是解释 data compilation 过程是否按配置发生。

因此：

- diagnostics 可以读取 `AuditTrail`、`AuditStepSummary` 和 component summaries。
- diagnostics pipeline 默认不追加 data-change `AuditStepSummary`。
- diagnostics 自身运行信息应进入 diagnostics report metadata，而不是混入 data compilation audit。

#### **非目标 (Non-Goals)**

本 ADR 不要求立即实现完整 `AuditView` / query API、`AuditFact` store、
声明式 audit projection DSL、全局 event ontology、统一 result base class、artifact join，
或完整 built-in recipe 注册系统。`AuditTrail` / `AuditStepSummary` /
`AuditComponentSummary` 的迁移可以在 fact layer 落地时一并处理，但它们不作为长期兼容名。

当前策略是先让真实 step 的 overview projection 稳定，同时避免把细颗粒度事实
永久压进 summary 顶层 schema。等 `validate_entities`、`split_records` 等真实
step 的查询需求稳定后，再抽正式 view recipe 执行层。

#### **后果 (Consequences)**

**正面影响：**

- 审计所有权清晰：run orchestrator 管 trail，step 管 overview，component 管当前责任来源接口和未来细颗粒度 facts。
- Sequential component 的中间流量不会污染用户层 step count。
- Diagnostics 与 audit 分离，减少报告层和编译层互相写状态。
- 未来可以基于 `AuditFact` 的 context、subject selector、event type、
  component-scoped event code / condition code 和 detail 做结构化查询。
- Summary 的长期身份更清楚：它不是流程内事实层；旧 summary 类型应迁移为 facts 后的
  query / projection 结果，或直接废除。
- 默认展示能力未来可以作为 built-in `AuditViewRecipe` 演进，但 v0 不需要先实现 recipe。

**负面影响/权衡：**

- 每个复杂 step 可能需要一个靠近业务语义的 summary builder。
- Step overview count 与 component count 不一定相等，文档和测试必须明确这种差异是设计行为。
- 暂不引入完整 query DSL，意味着短期内部分 projection 逻辑会保留在具体 step
  builder 中；但这些 builder 不应成为长期事实层。
- 旧代码名可能在迁移期间短暂存在；文档和迁移计划需要明确它们是待废除的过渡结构，
  不是长期兼容层。

#### **关联文档**

- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/current_week_plan.md`
- `docs/adr/012-component-step-pipeline-boundaries.md`
