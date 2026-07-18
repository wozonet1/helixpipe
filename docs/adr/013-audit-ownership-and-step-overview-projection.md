### **ADR-013: 确立 audit ownership 与 step overview projection 规则**

**状态：** 已被 ADR-021 取代 (Superseded by ADR-021)

**日期：** 2026-07-02

**Current awareness mapping：**

- Governing: biology-aware
- Mapping note: 2026-07-17 retrospective index；只映射仍然有效的 record-level Audit 动机，
  不把已被取代的 summary 层级解释成 computation-aware 设计。

**仍然有效的历史动机：**

- run-level audit 容器不能由 Component 私自持有；
- audit context 只是坐标 helper；
- Diagnostics 可以读取 audit，但不应把观察运行信息混入 data-change audit。

**已不再有效：**

- `AuditTrail -> AuditStepSummary -> AuditComponentSummary` 作为当前审计模型；
- Step 在流程内拥有稳定 summary，或由 summary builder 定义事实语义；
- Component 通过 `audit_summary` 返回 `AuditComponentSummary`。

当前 `AuditFact` / `AuditLedger`、只读 projection 与 Diagnostics 边界见 ADR-021。以下正文保留
2026-07-02 当时作出的原始决定，不作为当前实现契约。

#### **背景 (Context)**

HelixPipe 的 data-centric 目标要求系统不仅产出训练数据，还能解释每个编译步骤保留了什么、丢弃了什么、为什么，以及由哪个责任来源导致。

早期实现中，audit summary 既可能由 pipeline 直接构造，也可能由 service 局部生成。随着 `validate_entities` 和 `split_records` 被 component / step 化，我们需要稳定以下边界：

1. `AuditTrail` 是 run-level 容器，不能被 component 私自持有。
2. `AuditPipelineContext` / `AuditStepContext` / `AuditComponentContext` 只是坐标 helper，不能变成运行状态容器。
3. Component summary 是责任来源事实，step summary 是用户视角 overview。
4. Step summary 的顶层 count 不应机械求和 component 中间流量。
5. Diagnostics 可以消费 audit，但不应把 diagnostics run metadata 混入 data-change audit。

如果这些边界不明确，audit 会逐渐变成一组临时统计字段，失去解释 data compilation 过程的稳定语义。

#### **决策 (Decision)**

HelixPipe 将采用 `AuditTrail -> AuditStepSummary -> AuditComponentSummary` 的分层审计模型。

##### **1. AuditTrail 由 run orchestrator 或 pipeline 拥有**

`AuditTrail` 表示一次 data compilation run 的审计容器。它不是一个新的 pipeline stage，而是多个 `AuditStepSummary` 的集合。

所有权规则如下：

- run orchestrator，例如 `main_pipeline`，创建或接收 run-level `AuditTrail`。
- 会追加 data-change audit step 的 compilation pipeline，应接收可选 `audit_trail` 并返回它。
- standalone pipeline 在没有收到外部 trail 时，可以创建 local trail。
- component / service 不应持有、缓存或直接管理 `AuditTrail`。

这样可以避免 component 在局部隐藏 run-level 副作用，也让审计结果能按 run 统一序列化和查询。

##### **2. Audit context 只是不可变坐标 helper**

`AuditPipelineContext`、`AuditStepContext` 和 `AuditComponentContext` 只负责填充坐标：

```text
data_layer -> pipeline_step -> component
```

它们不持有 `AuditTrail`，不负责生命周期，不保存运行状态，也不替代 component 的业务判断。

Pipeline 可以创建 `AuditPipelineContext(data_layer=...)` 并派生 step context；step 再派生 component context。Context 的职责到此为止。

##### **3. Component summary 是责任来源事实**

`AuditComponentSummary` 记录一个 component 作为责任来源的事实，例如：

- input / output / dropped count
- drop reason counts
- output group counts
- dropped group counts
- sample records
- component-local metadata

Component summary 的生成责任属于 component 内部。无论采用哪种方式，component 都应在自己的执行过程中完成 summary 构造，并通过 component result 的 `audit_summary` 字段返回给 step。Step 只消费 component result，不应接收 component 的 side table 后替 component 生成 summary。

Component 内部可以采用两种生成方式：

- collector-derived：component 在内部整理 input/output/rejected side table，并调用 `AuditComponentContext` / `AuditCollector` 统一计算 counts、samples 和 group summary。
- component-authored：复杂 component 在内部通过统一模板 / factory 生成 summary，用于保留靠近该组件业务条件的 metadata。Metadata 不是私有黑盒；它是受控扩展面，step-level view API 和未来更高层用户接口可以基于它查询、聚合或展示。后续可以通过注册 schema、metadata spec 或 typed event 让这些字段更直接地暴露给顶层用户。

Component summary 的顶层 schema 应稳定；audit 扩展性来自受控 `metadata`、`DropEvent` 和未来 event 层，而不是随意新增顶层字段。

##### **4. Step summary 是用户视角 overview projection**

`AuditStepSummary` 回答的是：“这个用户可理解的 step 整体对数据做了什么？”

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

##### **6. Diagnostics 消费 audit，不写入 data-change audit**

Diagnostics 的职责是观察已经确定的 artifact 或 graph view 是否健康；audit 的职责是解释 data compilation 过程是否按配置发生。

因此：

- diagnostics 可以读取 `AuditTrail`、`AuditStepSummary` 和 component summaries。
- diagnostics pipeline 默认不追加 data-change `AuditStepSummary`。
- diagnostics 自身运行信息应进入 diagnostics report metadata，而不是混入 data compilation audit。

#### **非目标 (Non-Goals)**

本 ADR 不要求立即实现完整 `AuditView` / query API、全局 event log、声明式 audit projection DSL 或统一 result base class。

当前策略是先让真实 step 的 overview projection 稳定，等至少两个以上 step 出现不同 projection 需求后，再考虑抽正式查询层。

#### **后果 (Consequences)**

**正面影响：**

- 审计所有权清晰：run orchestrator 管 trail，step 管 overview，component 管责任事实。
- Sequential component 的中间流量不会污染用户层 step count。
- Diagnostics 与 audit 分离，减少报告层和编译层互相写状态。
- 未来可以基于 `data_layer`、`pipeline_step`、`component` 和 view metadata 做结构化查询。

**负面影响/权衡：**

- 每个复杂 step 可能需要一个靠近业务语义的 summary builder。
- Step overview count 与 component count 不一定相等，文档和测试必须明确这种差异是设计行为。
- 暂不引入完整 query DSL，意味着短期内部分 projection 逻辑会保留在具体 step builder 中。

#### **关联文档**

- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/current_week_plan.md`
- `docs/adr/012-component-step-pipeline-boundaries.md`
- `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
