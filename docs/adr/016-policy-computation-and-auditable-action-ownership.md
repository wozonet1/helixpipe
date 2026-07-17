### **ADR-016: 确立 policy computation 与 auditable action ownership**

**状态：** 已接受；`split_records` 当前落点已被 ADR-019 取代

**日期：** 2026-07-03

**修订：** 2026-07-17。Policy computation 不单独 author AuditFact；完整 Component 返回业务结果
与 component-authored facts，替代已经删除的 AuditComponentSummary 路径。

> **后续修订（2026-07-13）：** “Component 拥有完整动作、capability 只承担机械能力、
> policy helper 不应脱离动作自由复用”的通用原则继续有效。本 ADR 将 `split_records`
> 拆为三个级联 policy-action 的当前落点，已被 ADR-019 取代：fold 角色与可见性属于一个
> 完整动作，内部多个 `GraphViewDefinition` 查询不是独立 component。

#### **背景 (Context)**

HelixPipe 之前对 component 的默认理解偏向“执行者”：component 对一批数据执行过滤、验证、切分、采样或 materialization，因此自然成为最小 audit responsibility unit。

随着 `validate_entities` 和 `split_records` 的 component 化推进，这个理解需要细化。许多动作在执行前必须先解释静态配置和声明式设置：

- `FilteringConfig` 需要结合 source / entity context 编译成 molecule filtering criteria。
- task graph split 需要根据 cold-start config、evaluation scope、pool scope、fold 和 leakage strictness 决定本轮视图 policy。
- graph view / augmentation / pruning 后续也会根据 protocol、fold、seed 和只读
  MetricComputation evidence 编译出 visibility、mask、repair 或 sampling policy；一旦这些结果被
  Component 消费并改变主干，这段工作流就不是最终 Diagnostics。

这些 policy computation 可能复杂到需要拆成单独文件，也可能产生未来 audit view 需要解释的
policy artifact。但它本身通常不直接改变数据命运，也不应单独 author `AuditFact`。

因此，需要明确：policy computation 与 execution 的关系是什么，谁拥有 audit responsibility，policy 文件如何命名和复用。

#### **决策 (Decision)**

HelixPipe 将 `Component` 理解为一个完整的 **auditable action**，而不只是 executor。

一个 auditable action 可以包含两段：

```text
config / context
  -> policy computation
  -> policy artifact
  -> execution
  -> component result / audit metadata
```

其中：

- `policy computation` 负责把静态 config、运行上下文、source、fold、ontology、protocol 或用户声明式设置，编译成本轮实际使用的 policy artifact。
- `policy artifact` 可以是 criteria table、rule specs、selector、mask、scope、visibility plan、negative sampling plan、repair plan 或 export plan。
- `execution` 消费 policy artifact，并实际决定 record / entity / edge / view 的保留、丢弃、切分、遮蔽、采样或 materialization。
- record-level `AuditFact` 由完整 component/action author，并随 component result 返回；policy
  computation 不单独 author facts，也不持有 AuditLedger。

policy artifact 不直接造成 drop 或数据变动，但它决定 execution 如何解释数据，因此应按需进入所属 component 的 `metadata`、sample evidence、未来 view material 或 `AuditFact.event.detail`。对于 source-aware molecule filtering，完整 criteria table 仍是 component 内部 artifact；只有某条 record 实际失败的 criterion 才应把其 observed value、effective threshold 与 policy source 摘入该 record 的 fact。这样既能解释“哪个 source policy 形成了本次有效阈值”，又不把整张 policy table 复制到每条 fact。

source-aware molecule filtering 的 v0 组合规则是：global policy 是默认基线；匹配的
source policy 只能逐 criterion 放宽该基线；多个 source 匹配时采用最宽松的有效阈值；若
多个 policy 共同给出相同的有效阈值，则 `policy_sources` 保留它们全部；未配置某个
criterion 的 source 不影响 global criterion；source filtering 明确 `enabled=False` 时，该
source 对本 action 完全豁免；PAINS 同样按最宽松原则处理。该规则是当前 action 的 policy
语义，不是通用 policy engine。

#### **Audit event 声明属于 component/action**

当 auditable action 的 event 语义稳定后，component 可以在内部声明自己可能产生的
`AuditEventSpec`，例如：

```text
event_type,
event_code,
condition_codes,
detail_fields,
description
```

这些声明应是 component-scoped，而不是全局 event ontology。`event_type` 可以是跨
component 查询的少数通用动词，例如 `dropped`、`blocked`、`assigned` 或 `resolved`；
`event_code` 和 `condition_codes` 默认只在所属 component/action 内有稳定统计语义。

推荐形态是 component 显式提供声明，central registry 自动收集：

```text
MoleculePropertyFilterer.audit_events() -> list[AuditEventSpec]
register_audit_event_specs([MoleculePropertyFilterer, ...])
```

registry 可以从 component class 或 component name 自动补足 ownership，不要求每条
`AuditEventSpec` 手写绑定 component。这样既保留静态可追踪性，也避免 import side
effect 式的隐式注册。registry 的职责是验证、索引、文档生成和 view API 辅助；它不替
component 解释 event 的业务语义。

`MoleculePropertyFilterer` 的 v0 event 形状说明了这条边界：property calculation
capability 只返回逐行机械失败 code；通用 criteria evaluator 只返回 failed criterion
ID；filter component 保留 properties 与 compiled criteria，并在构造 fact 时回查最小
evidence。`condition_code` 表示直接失败条件；criteria failure 的 detail 只保存失败条件
所需的 observed value、effective threshold 和 policy source。此处不要求 capability
把输入 criteria DSL 完整回传，也不要求其他 component 使用同样 detail schema。

一条 record 仍只产生一条 dropped fact。若只失败一个 criterion，`condition_code` 为该
criterion ID；若同时失败多个 criterion，则不存在能够如实代表本次决定的单一 code，
`condition_code` 保持为空，全部直接条件放在 `detail["failures"]`。多条件 grouping 与按
criterion 统计属于未来 projection / view 层的职责。

`calculate_molecular_properties` 的公共 capability contract 返回
`MolecularPropertyCalculationResult`：`properties` 只包含完整计算成功的行，
`failure_codes_by_row` 提供逐行 mechanical failure code。调用方应显式消费这个结果，而
不再假设该 capability 直接返回 property dataframe。

用户自定义的 event grouping / family 不属于 v0 event 基础结构。若某个用户希望把同一
component 内的多个 `condition_code` 合并为一个便于展示或统计的类别，应在 projection /
view 层显式配置，而不是把 `event_family` 固化进每条 event。

原因是 event spec 的目标不是替用户预设一套中层分类学，而是让 component 精确声明自己
会产生哪些稳定事件。若用户需要跨 event code 或跨 component 做 grouping，这通常属于
特殊分析、展示补偿，或提示当前 action 边界可能需要重新审查。Registry 可以帮助发现和
校验 component-scoped events，但不应把这些补偿性 grouping 提升成核心 event 字段。

#### **Policy 与 executor 的复用规则**

`policy computation` 和 `execution` 可以在代码文件上拆开，但不应作为两个可独立跨动作复用的语义对象。

真正应复用的是完整 auditable action：

```text
policy computation + execution + audit responsibility
```

如果另一个调用方需要同一套 policy，应优先复用完整 action/component。若现有 action 不能覆盖新的调用场景，应扩展 action 的输入、输出或执行能力，而不是只把内部 policy builder 抽走给另一个 executor 使用。

只有真正无语义的底层能力，例如 molecular property calculation、ID format check 或通用 criteria evaluator，才应作为 capability 独立跨 action 复用。

#### **Processor 的过渡位置**

Processor 是 source-facing orchestrator。当前 processor 内部直接执行的过滤、清洗或转换逻辑，可以理解为尚未纳入统一 step-component 审计结构的 source-facing action。

如果这些 processor-side action 未来需要进入统一 audit/view 体系，应优先提取或复用完整 component/action，而不是让 processor 直接复用其他 component 内部的 policy builder。

换句话说，当前 processor 中看似“绕过 component”的调用是迁移阶段的结构遗留；目标方向不是复用孤立 policy helper，而是让 processor step/component 化后复用完整 auditable action。

#### **命名与文件组织**

当 policy computation 较小时，应内联在 component 文件中。只有当它满足下面至少一个条件时，才拆成单独文件：

- 需要独立测试。
- 产生需要进入 audit metadata / view material 的 policy artifact。
- 明显拖累 component 文件可读性。
- 与 execution 的边界已经稳定。

拆文件时，policy 文件和 executor/component 文件必须共享清晰的 `action_stem`：

```text
<action_stem>_policy.py
<action_stem>.py / <action_stem>_filterer.py / <action_stem>_resolver.py
```

例如：

```text
molecule_property_filtering/molecule_property_filterer_policy.py
molecule_property_filtering/molecule_property_filterer.py
```

或在同一个 step family 下。下面的 `task_graph_split` 结构记录 2026-07-03 时的实现，
不再作为未来 split component 边界：

```text
task_graph_split/
├── record_partition_policy.py
├── record_partitioner.py
├── label_split_policy.py
├── label_splitter.py
├── background_leakage_policy.py
└── background_leakage_filter.py
```

不要把 `*_policy.py` 当成自由 helper 到处 import。外部调用方应优先 import 完整 action/component。

#### **非目标 (Non-Goals)**

本 ADR 不要求立刻把所有现有 component 拆成 policy 文件和 executor 文件。

本 ADR 不要求引入通用业务规则引擎、声明式 DSL 或全局 `policies/` 目录。

本 ADR 不要求立即把所有 processor 改造成 step/component。processor 的 component 化应按 audit/view 需求逐步进行。

#### **被拒绝方案 (Rejected Alternatives)**

##### **1. 把 policy builder 视为独立 component**

拒绝原因：policy computation 本身通常不改变数据命运。若把它作为独立 component，会产生“只思考不行动”的 audit unit，导致 drop responsibility 被拆散。

##### **2. 允许 policy builder 跨多个 executor 自由复用**

拒绝原因：这会让同一套 policy 服务多个不同 action，造成 audit ownership 松散，也会让文件放置和命名失去稳定边界。若需要复用，应复用完整 auditable action。

##### **3. 建立全局 `policies/` 层**

拒绝原因：当前 policy 与所属 component / step family 关系很紧。全局目录会鼓励跨动作复用 policy helper，弱化 action ownership。

##### **4. 所有 policy computation 都强制内联**

拒绝原因：HelixPipe 强调 config 和声明式控制，某些 policy computation 会复杂到需要独立测试、独立阅读，并成为 audit/view material。强制内联会让 component 文件过大。

#### **后果 (Consequences)**

**正面影响：**

- component 的 audit ownership 更清晰：summary 归属于完整 action，而不是 policy helper 或 capability。
- 后续 molecule filtering、task split、augmentation、negative sampling、repair / pruning 都可以使用同一套 action 结构理解。
- policy artifact 可以进入 audit metadata / view material，但不会制造新的 component 层级。
- 文件命名约束让同一 step family 下多个 policy/action 组合更容易阅读。

**负面影响/权衡：**

- 一些现有 helper 需要逐步迁移到所属 component/action family 下，而不是保留在 services 顶层。
- 代码复用不再鼓励“抽一个 policy helper 到处用”，而要求优先复用完整 action；短期可能需要扩展 action 输入/输出。
- processor 侧逻辑在完全 component 化前会有过渡期，需要在 review 中持续标记哪些调用仍是 historical source-facing action。

#### **当前落点 (Current Application)**

- `split_records` 当前代码仍包含 `TaskRecordPartitioner`、`EvaluableLabelSplitter`、
  `BackgroundLeakageFilter`，但 ADR-019 已将未来语义收束为统一的 fold 角色与可见性动作；
  这三个对象不再被要求各自拥有独立 action / fact authoring 边界。
- molecule filtering 后续应向完整 action/component 收敛。
  `molecule_property_filtering/molecule_property_filterer_policy.py` 不应作为自由复用
  helper 暴露；它应靠近对应 molecule filtering action，并与 executor 文件共享
  action stem。
- 通用 criteria evaluator 可以作为 capability 独立存在，因为它只做机械规则比较，不解释 `FilteringConfig`、source policy 或 audit ownership。

#### **关联文档**

- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/adr/012-component-step-pipeline-boundaries.md`
- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
