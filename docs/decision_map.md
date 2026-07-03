# HelixPipe Decision Map

> 本文件是稳定设计决策的导航图，不替代 ADR、glossary 或 project structure。
> 未来 agent 如果在对话中形成新的稳定边界，应把完整解释沉淀到相应 ADR /
> glossary / project doc，再在这里追加短索引。

## How to Use This File

- 先读 `docs/current_week_plan.md` 理解当前执行主线。
- 再读本文件定位已经接受的设计决策，避免重复讨论已经稳定的边界。
- 需要完整论证时，转到 `Owned by` 指向的 ADR、glossary 或 project doc。
- 不要把未稳定的想法、临时 review 备注或停车场问题直接写进本文件。

## Core Decision Chain

### D01. HelixPipe 是 data-centric graph compilation / diagnostics 工具

- **Decision:** HelixPipe 的核心不是提出一个更强模型，而是编译、审计和解释 DTI benchmark 所用的数据图、fold view、provenance 和 protocol 条件。
- **Owned by:** `docs/research_positioning.md`, `docs/adr/015-data-centric-graph-view-semantics.md`
- **Why it matters:** baseline、exporter、diagnostics 和 view API 都应围绕数据对象和实验协议，而不是围绕某个模型训练入口。
- **Status:** accepted

### D02. Baseline repo 是薄消费者，HelixPipe 拥有 split / leakage / provenance

- **Decision:** HelixPipe 负责 split、negative sampling、node mapping、leakage policy、fold identity 和 manifest provenance；baseline repo 只消费导出的任务视图。
- **Owned by:** `docs/research_positioning.md`, `docs/project_structure.md`
- **Why it matters:** 保证 benchmark 公平性和可审计性，避免每个 baseline 内部重复生成不可比较的 fold。
- **Status:** accepted

### D03. Core abstraction chain 是 Capability -> Component -> Step -> Pipeline

- **Decision:** Capability 提供机械能力；Component 是最小 audit responsibility unit；Step 是局部 aspect / audit question 编排器；Pipeline 是 run-level / artifact lifecycle 编排器。
- **Owned by:** `docs/glossary.md`, `docs/adr/012-component-step-pipeline-boundaries.md`
- **Why it matters:** 文件放置、复用边界、audit ownership 和 view 下钻路径都依赖这条链。
- **Status:** accepted

### D04. Step 和 Pipeline 都是 concern-bounded orchestrator

- **Decision:** Step 和 pipeline 的边界由 primary concern 切换决定，不由函数长度、文件边界或实现方便性决定。Pipeline 层围绕 awareness layer / constraint layer 的显性化重心；Step 层围绕 local aspect / audit question。
- **Owned by:** `docs/glossary.md`, `docs/adr/012-component-step-pipeline-boundaries.md`
- **Why it matters:** 解释为什么 validate / filter 可以在同一 step 下但仍是不同 component，也解释为什么 data layer / artifact layer 不是固定线性 stage。
- **Status:** accepted

### D05. Awareness layers 不是互斥阶段

- **Decision:** `biology-aware`、`graph-aware`、`experiment-aware` 从一开始共同存在，只是在不同 pipeline family / artifact lifecycle 中成为不同的主导 concern。
- **Owned by:** `docs/glossary.md`, `docs/adr/015-data-centric-graph-view-semantics.md`
- **Why it matters:** 避免把 physical graph、augmented graph、task graph 误解为互相隔离的阶段；后续实验视图不能回写全局事实有效性。
- **Status:** accepted

### D06. AuditTrail -> AuditStepSummary -> AuditComponentSummary 是审计主轴

- **Decision:** Component summary 是责任来源事实；step summary 是用户视角 overview projection；pipeline 拥有 `AuditTrail` append 点；audit context 只是坐标 helper。
- **Owned by:** `docs/adr/013-audit-ownership-and-step-overview-projection.md`, `docs/glossary.md`
- **Why it matters:** view API 和 diagnostics 应读取稳定 summary / metadata，而不是依赖各阶段临时 DataFrame。
- **Status:** accepted

### D07. Step warnings 只兜底编排 / dispatch / contract 异常

- **Decision:** `AuditStepSummary.warnings` 用于 step 编排、dispatch、contract 衔接或 overview projection 中观察到的非正常情况，不替代 component summary，也不自动并入业务 drop reason。
- **Owned by:** `docs/current_week_plan.md`, `docs/glossary.md`, `docs/review_ledger.md`
- **Why it matters:** 未知 entity type 等问题不应伪装成 component drop；常规业务丢弃仍由 component 解释。
- **Status:** accepted

### D08. Component 是完整 auditable action，不只是 executor

- **Decision:** 一个 component/action 可以包含 policy computation 和 execution。Policy 可以拆成同 stem 文件，但不是独立 audit unit，也不应作为自由 helper 跨 action 复用。
- **Owned by:** `docs/adr/016-policy-computation-and-auditable-action-ownership.md`, `docs/glossary.md`
- **Why it matters:** molecule filtering、split partitioning 等动作应复用完整 action，而不是只复用内部 policy builder。
- **Status:** accepted

### D09. `split_records` 是 protocol-aware fold view construction

- **Decision:** `split_records` 不是普通随机切分脚本，而是 task graph / fold view 的局部编排器；partition、label split、background leakage filtering 是同一 fold-view audit question 下的 component chain。
- **Owned by:** `docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md`, `docs/current_week_plan.md`
- **Why it matters:** fold visibility、label role、background leakage 和 evaluation scope 都应可解释，并且不能污染 physical facts。
- **Status:** accepted

### D10. PhysicalGraph 是 record-grounded factual base，不是最终训练图

- **Decision:** Physical graph 保存全局可信事实底座；protocol / fold-conditioned visibility、mask、negative label 和 evaluation scope 属于 task graph / fold view。
- **Owned by:** `docs/adr/015-data-centric-graph-view-semantics.md`, `docs/glossary.md`
- **Why it matters:** 防止把 fold-local pruning 回写成 global physical graph validity。
- **Status:** accepted

### D11. `validate_entities` 当前表达 entity eligibility aspect

- **Decision:** 当前 `validate_entities` step 不只是狭义 ID validate，而是 physical graph 前的 entity eligibility / 准入严谨性 aspect。Molecule identity / structure validation 与 molecule property filtering 应拆成不同 component，但可同属这个 step。
- **Owned by:** `docs/adr/012-component-step-pipeline-boundaries.md`, `docs/current_week_plan.md`, `docs/review_ledger.md`
- **Why it matters:** 后续拆分 `MoleculeEntityValidator` 与 `MoleculePropertyFilterer` 时，应保留 step-level overview projection，同时让 component responsibility 更清楚。
- **Status:** accepted; implementation in progress

### D12. Molecule filtering 应收敛为完整 component/action

- **Decision:** molecule filtering 的目标结构是：component 内部构造 source-aware criteria / policy，调用机械 evaluator capability，再生成 component audit。Capability 不理解 `FilteringConfig` 或业务语义。
- **Owned by:** `docs/current_week_plan.md`, `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- **Why it matters:** 让 drop reason 能追溯到具体条件，同时维持 capability / component 的边界。
- **Status:** accepted; implementation in progress

## Maintenance Rule

当新的设计讨论稳定为可执行边界时，未来 agent 应执行以下动作：

1. 把完整语义写入 `docs/glossary.md`、相关 ADR 或 `docs/project_structure.md`。
2. 如果它影响当前执行路线，把迁移状态写入 `docs/current_week_plan.md`。
3. 如果它只影响当前 diff 审查，把临时状态写入 `docs/review_ledger.md`。
4. 在本文件追加一条短索引，指向真正拥有完整解释的文档。
