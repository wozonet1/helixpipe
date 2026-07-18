# HelixPipe Decision Map

> 本文件是稳定设计决策的导航图，不替代 ADR、glossary 或 project structure。
> 未来 agent 如果在对话中形成新的稳定边界，应把完整解释沉淀到相应 ADR /
> glossary / project doc，再在这里追加短索引。

## How to Use This File

- 先读 `docs/current_week_plan.md` 理解当前执行主线。
- 再读 `docs/design_principles.md` 理解跨 ADR 的设计原则。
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
- **Owned by:** `docs/glossary.md`, `docs/adr/012-component-step-pipeline-boundaries.md`, `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 文件放置、复用边界、audit ownership 和 view 下钻路径都依赖这条链。
- **Status:** accepted

### D04. Step 按局部 concern 组合，Pipeline 按完整产物闭合

- **Decision:** Step 是围绕 local aspect / audit question 的递归组合编排器；Pipeline 是产生语义自洽、可独立 checkpoint 产物的根级组合 Computation。Primary concern 切换可以提示新的产物边界，但 Pipeline 不仅因为关注点名称变化而成立。
- **Owned by:** `docs/glossary.md`, `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 解释为什么 validate / filter 可以在同一 Step 下但仍是不同 Component，也避免把任意 Step 分组提升为复现边界，或把 data layer / artifact layer 误当成固定线性 stage。
- **Status:** accepted

### D05. Awareness 是主要架构边界的推导根模型

- **Decision:** 重要语义边界先由主导 awareness、原生观察对象、用户问题和其他 awareness 的细节是否需要显式浮现共同确定。`biology-aware` 保护 record-grounded factual validity，`experiment-aware` 以较窄含义保护实验目的、公平性、严谨性、可比较性和复现性；二者不构成包含关系。Canonical graph 之后，`graph-aware` 成为面向每个 graph world 及 scope / visibility / sampling / model-subgraph 结果的持续检查线，通过 Metric、Diagnostics 和 policy evidence 伴随 experiment-aware。Augmentation 是 sibling graph worlds，不建立独立检查阶段。横切的 `computation-aware` 固定 Definition / Policy -> bound Computation -> Result / materialization 分层。
- **Owned by:** `docs/awareness_model.md`, `docs/glossary.md`, `docs/design_principles.md`
- **Why it matters:** 让 Audit、QueryView、Metric、Scope、Computation identity 和 Result 边界能够从统一认识方法重新推导，而不是只保存局部结论或按后端方便性设计。
- **Status:** accepted

### D06. AuditLedger / AuditFact 是当前审计主轴

- **Decision:** 旧的 `AuditTrail` / `AuditStepSummary` / `AuditComponentSummary` / `DropEvent` / `AuditCollector` 已从实现主线删除。当前实现以 `AuditLedger` 保存 run-level facts，以 `AuditFact` 表达 component-authored record-level evidence；audit context 仍只是坐标 helper。
- **Owned by:** `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/glossary.md`
- **Why it matters:** 迁移窗口内不为旧 summary API 保留兼容壳，避免审计模型继续双轨；overview/counts/samples 应由 ledger query / projection 生成。
- **Status:** accepted

### D06a. `AuditFact` 是未来 audit-view 的细颗粒度事实底座

- **Decision:** View API 应以 component-authored `AuditFact` / evidence layer 作为可查询事实底座；counts / samples / overview 是 projection，不承担事实层职责。`DropEvent` 已删除，不再作为中间事件模型保留。
- **Owned by:** `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/glossary.md`
- **Why it matters:** 保持底层事实丰富、中层 summary 薄、上层查询自由度由框架 view API 提供，避免每个 step / pipeline 发明不可迁移的厚重中层结构。
- **Status:** accepted; implementation started

### D06b. Summary 是 View API 的 projection，不是流程内事实层

- **Decision:** `AuditLedger` 保存 append-only facts 和 run metadata；summary / count / sample / temporary overview metadata 都是 projection，不作为长期 API。`AuditViewRecipe` 是可保存、可复用、可覆盖的查询定义，但 v0 先推迟 recipe 和 artifact join，优先把 facts 做扎实。
- **Owned by:** `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/glossary.md`, `docs/design_principles.md`
- **Why it matters:** Pipeline / step / component 应专注于产生领域数据、artifacts 和 `AuditFact`；用户自由度最终来自框架级 view / projection，而不是每个流程单元自己发明厚重 summary schema。
- **Status:** accepted; implementation started

### D07. Step warnings 只兜底编排 / dispatch / contract 异常

- **Decision:** `AuditWarning` 用于 step 编排、dispatch、contract 衔接或 overview projection 中观察到的非正常情况，不替代 record-level facts，也不自动并入业务 drop reason。
- **Owned by:** `docs/current_week_plan.md`, `docs/glossary.md`, `docs/review_ledger.md`
- **Why it matters:** 未知 entity type 等问题不应伪装成 component drop；常规业务丢弃仍由 component 解释。
- **Status:** accepted

### D08. Component 是完整 auditable action，不只是 executor

- **Decision:** 一个 component/action 可以包含 policy computation 和 execution。Policy 可以拆成同 stem 文件，但不是独立 audit unit，也不应作为自由 helper 跨 action 复用。
- **Owned by:** `docs/adr/016-policy-computation-and-auditable-action-ownership.md`, `docs/glossary.md`
- **Why it matters:** molecule filtering、split partitioning 等动作应复用完整 action，而不是只复用内部 policy builder。
- **Status:** accepted

### D09. `split_records` 是 protocol-aware fold view construction

- **Decision:** `split_records` 不是普通随机切分脚本，而是生成 per-fold TaskGraph Pipelines 及其
  命名 `GraphViewDefinition` / 答案集合的统一动作。只有当 split 必须一次全局求解或保存共同成员
  assignment 时，才先建立共享 SplitAssignmentComputation。FoldPlan 在 children
  成立后以 parallel hub 组织它们，不是该动作的反向输入。当前 partition、label split、background
  leakage filtering 链条属于待迁移实现，不再是未来固定 component 边界。
- **Owned by:** `docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md`, `docs/adr/019-unified-semantic-view-and-action-boundary.md`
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
- **Why it matters:** 后续拆分 `MoleculeEntityValidator` 与 `MoleculePropertyFilterer` 时，过渡期仍需能呈现 step-level overview，但目标事实来源应迁移到 component-authored facts，同时让 component responsibility 更清楚。
- **Status:** accepted; implementation in progress

### D12. Molecule filtering 应收敛为完整 component/action

- **Decision:** molecule filtering 的目标结构是：component 内部构造 source-aware criteria / policy，调用机械 evaluator capability，再生成 component audit。Capability 不理解 `FilteringConfig` 或业务语义。
- **Owned by:** `docs/current_week_plan.md`, `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- **Why it matters:** 让 drop reason 能追溯到具体条件、有效阈值和 source policy，同时维持 capability / component 的边界。
- **Status:** accepted; implementation in progress

### D13. 异构图学习是 HelixPipe 的长期范式锚点

- **Decision:** HelixPipe 的长期价值不依赖某个具体 GNN 架构，而依赖更基础的范式：异构关系结构作为机器学习实验对象、证据组织方式和计算资源。只要模型真实利用图结构，无论是 message passing GNN、Graph Transformer、GraphRAG、多模态 graph foundation model 还是 foundation model + graph adapter，都仍然需要可审计的 split、leakage、edge role、provenance、entity / relation eligibility 和 task view legality。
- **Owned by:** `docs/research_positioning.md`, `docs/adr/015-data-centric-graph-view-semantics.md`
- **Why it matters:** 防止 HelixPipe 被误解为普通包装工具或短期 GNN 训练框架；graph view / audit / diagnostics 的指标来自关系型学习的结构性约束，因此具有长期有效性。
- **Status:** accepted

### D14. `AuditFact` 使用 context + selector-shaped subject + component-local event

- **Decision:** 未来 `AuditFact` 的核心结构是 `context + subject_selector + event + metadata`。`context` 复用 audit context 坐标；`subject_selector` 是 `EntitySelector | RelationSelector`，不另起 `AuditSubject` 或 subject wrapper。Selector 是全框架 biological subject language：entity 以 `auth_ids` 等生物/数据原生字段描述，relation 以 source entity、target entity、relation type、source / evidence 字段描述，`LogicID`、row id 和 graph edge id 是 backend 转换或调试结果。`event_type` 可跨 component 查询，但 `event_code` / `condition_code` 默认是 component-local；结构化证据进入 `event.detail`，未稳定信息才进入 `AuditFact.metadata`。
- **Owned by:** `docs/glossary.md`, `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- **Why it matters:** 避免另起 `AuditSubject` / 全局 event ontology，也避免把细粒度语义继续塞进 summary metadata 或旧 `DropEvent`；View API 的自由度应来自 context selector、subject selector、event selector 和 projection。
- **Status:** accepted; implementation deferred

### D15. HelixPipe 是 programmable graph experiment compiler + observability plane

- **Decision:** HelixPipe 的长期定位不是固定数据集、单模型仓库或普通 KG benchmark，而是面向科研关系数据的可编程图实验编译器，并内置科研级可观测与控制平面。用户自有 records / resources 应被编译为 canonical identity、typed relation facts、physical graph、augmentation candidates、task / fold views 和 model-specific export views；diagnostics、audit facts、checkpoint、fold-specific query、graph view delta 和 resource contribution analysis 属于核心价值。
- **Owned by:** `docs/adr/017-programmable-graph-experiment-compiler.md`, `docs/research_positioning.md`, `docs/adr/015-data-centric-graph-view-semantics.md`
- **Why it matters:** 这个定位区分 HelixPipe 与 TDC、OpenBioLink、DGL / PyG 和普通 DTI / KG 模型仓库；DTI 是 reference workload，不是终局边界。后续扩展应围绕 core waist 与 extension surface 收敛，而不是把资源、模型或展示形态硬编码进 core。
- **Status:** accepted; implementation in progress

### D16. 研究子图通过候选、增强感知检查与选择后冻结

- **Decision:** 物理图保留完整可信事实；采样组件可以生成多个封闭候选研究子图，并对每个候选同时检查物理结构和内部增强条件。系统可以在候选报告后暂停，等待用户选择，再冻结正式研究子图。当前条件性增益验证允许选择增强条件较强但结构健康的候选；未选中不等于无效。冻结研究子图是后续 folds 的共同全集，并保存候选选择所需的 task-independent augmentation layers；base / augmented 是否可见由具体 `GraphViewDefinition` 决定，不建立必需的独立 Augmentation Pipeline。
- **Owned by:** `docs/adr/018-research-subgraph-candidates-and-freeze.md`, `docs/adr/022-frozen-research-graph-augmentation-branches.md`
- **Why it matters:** 让规模控制、增强实验条件、用户选择和科研结论范围保持可解释，同时保证无增强 / 有增强实验共享同一基础研究子图。
- **Status:** accepted; implementation deferred

### D17. AuditView 与算法 View 共享统一语义查询层

- **Decision:** HelixPipe 将以统一的只读语义 View（视图查询）作为审计、图、任务和后端查询边界。`EntitySelector | RelationSelector` 是跨表共享的主体选择语言；View 负责把主体选择、图上下文、实验上下文和只读操作编译为 SQL / 后端查询。长期 View DSL 是由 Registry / Ontology 驱动、有类型并绑定明确查询全集的声明式语言；Selector 支持字段逻辑，View 支持有类型的集合组合。`GraphViewDefinition` 始终产生主干之外的 QueryView；它可以供 Metric 或 Component 读取，但只有完整 ComponentComputation 能推进主干，不另建“主干 View”类型。AuditView 与面向算法的 View 查询不同数据表，但共享同一个 View 核心。物理图、augmentation layer 和 fold View 等图状态保持逻辑可区分、可重建，但不绑定具体 DataFrame、数据库表或 checkpoint 形式。
- **Owned by:** `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- **Why it matters:** 让 HelixPipe 成为 SQL / 表式后端与图实验语义之间的稳定桥梁，同时避免审计视图、算法查询和不同存储后端各自重复实现主体选择、查询与上下文语义。
- **Status:** accepted; implementation deferred

### D18. 新增抽象必须保存实验语义，而不是重做机械能力

- **Decision:** 每个进入 HelixPipe core 的新增抽象都必须说明它保存了哪一种实验语义。通用图算法、集合运算、查询执行、储存、绘图和训练运行时应优先复用成熟工具；薄 adapter 或编译边界只有在绑定 HelixPipe 的身份、类型、范围、可见性、来源、验证或重放契约时才构成必要抽象。
- **Owned by:** `docs/design_principles.md`, `docs/adr/017-programmable-graph-experiment-compiler.md`, `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- **Why it matters:** 防止 core 扩张为通用图算法或数据库框架，同时保留真正承载实验语义的 View、diagnostics、adapter 和 projection 边界。
- **Status:** accepted

### D19. Graph / task metric 只能通过 View 查询体系看见图

- **Decision:** Metric 是建立在 View API 上的只读计算机械能力，从受 Audit 保护的 biology -> graph 编译所产出的 canonical node / edge 开始工作；record 去重、冲突消解、聚合、路由和平行边 policy 必须在此前完成。MetricDefinition 可以声明所需 GraphViewDefinition、biology-aware SubjectSelector、绑定 reference View 的图结构条件和显式计算参数；binder 将这些规则绑定成具有明确 Data producer 与 Sequential Context Hub 的 QueryView Computations，真正进入依赖 DAG 的 MetricComputation 只引用 QueryView ComputationIDs、显式参数和必要的上游 MetricComputationIDs，不直接消费未绑定 Definition。Metric 不认识 pipeline stage、preset、FoldPlan、知名 View 名称、底层 DataFrame 或存储后端，也不在 relation fact / resolved relation / topology edge 层级间切换。Preset、FoldPlan 字段和 physical / background / augmented 等知名坐标只在 metric 系统外部生成或定位具体 View。需要孤立节点或覆盖分母时，实体全集必须来自 bound QueryView，不能从关系端点反推。Degree、hop、component 等结构筛选属于独立的 View 图结构条件，不扩张 `EntitySelector | RelationSelector`。Metric 本身不是 Diagnostics；只有以 QueryView / Metric 为主体并最终停在观察结果的工作流才是 Diagnostics。若 Component 消费 MetricComputation 并改变主干，该 Metric 是 policy evidence。
- **Owned by:** `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- **Why it matters:** 保证用户显式定义的细粒度 View 与便利模板走同一执行核心，使自定义 metric 保持 graph-aware / task-aware，同时与 pipeline 生命周期和物理存储解耦。
- **Status:** accepted; API naming and implementation deferred

### D20. MetricComputation 可组合，MetricResult 可查询

- **Decision:** MetricResult 可以保留或引用 canonical node-level / edge-level 的主体计算值和不可变 member set，供查询与下钻。后续 View、metric 或 Component policy 若消费这些值，依赖的是 producer MetricComputationID；resolver 在执行时读取对应 Result，Result 本身不进入依赖图。Metric 依赖统一编译为不可变计算计划。每个结果绑定实际输入 View、formula、参数、typed subject kind 和版本化 identity space；同一 finalized Physical Graph 的派生 View 可以直接按空间内 LogicID 对齐，跨空间时必须通过 canonical identity 映射。MetricResult 作为终点时是 Diagnostics evidence；被 Component 消费时是 policy evidence。
- **Owned by:** `docs/adr/019-unified-semantic-view-and-action-boundary.md`, `docs/glossary.md`
- **Why it matters:** 让 summary、下钻、metric 组合和跨 View 比较共享同一主体级证据，同时保持存储、索引和机械集合运算可以由不同后端实现。
- **Status:** accepted; API and storage format deferred

### D21. 派生图对象采用后端无关的 Computation 身份

- **Decision:** View 是同时绑定作为 Data 的 graph-producing producer ComputationID、作为 Context 的当前 SequentialComputationHubID、GraphViewDefinition、semantic config 与必要实现条件的只读 `Computation`，不直接引用 IdentitySpace、GraphUniverse、FoldPlan 或物理存储。框架内派生 artifact 统一以 producer Computation 取得科研身份；下游逻辑依赖只引用 producer ComputationID 或 non-executing ComputationHubID。`ComputationID -> ResultRecord` 是执行后结果的单向索引，Result 内的命名读取面、backend handles 和 payload checksum 不形成第二套依赖身份。FoldPlanID 是 ParallelComputationHubID 的领域化形式；FoldPlan 只组织已经成立的 per-fold PipelineComputation，并通过 child ID 间接传播 config / seed 变化。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 避免 View 与 FoldPlan 循环依赖、结果身份与载荷 checksum 双轨，以及为每个派生图重复读取和散列数据；同时保持 SQL 下推、lazy execution、不同等价后端和物理储存形式可以独立演化。
- **Status:** accepted; implementation deferred

### D22. HelixPipe 保证 declared-input reproducibility，不接管源数据治理

- **Decision:** HelixPipe 只为没有框架内 producer 的实际 SourceSnapshot 按内容建立根身份；之后所有确定性派生 artifact 均以 producer Computation 寻址。源文件保存、数据集版本和格式治理、跨格式或跨来源科研等价判断属于用户责任。不同 CompilationComputation 即使执行后 payload 完全相同，也不自动合并 Audit、provenance 或实验身份；后端可以共享物理内容，但 Computation 身份保持不同。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 防止 HelixPipe 扩张为源数据资产管理或自动科研等价判定系统，同时避免为 IdentitySpace、GraphUniverse 或 AuditLedger 重新扫描派生内容建立第二套身份。
- **Status:** accepted; SourceSnapshot and result record schema deferred

### D23. ComputationHub 显式区分并行组合与时序主干

- **Decision:** 此前暂称 `GraphComposition` / `CompilationComposition` 的 thin 依赖对象统一理解为 ComputationHub 对象族，但必须区分两种关系：`ParallelComputationHub` 以稳定 keyed mapping 组合互不依赖且合并兼容的 children，成员顺序不进入身份；`SequentialComputationHub` 记录有因果先后的主干推进，顺序进入身份。Hub 不执行、不物化数据、没有 ResultBundle。PipelineDefinition 把 Step 嵌套规范化为 Component / Hub DAG；Step 名称与嵌套不进入身份。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** Plan 与 Composition 都能压缩依赖，但一个表达 siblings，一个表达 causality；若不区分，成员顺序、冲突写入和 child / plan 循环依赖会被隐藏。Hub 也让下游只传递 thin ID，同时保留可下钻 ancestry。
- **Status:** accepted; final names and API deferred

### D24. Audit 随 component result bundle 产生并复用

- **Decision:** 单条 `AuditFact` 是带 component computation 上下文的局部行为记录，不建立独立内容身份。每个 component computation 联合产生 data output、audit segment、provenance 与必要统计；复用以整个 compilation 或 component result bundle 为单位。策略阶段固定因果编排 DAG，AuditLedger 再按 plan 组合 segments。未来可允许用户指定 base run，复用相同前缀并重跑变化后缀；base run 不进入新 ComputationID，增量执行必须与完整重跑语义等价，record-level delta 只由显式支持的 component 提供，当前不作为主要实现目标。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`, `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
- **Why it matters:** 只有与可整体跳过执行边界一致、且能在执行前由已声明依赖算出 key 的块状复用才能减少计算。单条 fact 必须产生后才能比较内容，至多节省少量存储，还会错误合并来自不同 input / plan context 的行为证据；component result bundle 则可在执行前复用相同前缀、传递失效变化后缀。Audit 又不能独立逆向重建 normalize、resolve 或 aggregate 后的数据，因此必须与业务输出和 provenance 原子命中、失效和恢复。
- **Status:** accepted; component bundle and delta execution APIs deferred

### D25. Computation 统一拆分为 Data、Action、thin Context 与行为条件

- **Decision:** 每个确定性 Computation 在执行前绑定 Data、完整 Action / Policy、thin Context / ComputationHub，以及所有会影响结果的 seed、规则版本和实现条件。Component 是编译世界中可能改变数据的最小可审计 Computation，并推进 sequential hub；View 与 Metric 是 canonical graph 世界中的只读 Computation。Audit 是 Component 的执行证据；Diagnostics 是 View / Metric 最终停在观察结果的工作流。若 Component 消费 MetricComputation，Metric 是 policy evidence，而不是 Diagnostics。SourceSnapshot 改变默认使相关 ComponentComputation 失效，跨 snapshot 局部复用只由未来能证明与完整重放等价的 delta run 提供。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 这把反复使用的 policy-execution 分离与依赖拆解合并为一套贯穿前后两层的方法，使 Component 和 View 共享相同身份与重放逻辑，同时仍保持前者可能写数据、后者只读的责任差异；thin Composition 也避免把科研身份绑定到临时物理结果、展示顺序或后端实现。
- **Status:** accepted; ComputationHub class, schema and API deferred

### D26. Pipeline 是 checkpoint 封装边界，Step 只是递归编排器

- **Decision:** Component 是具有数据处理语义的原子 Computation；Step 可以递归组合 Components 或其他 Steps，但不拥有稳定 ResultBundle 或独立复现身份。PipelineDefinition 保存规范化后的 Component / Hub DAG，不单独重复一个 final semantic composition 输入；Pipeline 是产生单一主要自洽产物和完整逻辑 checkpoint 的根级组合 Computation，下游只引用上游 PipelineComputationID。当前主干是 PhysicalGraph Pipeline -> FrozenResearchGraph Pipeline -> 同一个 FoldTaskGraphPipelineDefinition 按 fold_key 实例化的多个 per-fold PipelineComputations。所有 folds 共享冻结研究图；FoldPlan 只是组织这些 children 的 parallel hub，不是 Pipeline、Result 或 child 的依赖。
- **Owned by:** `docs/adr/012-component-step-pipeline-boundaries.md`, `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 该边界让依赖封装、复现粒度、checkpoint 和图产物阶段保持一致；Step 可以按复杂度任意嵌套而不会仅因重命名或重分组使科研身份失效，Pipeline 则向下游隐藏内部上下文，同时保留可查询的 Computation ancestry。逻辑 checkpoint 可以采用 base + delta 的物理形式，不要求重复复制全量数据。
- **Status:** accepted; pipeline result contract and concrete class names deferred

### D27. 数据世界派生、范围关系与 augmentation sibling fork 分层

- **Decision:** Owning data-affecting Component / Pipeline 通过 Data World Derivation 产生新数据世界；QueryView 只读，不自行推进主干。Scope Relation 只比较同一 FrozenResearchGraph 的 frozen membership 有多少被后续 lineage 承诺继续使用，可以 preserve 或 narrow，不包含 augmentation layer visibility 或 derived fact 数量。Frozen membership 是该冻结研究图选定的 canonical entities 与 canonical base relations，不建立第二个 Base 对象或身份。Augmentation 从共同 base producer 建立 sibling lineages：base 侧复用原 producer，augmented 侧派生 layer / delta；freeze 后的 base-visible / augmented-visible QueryViews 只改变 visibility。编译中被排除的 records 进入 Audit 且从未成为 PhysicalGraph facts；未选研究子图的有效 physical facts 和 fold-hidden frozen facts 分别属于范围选择与 task visibility，不写成 drop AuditFact。
- **Owned by:** `docs/awareness_model.md`, `docs/glossary.md`, `docs/adr/019-unified-semantic-view-and-action-boundary.md`, `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`, `docs/adr/022-frozen-research-graph-augmentation-branches.md`
- **Why it matters:** 这把数据内容的增加/排除、frozen membership 的保持/收紧、layer visibility 和 lineage 分叉拆成不同关系；既保留 compile-time invalidity 与正常研究范围选择的区别，也保证 base / augmented 与跨 fold 对比共享同一个 FrozenResearchGraph。
- **Status:** accepted; concrete pipeline and result schemas deferred

## Maintenance Rule

当新的设计讨论稳定为可执行边界时，未来 agent 应执行以下动作：

1. 把当前完整语义写入 `docs/glossary.md`、`docs/project_structure.md` 等 living docs。若改变
   已接受 ADR 的答案，按 `docs/adr/README.md` 新增 ADR，并只在旧 ADR 顶部记录取代关系。
2. 如果它影响当前执行路线，把迁移状态写入 `docs/current_week_plan.md`。
3. 如果它只影响当前 diff 审查，把临时状态写入 `docs/review_ledger.md`。
4. 在本文件追加一条短索引，指向真正拥有完整解释的文档。
