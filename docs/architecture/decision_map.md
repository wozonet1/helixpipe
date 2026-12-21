# HelixPipe Decision Map

> 本文件是稳定设计决策的导航图，不替代 ADR、glossary 或 project structure。
> 未来 agent 如果在对话中形成新的稳定边界，应把完整解释沉淀到相应 ADR /
> glossary / project doc，再在这里追加短索引。

## How to Use This File

- 先读 [`docs/current_focus.md`](../current_focus.md) 理解当前执行主线。
- 再读 [`design_principles.md`](design_principles.md) 理解跨 ADR 的设计原则。
- 再读本文件定位已经接受的设计决策，避免重复讨论已经稳定的边界。
- 需要完整论证时，转到 `Owned by` 指向的 ADR、glossary 或 project doc。
- 不要把未稳定的想法、临时 review 备注或停车场问题直接写进本文件。

每个条目把两个正交维度分开记录：

- `Decision status` 只说明架构答案是否已经接受；
- `Implementation maturity` 只说明当前仓库的落地程度。`已实施` 表示条目所述的当前承诺范围有
  直接代码与测试，`部分实现` 表示已有直接落点但仍存在已知缺口，`概念性 / API 延后` 表示尚未
  形成对应运行时契约，`不单独落地` 表示该条目是定位或跨实现约束，不能以一个代码对象衡量。

`Implementation anchors` 只指向真正承载该决定的最小代码 / 测试入口；同名 legacy 对象或仅能
说明方向的原型不作为新架构抽象已经落地的证据。

## Core Decision Chain

### D01. HelixPipe 是 data-centric graph compilation / diagnostics 工具

- **Decision:** HelixPipe 的核心不是提出一个更强模型，而是编译、审计和解释 DTI benchmark 所用的数据图、fold view、provenance 和 protocol 条件。
- **Owned by:** `docs/research_positioning.md`, `docs/adr/015-data-centric-graph-view-semantics.md`
- **Why it matters:** baseline、exporter、diagnostics 和 query APIs 都应围绕数据对象和实验协议，而不是围绕某个模型训练入口。
- **Decision status:** accepted
- **Implementation maturity:** 不单独落地（项目定位约束）

### D02. Baseline repo 是薄消费者，HelixPipe 拥有 split / leakage / provenance

- **Decision:** HelixPipe 负责 split、negative sampling、node mapping、leakage policy、fold identity 和 manifest provenance；baseline repo 只消费导出的任务视图。
- **Owned by:** `docs/research_positioning.md`, `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`
- **Why it matters:** 保证 benchmark 公平性和可审计性，避免每个 baseline 内部重复生成不可比较的 fold。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；split、leakage 与 node mapping 已进入主流程，统一 exporter / manifest 契约仍在当前交付阶段收敛
- **Implementation anchors:** [`task_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/task_graph/pipeline.py), [`label_generator.py`](../../src/helixpipe/data_processing/services/label_generator.py), [`test_main_pipeline.py`](../../tests/pipelines/test_main_pipeline.py)

### D03. Core abstraction chain 是 Capability -> Component -> Step -> Pipeline

- **Decision:** Capability 提供机械能力；Component 是最小 audit responsibility unit；Step 是局部 aspect / audit question 编排器；Pipeline 是 run-level / artifact lifecycle 编排器。
- **Owned by:** `docs/glossary.md`, `docs/adr/012-component-step-pipeline-boundaries.md`, `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 文件放置、复用边界、audit ownership 和 view 下钻路径都依赖这条链。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；四层责任已有目录和纵向切片，尚未形成统一 Computation / checkpoint 契约
- **Implementation anchors:** [`criteria_evaluator.py`](../../src/helixpipe/data_processing/services/capabilities/criteria_evaluator.py), [`entity_validation.py`](../../src/helixpipe/data_processing/services/components/entity_validation.py), [`validate_entities_step.py`](../../src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py), [`physical_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/physical_graph/pipeline.py)

### D04. Step 按局部 concern 组合，Pipeline 按完整产物闭合

- **Decision:** Step 是围绕 local aspect / audit question 的递归组合编排器；Pipeline 是产生语义自洽、可独立 checkpoint 产物的根级组合 Computation。Primary concern 切换可以提示新的产物边界，但 Pipeline 不仅因为关注点名称变化而成立。
- **Owned by:** `docs/glossary.md`, `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 解释为什么 validate / filter 可以在同一 Step 下但仍是不同 Component，也避免把任意 Step 分组提升为复现边界，或把 data layer / artifact layer 误当成固定线性 stage。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；当前 Step / Pipeline 已按局部编排与产物流程分开，正式 PipelineComputation identity 与 checkpoint contract 延后
- **Implementation anchors:** [`validate_entities_step.py`](../../src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py), [`physical_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/physical_graph/pipeline.py), [`split_records_step.py`](../../src/helixpipe/pipelines/compilation/task_graph/split_records_step.py)

### D05. Awareness 是主要架构边界的推导根模型

- **Decision:** Awareness 先把现实动机映射为架构关注，再按原生问题分配语义主导权。Experiment-aware 是语义动机根；biology-aware、graph-aware、computation-aware 是平行派生 concerns，分别主导事实成立性、匿名形式图信息环境和计算身份 / 依赖 / 重放。动机包含不赋予 Experiment 全局控制权。
- **Owned by:** `docs/adr/025-experiment-rooted-semantic-awareness-and-authority.md`, `docs/architecture/awareness_model.md`
- **Why it matters:** 区分 motivational containment、semantic authority、supporting、crosscutting 与 surfacing，避免把 awareness 误写成 pipeline stage、对象唯一 ownership 或 Experiment 的全局覆盖关系。
- **Decision status:** accepted
- **Implementation maturity:** 不单独落地（架构推导原则）

### D05a. Author-aware 主导公共语言与受控扩展边界

- **Decision:** Author-aware 吸收源于框架外部、由用户拥有的变化。HelixPipe 提供一族有类型小型公共语言，并只在明确表达能力内保证唯一规范化语义；自动推导声明的后果，不补写科研前提。Preset 只展开已声明的配置自由度，不保存 producer references 或编排 Computation DAG。
- **Owned by:** `docs/adr/026-author-aware-public-language-and-extension-boundary.md`, `docs/architecture/awareness_model.md`
- **Why it matters:** 区分用户接入边界与一般内部模块化，允许渐进降低学习负担，同时避免万能 DSL、便利 preset 或 AI 适配形成第二套语义、依赖和身份系统。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；公共语言、规范化与扩展 API 延后

### D06. AuditLedger / AuditFact 是当前审计主轴

- **Decision:** 旧的 `AuditTrail` / `AuditStepSummary` / `AuditComponentSummary` / `DropEvent` / `AuditCollector` 已从实现主线删除。当前实现以 `AuditLedger` 保存 run-level facts，以 `AuditFact` 表达 component-authored record-level evidence；audit context 仍只是坐标 helper。
- **Owned by:** `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/glossary.md`
- **Why it matters:** 迁移窗口内不为旧 summary API 保留兼容壳，避免审计模型继续双轨；overview/counts/samples 应由 ledger query / projection 生成。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；Ledger / Fact、run-level owner 与两个 Pipeline 接入点已存在，全部 data-affecting Components 的 facts 覆盖尚未闭合
- **Implementation anchors:** [`audit.py`](../../src/helixpipe/diagnostics/audit.py), [`physical_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/physical_graph/pipeline.py), [`task_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/task_graph/pipeline.py), [`test_audit.py`](../../tests/diagnostics/test_audit.py)

### D06a. `AuditFact` 是未来 AuditQuery 的细颗粒度事实底座

- **Decision:** AuditQuery API 应以 component-authored `AuditFact` / evidence layer 作为可查询事实底座；counts / samples / overview 是 projection，不承担事实层职责。`DropEvent` 已删除，不再作为中间事件模型保留。
- **Owned by:** `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/glossary.md`
- **Why it matters:** 保持底层事实丰富、中层 summary 薄、上层查询自由度由框架 AuditQuery API 提供，避免每个 step / pipeline 发明不可迁移的厚重中层结构。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；Fact 查询、计数与抽样已由 Ledger 提供，稳定 AuditQuery / recipe API 延后
- **Implementation anchors:** [`audit.py`](../../src/helixpipe/diagnostics/audit.py), [`test_audit.py`](../../tests/diagnostics/test_audit.py)

### D06b. Summary 是 AuditQuery 的 projection，不是流程内事实层

- **Decision:** `AuditLedger` 保存 append-only facts 和 run metadata；summary / count / sample / temporary overview metadata 都是 projection，不作为长期 API。可保存、可复用、可覆盖的 Audit query recipe 属于延后能力，最终对象名未固定；v0 先推迟 recipe 和 artifact join，优先把 facts 做扎实。
- **Owned by:** `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/glossary.md`, `docs/architecture/design_principles.md`
- **Why it matters:** Pipeline / step / component 应专注于产生领域数据、artifacts 和 `AuditFact`；用户自由度最终来自框架级 AuditQuery / projection，而不是每个流程单元自己发明厚重 summary schema。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；counts / samples 与临时 overview 已作为投影产生，稳定可保存 recipe 和 artifact join 延后
- **Implementation anchors:** [`audit.py`](../../src/helixpipe/diagnostics/audit.py), [`validate_entities_step.py`](../../src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py), [`split_records_step.py`](../../src/helixpipe/pipelines/compilation/task_graph/split_records_step.py), [`test_audit.py`](../../tests/diagnostics/test_audit.py)

### D07. Step warnings 只兜底编排 / dispatch / contract 异常

- **Decision:** `AuditWarning` 用于 step 编排、dispatch、contract 衔接或 overview projection 中观察到的非正常情况，不替代 record-level facts，也不自动并入业务 drop reason。
- **Owned by:** `docs/glossary.md`
- **Why it matters:** 未知 entity type 等问题不应伪装成 component drop；常规业务丢弃仍由 component 解释。
- **Decision status:** accepted
- **Implementation maturity:** 已实施（当前覆盖范围）
- **Implementation anchors:** [`audit.py`](../../src/helixpipe/diagnostics/audit.py), [`validate_entities_step.py`](../../src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py), [`test_audit.py`](../../tests/diagnostics/test_audit.py)

### D08. Component 是完整 auditable action，不只是 executor

- **Decision:** 一个 component/action 可以包含 policy computation 和 execution。Policy 可以拆成同 stem 文件，但不是独立 audit unit，也不应作为自由 helper 跨 action 复用。
- **Owned by:** `docs/adr/016-policy-computation-and-auditable-action-ownership.md`, `docs/glossary.md`
- **Why it matters:** molecule filtering、split partitioning 等动作应复用完整 action，而不是只复用内部 policy builder。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；entity validation 与 molecule filtering 已按完整 action 返回 data + audit，其他 data-affecting actions 尚未全部迁移
- **Implementation anchors:** [`entity_validation.py`](../../src/helixpipe/data_processing/services/components/entity_validation.py), [`molecule_property_filterer.py`](../../src/helixpipe/data_processing/services/components/molecule_property_filtering/molecule_property_filterer.py), [`test_entity_validator.py`](../../tests/data_processing/services/test_entity_validator.py)

### D09. `split_records` 是 protocol-aware fold view construction

- **Decision:** `split_records` 不是普通随机切分脚本，而是生成 per-fold TaskGraph Pipelines 及其
  命名 `GraphScopeDefinition` / 答案集合的统一动作。只有当 split 必须一次全局求解或保存共同成员
  assignment 时，才先建立共享 SplitAssignmentComputation。FoldPlan 在 children
  成立后以 parallel hub 组织它们，不是该动作的反向输入。当前 partition、label split、background
  leakage filtering 链条属于待迁移实现，不再是未来固定 component 边界。
- **Owned by:** `docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md`, `docs/adr/019-unified-semantic-view-and-action-boundary.md`, `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`
- **Why it matters:** split assignment、命名 role / target sets、background leakage 和 evaluation scope 都应可解释，并且不能污染 physical facts。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；fold-scoped partition / label split / background leakage 与 overview 已存在，正式 TaskGraph PipelineComputation、命名结果与 FoldPlan Hub 延后
- **Implementation anchors:** [`split_records_step.py`](../../src/helixpipe/pipelines/compilation/task_graph/split_records_step.py), [`task_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/task_graph/pipeline.py), [`test_split_components.py`](../../tests/data_processing/services/test_split_components.py), [`test_task_graph_audit.py`](../../tests/pipelines/test_task_graph_audit.py)

### D10. PhysicalGraph 是 record-grounded factual base，不是最终训练图

- **Decision:** Physical graph 保存全局可信事实底座；protocol / fold-conditioned task assignment、committed model-input graph、mask、negative label 和 evaluation scope 属于 task graph / fold projection。
- **Owned by:** `docs/adr/015-data-centric-graph-view-semantics.md`, `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`, `docs/glossary.md`
- **Why it matters:** 防止把 fold-local pruning 回写成 global physical graph validity。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；physical preparation 与 fold-local graph construction 已分层，正式 PhysicalGraph / TaskGraph artifact contract 与共享 EdgeResolver 尚未闭合
- **Implementation anchors:** [`physical_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/physical_graph/pipeline.py), [`task_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/task_graph/pipeline.py), [`test_main_pipeline.py`](../../tests/pipelines/test_main_pipeline.py)

### D11. `validate_entities` 当前表达 entity eligibility aspect

- **Decision:** 当前 `validate_entities` step 不只是狭义 ID validate，而是 physical graph 前的 entity eligibility / 准入严谨性 aspect。Molecule identity / structure validation 与 molecule property filtering 应拆成不同 component，但可同属这个 step。
- **Owned by:** `docs/adr/012-component-step-pipeline-boundaries.md`, `docs/glossary.md`
- **Why it matters:** 后续拆分 `MoleculeEntityValidator` 与 `MoleculePropertyFilterer` 时，过渡期仍需能呈现 step-level overview，但目标事实来源应迁移到 component-authored facts，同时让 component responsibility 更清楚。
- **Decision status:** accepted
- **Implementation maturity:** 已实施（当前 DTI 范围）
- **Implementation anchors:** [`validate_entities_step.py`](../../src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py), [`entity_validation.py`](../../src/helixpipe/data_processing/services/components/entity_validation.py), [`molecule_property_filterer.py`](../../src/helixpipe/data_processing/services/components/molecule_property_filtering/molecule_property_filterer.py), [`test_entity_validator.py`](../../tests/data_processing/services/test_entity_validator.py)

### D12. Molecule filtering 应收敛为完整 component/action

- **Decision:** molecule filtering 的目标结构是：component 内部构造 source-aware criteria / policy，调用机械 evaluator capability，再生成 component audit。Capability 不理解 `FilteringConfig` 或业务语义。
- **Owned by:** `docs/adr/016-policy-computation-and-auditable-action-ownership.md`, `docs/glossary.md`
- **Why it matters:** 让 drop reason 能追溯到具体条件、有效阈值和 source policy，同时维持 capability / component 的边界。
- **Decision status:** accepted
- **Implementation maturity:** 已实施（当前 DTI 范围）
- **Implementation anchors:** [`molecule_property_filterer.py`](../../src/helixpipe/data_processing/services/components/molecule_property_filtering/molecule_property_filterer.py), [`molecule_property_filterer_policy.py`](../../src/helixpipe/data_processing/services/components/molecule_property_filtering/molecule_property_filterer_policy.py), [`criteria_evaluator.py`](../../src/helixpipe/data_processing/services/capabilities/criteria_evaluator.py), [`test_entity_validator.py`](../../tests/data_processing/services/test_entity_validator.py)

### D13. 异构图学习是 HelixPipe 的长期范式锚点

- **Decision:** HelixPipe 的长期价值不依赖某个具体 GNN 架构，而依赖更基础的范式：异构关系结构作为机器学习实验对象、证据组织方式和计算资源。只要模型真实利用图结构，无论是 message passing GNN、Graph Transformer、GraphRAG、多模态 graph foundation model 还是 foundation model + graph adapter，都仍然需要可审计的 split、leakage、edge role、provenance、entity / relation eligibility 和 task view legality。
- **Owned by:** `docs/research_positioning.md`, `docs/adr/015-data-centric-graph-view-semantics.md`
- **Why it matters:** 防止 HelixPipe 被误解为普通包装工具或短期 GNN 训练框架；graph view / audit / diagnostics 的指标来自关系型学习的结构性约束，因此具有长期有效性。
- **Decision status:** accepted
- **Implementation maturity:** 不单独落地（长期范式定位）

### D14. `AuditFact` 使用 context + selector-shaped subject + component-local event

- **Decision:** `AuditFact` 使用 `context + subject_selector + event + metadata`；subject 直接复用 `EntitySelector | RelationSelector`，不另建 wrapper。Selector 使用生物学或数据原生身份，event code 默认保持 component-local。
- **Owned by:** `docs/glossary.md`, `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`, `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- **Why it matters:** 避免另起 `AuditSubject` / 全局 event ontology，也避免把细粒度语义继续塞进 summary metadata 或旧 `DropEvent`；AuditQuery API 的自由度应来自 context selector、subject selector、event selector 和 projection。
- **Decision status:** accepted
- **Implementation maturity:** 已实施（Fact 数据契约）；跨 Component 覆盖仍见 D06
- **Implementation anchors:** [`audit.py`](../../src/helixpipe/diagnostics/audit.py), [`selectors.py`](../../src/helixpipe/domain/selectors.py), [`test_audit.py`](../../tests/diagnostics/test_audit.py)

### D15. HelixPipe 是 programmable graph experiment compiler + observability plane

- **Decision:** HelixPipe 是面向科研关系数据的可编程图实验编译器与科学可观测平面；DTI 是 reference workload，不是终局边界。
- **Owned by:** `docs/adr/017-programmable-graph-experiment-compiler.md`, `docs/research_positioning.md`, `docs/adr/015-data-centric-graph-view-semantics.md`
- **Why it matters:** 这个定位区分 HelixPipe 与 TDC、OpenBioLink、DGL / PyG 和普通 DTI / KG 模型仓库；DTI 是 reference workload，不是终局边界。后续扩展应围绕 core waist 与 extension surface 收敛，而不是把资源、模型或展示形态硬编码进 core。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；compilation 与 diagnostics Pipelines 已存在，类型化实验编译、Computation identity 与可移植 backend 尚未形成运行时契约
- **Implementation anchors:** [`compilation/`](../../src/helixpipe/pipelines/compilation/), [`diagnostics_pipeline.py`](../../src/helixpipe/pipelines/diagnostics/diagnostics_pipeline.py), [`test_diagnostics_core.py`](../../tests/diagnostics/test_diagnostics_core.py)

### D16. 研究子图通过候选、增强感知检查与选择后冻结

- **Decision:** PhysicalGraph 产生多个封闭候选研究子图；候选经结构与增强条件检查、用户或 policy 选择后冻结。所有 folds 共享该 FrozenResearchGraph；task-independent augmentation layers 随其保存，由 bound `LayerMode` 决定读取，不建立独立 Augmentation Pipeline。
- **Owned by:** `docs/adr/018-research-subgraph-candidates-and-freeze.md`, `docs/adr/022-frozen-research-graph-augmentation-branches.md`, `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`
- **Why it matters:** 让规模控制、增强实验条件、用户选择和科研结论范围保持可解释，同时保证无增强 / 有增强实验共享同一基础研究子图。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；candidate / freeze / augmentation layer contract 延后

### D17. AuditQuery 与 GraphView 共享查询机械能力但不共享领域对象

- **Decision:** `AuditQuery` 查询 biology-aware record facts，可以按具体 identity 下钻；`GraphView` 只表示 identity-neutral、端点闭合的完整图统计总体。二者共享 Selector / query 编译和 backend mechanics，但不共享领域对象名、合法 identity policy 或 Scope Transition 语义。
- **Owned by:** `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`, `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- **Why it matters:** 保留统一后端查询能力，同时避免把碎片化 AuditFact query 与完整图总体误建模为同一种 View。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；共享 query mechanics 与两个领域 API 均延后

### D18. 新增抽象必须保存实验语义，而不是重做机械能力

- **Decision:** 每个进入 HelixPipe core 的新增抽象都必须说明它保存了哪一种实验语义。通用图算法、集合运算、查询执行、储存、绘图和训练运行时应优先复用成熟工具；薄 adapter 或编译边界只有在绑定 HelixPipe 的身份、类型、范围、LayerMode、来源、验证或重放契约时才构成必要抽象。
- **Owned by:** `docs/architecture/design_principles.md`, `docs/adr/017-programmable-graph-experiment-compiler.md`, `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- **Why it matters:** 防止 core 扩张为通用图算法或数据库框架，同时保留真正承载实验语义的 View、diagnostics、adapter 和 projection 边界。
- **Decision status:** accepted
- **Implementation maturity:** 不单独落地（跨实现设计门禁）

### D19. MetricFormula 保持图根植抽象计算，FormulaDescription 独立承载人类说明

- **Decision:** MetricFormula 是与具体 Data binding 解耦、可独立识别和注册的图根植统计图算法定义；它声明唯一形式 GraphView receiver，只认识不带具体 ontology 角色的 graph-aware 基础结构、参数与有序返回签名。缩小图算法可读 entity / relation universe 的条件先由 GraphScopeDefinition 或其他 graph-valued preparation expression 形成 input View；Formula 可以用固定 graph-formal attribute axis 的有类型不透明绑定值推导评价主体或其他非图值数学局部，但不得据此隐藏 graph scope 变化。实际 GraphViewComputationID 由 MetricComputation application 绑定；Formula 不消费上游 MetricResult 作为普通 value input，也不调用 Formula。FormulaDescription 提供开放说明；二者共同组成 RegisteredFormula，但只有 Formula 进入计算 identity。MetricDefinition 与 FormulaComputation 都不需要。
- **Owned by:** `docs/adr/033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md`, `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`, `docs/adr/028-metric-formula-registration-and-runtime-binding.md`, `docs/adr/029-metric-pack-and-domain-scoped-computation-composition.md`
- **Why it matters:** 同一纯图算法可以跨 graph worlds 和使用语境复用，同时把“改变计算 universe”与“在完整 universe 中选择评价主体”区分为不同统计语义，让图范围、数学计算、人类说明与结果读取各自拥有清楚责任。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；MetricFormula / RegisteredFormula API 与实现延后

### D20. MetricComputation 绑定输入 View 并作为 Pack 内统计复用单元

- **Decision:** 普通 MetricComputation 把唯一 input GraphViewComputationID、参数、Context 与行为条件绑定到规范 MetricFormula；Pack 负责先形成 Formula 所需的图值输入，Metric 不认识 Pack root 或 Factory 来源。一个静态声明的 partition-mapped application 也可以把上游 MetricComputation 的 typed Partition return coordinate 作为动态评价轴，整体形成一个 Metric computation 和 keyed MetricResult；实际 groups 不形成独立 Computations。Formula 按预声明顺序返回一个主要输出，MetricResult 保存或引用丰富 evidence 并保留 Graph Anchor。MetricComputationID 用于 Pack 内依赖、失效、复用和下钻；Pack 外部依赖 DiagnosticPackComputationID。
- **Owned by:** `docs/adr/034-result-rooted-replay-and-partition-mapped-formula-application.md`, `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`, `docs/adr/028-metric-formula-registration-and-runtime-binding.md`, `docs/adr/029-metric-pack-and-domain-scoped-computation-composition.md`, `docs/glossary.md`
- **Why it matters:** 默认摘要不会裁剪基底证据，多个 Packs 又能复用相同 bound Metric；用户可以沿表达谱系精确回到输入图，而不把 Result 或内部物化提升为第二套依赖。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；MetricComputation、Graph Anchor 与结果存储契约延后

### D21. 派生图对象采用后端无关的 Computation 身份

- **Decision:** 派生图对象由 producer Computation 取得科研身份；下游只依赖 producer ComputationID 或 non-executing ComputationHubID。Result、backend handle 和 payload checksum 不形成第二套依赖身份；FoldPlan 只是 keyed parallel hub。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 避免 View 与 FoldPlan 循环依赖、结果身份与载荷 checksum 双轨，以及为每个派生图重复读取和散列数据；同时保持 SQL 下推、lazy execution、不同等价后端和物理储存形式可以独立演化。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；Computation identity 与 dependency API 延后

### D22. HelixPipe 保证 declared-input reproducibility，不接管源数据治理

- **Decision:** 只有没有框架内 producer 的 SourceSnapshot 按内容建立根身份；后续派生产物都由 producer Computation 寻址。源数据治理和跨来源科研等价判断属于用户责任，偶然相同的 payload 不合并 Computation 身份。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 防止 HelixPipe 扩张为源数据资产管理或自动科研等价判定系统，同时避免为 IdentitySpace、GraphUniverse 或 AuditLedger 重新扫描派生内容建立第二套身份。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；SourceSnapshot 与 Result record schema 延后

### D23. ComputationHub 显式区分并行组合与 owner 内有序因果关系

- **Decision:** `ParallelComputationHub` 以稳定 keyed mapping 组合独立 children，顺序不进入身份；`SequentialComputationHub` 记录一个根级组合内部真正需要组织的有序因果 children，顺序进入身份。Pipeline Hub 组织 ComponentComputations，DiagnosticPack Hub 只组织正式 Metric evidence；GraphViewComputations 通过普通 producer dependencies 存在。Hub 不执行、无 Result，不保存类型化表达树或人类语义。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`, `docs/adr/029-metric-pack-and-domain-scoped-computation-composition.md`, `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`
- **Why it matters:** 表达树保存作者完整推导，DAG 保存计算依赖，Hub 只压缩正式 grouping；把 View、Factory 或说明塞进 Hub 会重新混淆依赖、内容与呈现。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；Hub 类型、身份与 API 延后

### D24. Audit 随 component result bundle 产生并复用

- **Decision:** 单条 `AuditFact` 不建立独立内容身份；Component 联合产生 data、audit segment、provenance 与必要统计，复用和失效以 Component / Pipeline ResultBundle 为单位。增量重跑只有在能证明与完整重放等价时才成立。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`, `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
- **Why it matters:** 只有与可整体跳过执行边界一致、且能在执行前由已声明依赖算出 key 的块状复用才能减少计算。单条 fact 必须产生后才能比较内容，至多节省少量存储，还会错误合并来自不同 input / plan context 的行为证据；component result bundle 则可在执行前复用相同前缀、传递失效变化后缀。Audit 又不能独立逆向重建 normalize、resolve 或 aggregate 后的数据，因此必须与业务输出和 provenance 原子命中、失效和恢复。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；部分 Component / Step results 已联合携带 data 与 facts，基于 Computation identity 的 bundle 复用、失效和增量执行延后
- **Implementation anchors:** [`entity_validation.py`](../../src/helixpipe/data_processing/services/components/entity_validation.py), [`validate_entities_step.py`](../../src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py), [`test_entity_validator.py`](../../tests/data_processing/services/test_entity_validator.py)

### D25. Computation 统一拆分为 Data、Action、thin Context 与行为条件

- **Decision:** 每个确定性 Computation 在执行前绑定 Data、完整 Action / Policy、thin Context / Hub 和全部行为条件。Component 可以改变数据并产生 Audit；View 与 Metric 只读，终止于观察时组成 Diagnostics，被 Component 消费时提供 policy evidence。
- **Owned by:** `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 这把反复使用的 policy-execution 分离与依赖拆解合并为一套贯穿前后两层的方法，使 Component 和 View 共享相同身份与重放逻辑，同时仍保持前者可能写数据、后者只读的责任差异；thin Composition 也避免把科研身份绑定到临时物理结果、展示顺序或后端实现。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；统一 Computation schema、Hub 与 identity API 延后

### D26. Pipeline 是 checkpoint 封装边界，Step 只是递归编排器

- **Decision:** Component 是原子 Computation；Step 只递归编排，不拥有稳定 ResultBundle 或复现身份；Pipeline 产生自洽产物并形成完整逻辑 checkpoint。所有 folds 共享 FrozenResearchGraph，同一个 per-fold PipelineDefinition 生成独立 PipelineComputations，FoldPlan 只负责并行组织。
- **Owned by:** `docs/adr/012-component-step-pipeline-boundaries.md`, `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- **Why it matters:** 该边界让依赖封装、复现粒度、checkpoint 和图产物阶段保持一致；Step 可以按复杂度任意嵌套而不会仅因重命名或重分组使科研身份失效，Pipeline 则向下游隐藏内部上下文，同时保留可查询的 Computation ancestry。逻辑 checkpoint 可以采用 base + delta 的物理形式，不要求重复复制全量数据。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；当前 compilation Pipelines 与 Step results 已按职责分层，正式 Pipeline result / Computation identity / checkpoint contract 延后
- **Implementation anchors:** [`physical_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/physical_graph/pipeline.py), [`validate_entities_step.py`](../../src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py), [`task_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/task_graph/pipeline.py), [`test_main_pipeline.py`](../../tests/pipelines/test_main_pipeline.py)

### D27. 数据世界派生、范围转变与 augmentation sibling fork 分层

- **Decision:** Data World Derivation 由 data-affecting Action / Policy 形成、改变或派生具体数据内容；GraphWorldEnvelope 联合 population 与 relation-layer 条件，表示具体 View 的最大可读 graph world。Scope Transition 只在共享同一规范 Envelope 的 Views 之间表达既有有效 canonical members 的 `preserving` 或 `narrowing`；切换 Envelope 条件形成 sibling graph world，不是 scope widening / narrowing。Query transition 只读；只有 owning Component / Pipeline 正式采纳 ScopeState 才建立 Committed transition。Negative samples、roles 与 task projection 不属于 scope，正常范围选择不写成 drop AuditFact。
- **Owned by:** `docs/architecture/design_principles.md`, `docs/glossary.md`, `docs/adr/022-frozen-research-graph-augmentation-branches.md`, `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`, `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`, `docs/adr/027-ligand-context-committed-scope-and-paired-graph-worlds.md`, `docs/adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md`
- **Why it matters:** 这把数据内容的派生、最大可读图世界、同一世界内 membership 的保持/收紧、task projection 和 lineage 分叉拆成不同关系；既避免把 augmentation 开关误写成 View scope 变化，也保留 compile-time invalidity 与正常研究范围选择的区别。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；GraphWorldEnvelope、Scope Transition 与 lineage result schema 延后

### D28. LayerMode、命名任务集合与 committed model-input graph 分层

- **Decision:** `LayerMode` 是 GraphWorldEnvelope 的 relation-layer axis，解析为 base relations 加选定 task-independent augmentation relation layers；GraphScopeDefinition 保持 mode-independent，并在 bound Envelope 内形成闭合图总体。Per-fold Pipeline 以共同 assignment 和命名 EntitySet / RelationSet results 表达 train / validation / test roles 与 targets，negative samples 由显式 producer Computation 生成。Owning Pipeline 固定 committed model-input graph 后建立同 Envelope 内的 Committed Scope Transition，并必须在 model / exporter 消费前完成适用 graph-aware diagnostics；Diagnostics 内部的 Query Scope Transitions 不递归触发该义务。身份完全相同时可以复用 MetricResult，不适用项必须记录 skip reason。Exporter 不重新决定 split、role、Envelope、scope 或 masking。
- **Owned by:** `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`, `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`, `docs/adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md`, `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`
- **Why it matters:** 避免一个模糊 visibility 对象同时承担 layer permission、查询选择、task role 和模型范围，也防止 exporter 在 diagnostics 之后暗中改变实际训练图。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；fold-scoped train / test stores、negative labels 与模型图构建已有实现，LayerMode、Envelope、命名结果、Committed Scope Transition 与前置 diagnostics contract 延后
- **Implementation anchors:** [`split_records_step.py`](../../src/helixpipe/pipelines/compilation/task_graph/split_records_step.py), [`task_graph/pipeline.py`](../../src/helixpipe/pipelines/compilation/task_graph/pipeline.py), [`label_generator.py`](../../src/helixpipe/data_processing/services/label_generator.py), [`test_main_pipeline.py`](../../tests/pipelines/test_main_pipeline.py)

### D29. Ligand-context 与 augmentation 形成配对正交图世界

- **Decision:** 同一次 DTI + ligand compilation 只形成一个权威 PhysicalGraph；其后以 `DTI-only | ligand-context` population condition 与 `base | augmented` relation-layer condition 形成 2×2 sibling GraphWorldEnvelopes。DTI-only 最大总体排除 ligand-only entities 与失去端点闭合的 relations，同时保留 dual-role drug entities；augmentation relations 由上游计算，Envelope 只决定最大读取许可。四个条件共享核心 DTI population、target assignment 与预先绑定且不可回写的比较 Policy。纯 DTI 从头 compilation 是 DTI-only Envelope 的跨编译语义等价 control，允许非行为性的额外 provenance，但核心 entities / relations 必须一一对应。
- **Owned by:** `docs/adr/027-ligand-context-committed-scope-and-paired-graph-worlds.md`, `docs/adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md`, `docs/glossary.md`, `docs/notes/design/graph_diagnostics.md`
- **Why it matters:** 让 ligand context 与 augmentation 的主效应及交互在共同 compilation、对称的最大可读图世界、明确配对坐标和可验证等价 evidence 上解释，同时避免把实验条件切换误写成 Scope Transition 或第二份 PhysicalGraph truth。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；2x2 Envelope policy、paired execution 与 comparison API 延后

### D30. DiagnosticPack 是公共 checkpoint，Metric 是内部有效统计与复用单位

- **Decision:** Metric 是产生独立有效统计证据的最小语义单位，MetricFormula 是其内部图算法 Action；每个具体 DiagnosticPackComputation 绑定唯一 root GraphViewComputation，并以正式 Metric / Hub evidence 结构形成公共 checkpoint。Pack 的完整 typed ancestry 可以包含 Metric -> GraphView -> Metric；中间 GraphViewComputations 通过普通 dependencies 存在，不成为 Hub children。Pack 内 MetricComputationIDs 可跨 Packs 复用，evidence 通过 MetricComputationID 与 Formula return position 下钻并保留 Graph Anchor。
- **Owned by:** `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`, `docs/adr/029-metric-pack-and-domain-scoped-computation-composition.md`, `docs/adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md`, `docs/glossary.md`
- **Why it matters:** 这同时保留 Metric 的细粒度计算复用、图值链和 Pack 的完整实验上下文，避免裸 Metric、ResultRef、重复 universe 或 Hub 中间步骤形成第二套身份。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；DiagnosticPack / MetricComputation identity、projection 与 storage API 延后

### D31. Comparison 是双 Pack 元 Projection，可计算 Delta 延后

- **Decision:** Pack Projection 读取已有 Metric evidence，并可调用注册的 Result Algebra 做标准、有类型的容器读取；它不产生新图算法、科研分母或 MetricResult。`ComparisonProjection` 在明确 experiment comparison coordinate 上并列两个 Pack results。默认配对要求两侧使用相同 MetricFormulaID、相同参数且候选关系唯一；Comparison 不自动 subject alignment，两侧下钻保持独立。返回类型不足以决定科研差异运算，可计算 Comparison / Delta 等待用户显式声明主体对应、运算、missing policy 与 evidence 粒度。
- **Owned by:** `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`, `docs/adr/030-pack-projection-and-comparison-boundary.md`, `docs/adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md`, `docs/glossary.md`
- **Why it matters:** 同一个 Mapping、Set 或 Partition 可以对应多种合理比较；框架宁可严格少配对，也不把未声明的科研假设隐藏进 renderer。研究者仍能立即并列检查不同 modes 的同一指标，未来又保留显式扩展可计算 Delta 的空间。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；Pack Projection、Comparison pairing 与 calculable Delta API 延后

### D32. GraphWorldEnvelope 固定最大视野，GraphScopeDefinition 正向选择

- **Decision:** GraphWorldEnvelope 联合 population 与 relation-layer 条件，固定具体 View 的最大可读 graph world；不同 Envelope 条件是 siblings，Scope Transition 只在同 Envelope Views 之间成立。GraphScopeDefinition 在 Envelope 或输入 View 内用正向 entity / relation clauses 与 endpoint closure 描述当前可见图范围。具体 Pack 先绑定唯一 root GraphView；其冻结 allowed-content contract 决定第一版 Factory 的静态枚举空间。Factory 在运行前展开后消失，不枚举 Envelope，也不是 Computation、Hub child、Metric 位置或 Comparison identity；present content 只提供实际证据与处置。
- **Owned by:** `docs/adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md`, `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`, `docs/glossary.md`
- **Why it matters:** 这把“最多允许看见什么”“本次声明看什么”“运行后实际看见什么”分开，同时避免 Factory、Hub 历史、空 payload 和呈现位置形成第二套 Pack 身份。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；GraphWorldEnvelope、GraphScopeDefinition、Factory 与 plan API 延后

### D33. 类型化实验表达树保存作者推导，Computation DAG 只提升正式复用节点

- **Decision:** 所有 preset、Factory 与静态 policy 在运行前展开为不可变 Typed Expression Tree；实验树保留作者逐步推导，单个节点内部表达式可以规范化，bound Computation DAG 只提升足够大、可依赖、可复用或可恢复的节点。GraphViewExpression 表示任何返回合法 GraphView 的表达式；GraphViewComputation 不再只来自 GraphScopeDefinition。所有 MetricResults 都保留 Graph Anchor，并通过回溯表达树、再沿 DAG 和局部表达式前向重放精确恢复图值，不能从 Set / Partition payload 猜测子图。当前不新增 ExperimentComputation。
- **Owned by:** `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`, `docs/glossary.md`, `docs/architecture/awareness_model.md`
- **Why it matters:** 作者说明、静态编译、计算身份、自动共享、Metric -> View -> Metric 依赖与结果下钻终于使用同一条可追溯链，同时避免把每个内部 operator、Hub 或 Result 提升成科研身份。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；typed expression IR、promotion、replay 与 compiler API 延后

### D34. Result-rooted replay 统一图上下文恢复，Partition mapping 保持静态 topology

- **Decision:** 任意 MetricResult leaf 通过 Graph Anchor 恢复唯一最近 graph-valued ancestor，再以 evidence-indexed select 和显式 context select 查询直接主体与图上下文；不得从 payload 猜图或默认越过最近图节点。Application 层可以把 typed Partition return coordinate 声明为动态 axis，将一个 Formula 应用于每个运行时 group；该 mapped application 整体形成一个 Metric computation 和一个动态 keyed MetricResult，per-group graph expressions / executions 只保留为内部节点或 shards。Factory、Pack Hub 和 Computation DAG topology 仍在运行前冻结；作者不声明 promotion，静态图值跨越正式 Action 边界时由编译器自动提升。
- **Owned by:** `docs/adr/034-result-rooted-replay-and-partition-mapped-formula-application.md`, `docs/adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md`, `docs/glossary.md`, `docs/architecture/awareness_model.md`
- **Why it matters:** 同一个 Formula 可以覆盖运行后才出现的 Partition groups，而不创建 wrapper Formula、动态 Factory、per-group Computation identities 或 payload-to-Graph 捷径；下钻、动态 fan-out 和自动 promotion 继续沿同一冻结表达与 producer ancestry 精确重放。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；result-rooted replay、mapped application、dynamic coordinate 与 staged backend API 延后

### D35. Processor 与 Exporter 共享规范结果词汇，不建立第二套导出 schema

- **Decision:** HelixPipe 整体是受控 semantic core：Processor 把外部来源映射为 canonical facts，
  内部 Pipelines 形成具有正式 producer、类型和实验角色的 committed results，Exporter 作者再以
  同一套规范结果词汇声明 requirements 并投影为模型原生表示。领域术语由 Ontology Registry
  锚定，Experiment / Computation contracts 补足结果角色；当前 artifact reader 只是 legacy
  materialization adapter。
- **Owned by:** `docs/adr/035-canonical-result-vocabulary-and-processor-exporter-flow.md`,
  `docs/architecture/awareness_model.md`, `docs/glossary.md`
- **Why it matters:** 避免 exporter-local reader / schema 成为第二个事实来源，让模型 writers 依赖
  可验证的 HelixPipe 语义而非物理目录，同时保留未来 ontology + typed template 生成 requirements
  的路径。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；Processor -> canonical interaction 入口已存在，共享 typed result vocabulary、Ontology Registry binding 与 Exporter result-access API 延后
- **Implementation anchors:** [`base_processor.py`](../../src/helixpipe/data_processing/datasets/base_processor.py), [`data_loader_strategy.py`](../../src/helixpipe/data_loader_strategy.py), [`data_structure.py`](../../src/helixpipe/configs/data_structure.py), [`test_data_loader_strategy.py`](../../tests/test_data_loader_strategy.py)

### D36. Provided Contract 必须满足 Writer Requirement，v1 只执行封闭机械 Projection

- **Decision:** Reader mapping / Result access 基于证据形成 Provided Contract，Writer 以 Required
  Contract 声明所需规范结果与形式关系，并以 Projection Contract 声明目标布局。Core 只有在
  `Provided ⊨ Required` 后才执行框架已知的封闭机械操作并验证输出；contract checking 不拥有
  scope、split、sampling、label 或 leakage 决策。
- **Owned by:** `docs/adr/036-provided-required-contract-satisfaction-and-closed-export-projection.md`,
  `docs/architecture/awareness_model.md`, `docs/glossary.md`
- **Why it matters:** 把历史文件恢复、模型输入要求和目标格式投影变成可解释的形式检查，同时避免
  Reader / Writer 重复硬编码约束或用任意转换函数绕过 HelixPipe 上游语义。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；Provided / Required / Projection term model、IR、solver、primitive catalog 与 API 延后

### D37. Exporter 只消费框架声明的公共结果坐标，导出本身形成正式 Computation

- **Decision:** Producer 结果契约预先声明可供下游消费的公共结果坐标；作者 tag 只能解析到这些
  规范坐标，不能把任意内部表达式节点变成外部依赖。一次 Export Computation 以单一 root
  PipelineComputationID 与公共 result / expression coordinates 为 Data；坐标只选择 Result 读取面，
  不形成独立 dependency node。规范化 Required /
  Projection Contracts 为 Action，并只加入真正影响 acceptance 或输出的 core conditions。Result、
  run、checksum、storage path 与等价 materialization 不形成第二套身份。
- **Owned by:** `docs/adr/037-framework-declared-result-coordinate-and-export-computation-identity.md`,
  `docs/glossary.md`
- **Why it matters:** 让一次导出能够唯一定位、重放和审计，同时阻止 Writer 依赖内部表达式路径、
  物理文件布局或名义版本，并保留缓存恢复、等价 backend 与重新物化能力。
- **Decision status:** accepted
- **Implementation maturity:** 概念性；公共 result coordinate、Export Computation、registry、cache、checkpoint 与 backend API 延后

### D38. Canonical relation intake 由明确的 identity、store 与 selector owners 承担

- **Decision:** Processor 把 source records 翻译为 canonical interaction columns；`IDMapper` 管理候选
  实体元信息与 finalized canonical identity，`InteractionStore` 保存并规范化当前共享关系记录，
  `SelectorExecutor` 只在 canonical source / target 角色上执行结构化查询。查询层不通过反向匹配
  补偿非规范化输入；source record 到 `ResolvedEdge` 的合法方向、EdgeType 与 score policy 继续由
  `EdgeOntology` / `EdgeResolver` 责任拥有。
- **Owned by:** `docs/adr/004-refactor-data-model.md`,
  `docs/adr/006-refactor-pipeline-to-entity-centric-with-idmapper.md`,
  `docs/adr/007-selector-based-strategy.md`,
  `docs/adr/008-refactor-interaction-managing-with-InteractionStore.md`,
  `docs/adr/009-add-selector-executor.md`, `docs/adr/011-strict-type-system-and-node-ontology.md`,
  `docs/glossary.md`, `docs/project_structure.md`
- **Why it matters:** 未来 fork 者能够区分已经存在的 canonical intake Core Objects 与仍待迁移的
  `RelationRecord -> ResolvedEdge` 边界，不会重新引入匿名 DataFrame、双向 selector 补偿或由查询层
  猜测关系方向。
- **Decision status:** accepted
- **Implementation maturity:** 部分实现；canonical schema、IDMapper、InteractionStore 与单向 SelectorExecutor 已实施，stable RecordID 与独立 EdgeResolver 仍在迁移
- **Implementation anchors:** [`data_structure.py`](../../src/helixpipe/configs/data_structure.py), [`id_mapper.py`](../../src/helixpipe/data_processing/services/id_mapper.py), [`interaction_store.py`](../../src/helixpipe/data_processing/services/interaction_store.py), [`selector_executor.py`](../../src/helixpipe/data_processing/services/selector_executor.py), [`test_id_mapper.py`](../../tests/data_processing/services/test_id_mapper.py), [`test_interaction_store.py`](../../tests/data_processing/services/test_interaction_store.py), [`test_selector_executor.py`](../../tests/data_processing/services/test_selector_executor.py)

## Maintenance Rule

当新的设计讨论稳定为可执行边界时，未来 agent 应执行以下动作：

1. 把当前完整语义写入对应的 owning living doc；只有代码放置规则变化时才更新
   [`docs/project_structure.md`](../project_structure.md)。若改变已接受 ADR 的答案，按
   [`docs/adr/README.md`](../adr/README.md) 新增 ADR，
   并只在旧 ADR 顶部记录取代关系。
2. 如果它影响当前执行路线，把迁移状态写入 [`docs/current_focus.md`](../current_focus.md)。
3. 如果它只影响当前 diff 审查，在当前任务或 PR 的临时 checklist 中维护，不写入 living docs。
4. 在本文件追加一条短索引，指向真正拥有完整解释的文档。
5. 实现进入或退出当前仓库时，依据代码、测试、`current_focus` 与
   [`implementation_gaps.md`](../implementation_gaps.md) 更新 `Implementation maturity` 和最小
   anchors；不得从代码存在反推 `Decision status`，也不在本文件复制实现 gap 的完整说明。
