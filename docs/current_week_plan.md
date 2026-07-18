# HelixPipe 当前执行计划

> 更新时间：2026-07-18。图诊断设计开始从已稳定的 View / Metric / Computation 架构转向
> experiment-aware 科研问题与指标地图。

## 2026-07-18 图诊断科研指标地图

新增 `docs/notes/design/graph_diagnostics.md`，把当前诊断能力组织为两层：底层是规模与
组成、连通与碎片化、度数与连接集中、路径 / 邻域 / 结构瓶颈四类可复用 graph-aware 原子指标；
上层是候选选择、augmentation 检查和 fold / 协议验证三类 experiment-aware 诊断。上层选择并
组合相同原子证据，同时绑定明确 QueryView、参考分布、base / augmented sibling 或 per-fold
实验坐标，不建立三套 Metric 系统。

当前优先完成候选选择与内部 augmentation 条件所需的规模、连通、度数、集中、冗余和同坐标
比较；随后设计 fold visibility、cold-start、目标边、negative sampling、leakage 与跨-fold
稳定性。路径瓶颈、结构捷径、同配性及其他模型条件较强的问题保留在长期地图中，进入具体
专题时再核对原论文的任务和模型假设。

后续每个指标专题先固定科研问题、观察对象、证据形状、比较方式和解释边界，再讨论公式、
阈值、API、后端或界面。下一轮从连通与碎片化开始。

原 `graph_view_design_working_notes.md` 已完成退役：已正式化的 View、Metric、Computation、
Hub、Scope 和 Pipeline 结论继续由对应 ADR 与 living docs 拥有；科研图诊断内容进入
`docs/notes/design/graph_diagnostics.md`；仍未正式化的 formula facade、执行路由和结果下钻
线索压缩保存在 `docs/notes/design/metric_execution.md`。Git 历史继续保留旧讨论全文。

## 2026-07-17 Awareness 根模型

新增 `docs/awareness_model.md` 作为当前架构的根解释文档。Biology-aware 保护 source record 到
canonical fact 的事实成立性；experiment-aware 以较窄含义保护实验目的、公平性、严谨性、
可比较性和复现性，二者不构成包含关系。Source -> canonical graph compilation 由 biology-aware
主导；此后 graph-aware 通过 Metric、Diagnostics 和 policy evidence 持续与 experiment-aware
并行出现。每个 post-compile graph world 及 scope、visibility、sampling population、
model-visible subgraph 结果都应暴露 graph-aware 检查入口；sample、split / fold、启发式
negative sampling、model subgraph 和仍控制训练子图的 export 均进入这条持续检查线。
Augmentation 是 base / augmented sibling graph worlds，不建立独立检查阶段，而是让各分支进入
相同的后续检查节奏。横切的 computation-aware 统一为
Definition / Policy -> bound Computation -> Result / materialization，并明确声明式语义与逻辑
依赖先于物理执行成立；lazy execution、缓存和后端替换只是由此得到的机械收益。

随后补齐 awareness 的双向导航：ADR-012～022 在顶部区分 decision-time reasoning 与
retrospective mapping；每条 Design Principle 都记录 governing awareness、原生问题和直接推导；
`awareness_model.md` 反向索引对应 ADR 与原则。`decision_map.md` 仍只保留根模型短入口。

Audit、augmentation、QueryView / Data World Derivation / Scope Relation 的 ADR 正文语义对齐
仍留给后续单独审查；
本轮只增加 awareness 元数据和导航，不借此改写历史决定。

## 2026-07-17 ADR 时间性与所有权恢复

ADR 现在采用“正文基本不可变、后续决定由新 ADR 拥有”的生命周期规则，详见
`docs/adr/README.md`。ADR 编号保持稳定，按正式记录顺序递增；真实决策时间通过形成日期、
补录日期和取代关系表达，不重排既有编号。

ADR-012～018 已恢复各自原始问题、推导与决定，只在顶部列出仍有效部分、失效部分和当前 owner。
当前 Fact / Ledger 审计模型由 ADR-021 正式取代 ADR-013；FrozenResearchGraph 内的
task-independent augmentation layers、augmentation sibling derivation、frozen membership 的
Scope Relation 与 per-fold augmentation ownership 由 ADR-022 正式拥有。
ADR-019、ADR-020 继续
分别拥有统一 View / Metric / action 边界和 Computation identity / Data World Derivation / Hub /
Result / checkpoint。

ADR-017 后来追加的 feature visibility、task recipe、metapath View、候选表式后端和下游
diagnostics targets 已迁入 roadmap。它们仍是经过讨论认可的长期方向，但不是旧定位 ADR 提前
知道的正文，也不是当前 diagnostics MVP 的实现承诺。

## 2026-07-17 独立审查与 ADR-020

新增 ADR-020 正式拥有 Computation identity、ComputationHub、Result / Artifact binding、lazy logical
hashing、Pipeline checkpoint 与块状复用规则。逻辑依赖节点明确为 producer ComputationID 或
non-executing ComputationHubID；FoldPlanID 是 ParallelComputationHubID 的领域化形式。Result、
Artifact、manifest、checkpoint 和 checksum 不形成第二套科研依赖身份。

本轮同时统一：GraphViewDefinition 只保存可复用规则，具体 GraphViewComputation 绑定上游数据
世界；同一 Step 的直接 Components 互不依赖；SplitAssignmentComputation 仅在必须全局求解时
建立；cross-fold diagnostics binder 先展开 FoldPlan，再把 per-fold QueryView ComputationIDs 绑定
给不认识 FoldPlan 的 Metric；repair/prune 必须由 owning Component 消费 MetricComputation 后推进
主干；fold-hidden valid facts 不写成 drop AuditFact；旧 Audit summary/trail/collector 模型只保留
历史说明，当前与 roadmap 均统一为 AuditLedger + component-authored AuditFact + projection。

第二轮独立复审又清理了五个局部残留：执行与物化主体固定为 GraphViewComputation；View 身份
同时包含 Data producer 与 Sequential Context Hub；producer manifest / RepairPlan 不反向保存
后置 Diagnostics；fold visibility 不回写 AuditFact；现行文档不再让 Step 或旧 summary 承担事实
产出。三个非阻塞旧表述也已同步修正。

第三轮复审继续清理三个正式文档残留：当前架构只执行绑定具体数据世界的
GraphViewComputation，而不直接执行 Definition；DiagnosticsSnapshot / report manifest / run
index 单向引用 producer 与 MetricResults，producer manifest 不回写后置诊断；MetricDefinition
只声明所需 View rules，而 MetricComputation 的依赖固定为已绑定 QueryView ComputationIDs。
完整当前规则由 ADR-019、ADR-020 拥有；ADR-018 已恢复为带取代说明的历史决定。

下一步只剩最终 diff 审查和 docs checkpoint 提交；最终 class/API/schema、delta run、backend 与
diagnostics 指标仍按 ADR / working notes 明确延后。

> 更新时间：2026-07-16。以下 ComputationHub、Pipeline / fold 与 augmentation visibility 结论
> 覆盖 2026-07-15 小节中旧的 `GraphComposition + augmentation_overlays` 表述。

## 2026-07-16 依赖 hub、Pipeline 与 fold 主干 checkpoint

当前已把此前暂称 Plan / Composition 的 thin 依赖对象收敛为一个 ComputationHub 对象族，但必须
保留两种关系：ParallelComputationHub 用稳定 keyed mapping 组织互不依赖、合并兼容的 children，
成员顺序不进入身份；SequentialComputationHub 记录有因果先后的主干推进，顺序进入身份。Hub 不
执行、不物化数据、没有 ResultBundle。旧 `GraphComposition` / `CompilationComposition` 是时序
hub 角色的工作名称，最终 class / API 仍延后。

PipelineDefinition 把任意 Step 嵌套规范化为 Component / Hub DAG；Step 名称、嵌套和展示顺序不
进入身份。PipelineComputation 由完整内部 DAG 确定，不再重复散列 final semantic composition。
一个 Pipeline 产生一个主要自洽 artifact，Audit、provenance、manifest 和 storage bindings 是
PipelineResult 的读取面，不是下游依赖节点。

图实验主干现收敛为：

```text
PhysicalGraph Pipeline
  -> FrozenResearchGraph Pipeline
      -> FoldTaskGraph PipelineComputation[fold_key]
```

sample / select / freeze 在 split 之前完成，所有 folds 共享同一个 FrozenResearchGraph。同一个
FoldTaskGraphPipelineDefinition 按 fold_key 产生多个可独立 checkpoint / 恢复的 computations；
FoldPlan 只是 `{fold_key: PipelineComputationID}` parallel hub，不是 Pipeline、Result 或 child 的
依赖。跨 fold diagnostics binder 先把 FoldPlan 展开为明确的 per-fold QueryView ComputationIDs，
再绑定给不认识 FoldPlan 的 Metric；当前汇总最终停在观察结果，因此属于 Diagnostics workflow。

研究子图选择必须看见 task-independent augmentation 条件，因此对应 layers 随
FrozenResearchGraph 的自洽产物保存。base-visible / augmented-visible 是同源 sibling branches，
由 GraphViewDefinition 控制，不要求独立的通用 Augmentation Pipeline；fold-specific 或 leakage-
constrained augmentation 留在 per-fold Pipeline 内作为 task-local delta。

GraphViewDefinition 始终产生只读 QueryView，不更新主干。Metric 是只读计算机械能力；只有以
QueryView / Metric 为主体并最终停在观察结果的组合才是 Diagnostics。MetricComputation 可以成为
Component 的 policy evidence，但只有完整 ComponentComputation 能产生 Data World Derivation 并
推进 sequential hub。Scope Relation 只比较同一 FrozenResearchGraph 的 frozen membership，
可以 preserve 或 narrow；QueryView 临时过滤不构成 Scope Narrowing。Augmentation 通过 sibling
fork 在 augmented lineage 派生 layer / delta，freeze 后的 base / augmented QueryViews 只改变
visibility。以上都是语义关系，不新增同名通用 action / class / ID。

Audit、research-scope selection 与 fold visibility 必须分层：编译中被排除的 record 进入 Audit，
且从未成为 PhysicalGraph fact；未选研究子图的 valid physical facts 仍可被其他研究选择；fold 中
隐藏的 frozen facts 仍是共同研究事实。后两者不写成 drop AuditFact，其依据保存在 result manifest、
provenance 或 diagnostics。

下一步是在提交本轮 docs checkpoint 前做一次术语一致性检查；实现接口、最终 class 名和具体图
diagnostics 问题仍未开启。

> 更新时间：2026-07-15。本文保留 2026-07-02 执行计划的历史细节；下面新增的架构覆盖说明
> 是当前优先级。旧内容仅在不与覆盖说明和 ADR-019～ADR-022 冲突时继续有效。

## 2026-07-15 源输入与逻辑 artifact 身份更新

当前已确定：HelixPipe 保证对用户明确交付输入的 deterministic compilation、Audit 和 exact
Computation reuse，不负责替用户保存、版本治理或判断不同 source files 是否属于同一科研实验。
只有没有框架内 producer 的 `SourceSnapshotID` 按实际内容建立根身份；之后的 AuditLedger、
IdentitySpace、GraphUniverse、View 和 MetricResult 都通过 producer Computation 取得科研身份。
下游逻辑依赖只引用 producer ComputationID 或 thin ComputationHubID；resolver 通过
`ComputationID -> ResultRecord` 取得 backend
handles、checkpoint 和用户可读结果面。Result 不形成第二套依赖身份；payload checksum 只用于完整性、
确定性检查和可选物理去重。不同 CompilationComputation 即使产生相同 payload，也不能因此
自动合并 Audit、provenance 或实验身份。

Audit 不再建立独立 `AuditFactSetID`。每个 component computation 联合产生 data output、audit
segment、provenance 与必要统计，复用以整个 compilation 或 component result bundle 为单位；
这里的 bundle 是与可整体跳过执行相对应的计算块，不是任意内容分块：单条 fact 只有执行后才能
比较，主要只能节省存储；component key 可在执行前由依赖算出，才能真正跳过计算。因果编排顺序
进入 Computation DAG，物理执行顺序不进入身份。未来可以提供指定 base run 的增量比较运行，
复用相同前缀并重跑变化后缀，但它不是当前主要实现目标；base run 只是执行提示，增量结果必须
与完整重跑语义等价。

图实验主干由 Component Computations 与 SequentialComputationHub 表达；并行 children 由
ParallelComputationHub 表达。此前固定字段的 `GraphComposition` / `CompilationComposition` 已被
ADR-020 的通用 Hub 模型取代。普通 QueryView 与 Metric 保持只读；停在观察结果的组合形成
Diagnostics，被 Component 消费的 Metric 则是 policy evidence。summary 和 export 是结果投影；
checkpoint 只为既有 PipelineComputationID 提供可恢复物理绑定。

当前又把这套图侧方法上提为横切的 computation-aware 依赖意识：每个 Computation 都拆为
Data、完整 Action / Policy、thin Context / ComputationHub 与影响行为的其他条件。编译侧的
Component 是可能改变数据的最小可审计 Computation，以 SourceSnapshot 为 Data、此前的
SequentialComputationHub 为 Context；图侧 View 则绑定上游 producer / Hub，形成只读
Computation。它不是新的 pipeline 阶段，而是统一 policy-execution 分离、身份、失效与重放的
架构方法。SourceSnapshot 改变时默认重算相关 component；跨 snapshot 局部复用留给未来能够
证明与完整重放等价的 delta run。

Step 现收敛为可递归嵌套的内部组合编排器，不提供稳定 ResultBundle 或独立复现边界；不改变真实
依赖的重命名、重分组和嵌套调整不应改变科研身份。Pipeline 则是产生自洽完整产物与逻辑全量
checkpoint 的根级组合 Computation。下一个 Pipeline 只引用上一个 PipelineComputationID，内部
Step / Component DAG 被封装但仍可通过 ComputationRecord 下钻。Component 与 Pipeline 的 Result
都属于执行后储存和读取层，而不是 Computation DAG 的节点。

这一身份主线已经由 ADR-020 正式拥有。ResultBundle、AuditFact context、audit segment、run
envelope 与 SourceSnapshot 多文件 schema 继续延后；当前下一步是完成跨文档一致性审查并提交
docs checkpoint。

## 2026-07-14 图诊断设计 checkpoint

当前工作区为 `/e/zhucj/helixpipe_all/graph-diagnostics-design`，分支为
`codex/graph-diagnostics-design`。本轮仍未进入 diagnostics 实现或具体界面设计。

本轮已经稳定并记录：

- MetricResult 是统一 View API 下的一等可查询结果关系；summary、table、plot-ready data、
  下钻和 dump 是只读 projection，不维护 metric-specific 前后端映射；
- 用户 MetricDefinition 不接触 AuthID / LogicID，框架执行与结果层集中完成 canonical identity
  到用户可读 AuthID 的投影；
- `ContentID`、`ComputationID`、`RunID`、`LogicID`、局部 Key、复合 Ref 和 payload checksum
  承担不同职责，不再使用模糊的单一 `metric_id` / `view_id` / `fold_id` 解释所有身份；
- View 是绑定 GraphUniverse、GraphViewDefinition、semantic config 与必要实现条件的核心
  Computation，不依赖 FoldPlan 或物理执行 / 储存；
- FoldPlan 只组织已经成立的 per-fold PipelineComputation；seed policy 先作为独立 config 成立，
  各 fold seed 由 master seed、fold key、random purpose 和版本化固定规则派生；
- 内容寻址采用单向依赖与直接依赖最小化，并遵守“单次内容锚定，之后传递式逻辑寻址”；派生
  View、FoldPlan 和 Metric 不为建立身份而重新扫描或物化大数据；
- `ComputationID -> ResultRecord` 是结果复用索引；payload checksum 只检查完整性与隐藏的
  非确定性，同一 ComputationID 得到不同结果属于错误。

这是 2026-07-13 checkpoint 当时留下的恢复入口；首次内容锚定、派生对象 lazy logical hashing
与 Result 分层后来已经由 ADR-020 固定，不再是当前待定问题。

## 2026-07-13 架构覆盖说明

本轮从 `split_records` fold-scoped AuditFact 审计出发，确认旧的
`TaskRecordPartitioner -> EvaluableLabelSplitter -> BackgroundLeakageFilter` 链条不应继续
定义未来语义。当前优先级改为：

1. 先审查并固定 ADR-018 的候选研究子图、增强感知检查、用户选择和冻结边界。
2. 再审查并固定 ADR-019 的 GraphViewDefinition、统一只读 View、不可变 FoldPlan、声明式查询与动作写入边界。
3. 完成旧 ADR、glossary、project structure 和 decision map 的一致性修订。
4. 用户审查文档并提交当前 docs checkpoint。
5. 文档确认后，再从 GraphViewDefinition 和 FoldPlan 的最小语义对象开始接口设计。

以下是当时推迟的工作；其中第一项后来已经取消，而不是等待实现：

- ~~`split_records` fold-scoped AuditFact 实现~~：已取消；research-scope selection 与 fold
  visibility 进入 manifest / provenance / Metrics；
- 旧三个 split 对象的代码迁移；
- 完整 View DSL 和后端表结构；
- Processor 的 step/component 化与 source-facing audit。

这次调整不否定 `AuditFact` / `AuditLedger` 主线，而是确认：在 fold 角色、模型可见性和
GraphViewDefinition 最小接口尚未稳定前，不应先给旧 split component 链补事实结构。

---

## 当时上下文（历史快照，已被本文顶部 2026-07-17 状态覆盖）

- 分支：当时为 `audit-view`
- 工作区：当时为 `/e/zhucj/helixpipe_all/audit-view`
- 当前主线：从 entity validation component 化，推进到最小 audit-view API 的需求成型。
- 近期基线：
  - 旧 `AuditTrail` / `AuditStepSummary` / `AuditComponentSummary` / `DropEvent`
    / `AuditCollector` 已从实现主线删除，不再作为敏捷期兼容 API 保留。
  - `AuditLedger` 是当前 run-level fact container；`AuditFact` 是 component-authored
    record-level evidence。
  - `validate_entities` 已切到 facts / metadata 过渡形态。
  - `split_records` 的旧 summary audit 已拆除；当时计划重做 fold-scoped facts，此方向后来取消。
  - molecule filtering 已拆成 policy helper、criteria evaluator、record-level facts 三层。

---

## 当前判断

当前不要把目标写成完整 graph-view diagnostics 产品化。更合适的目标是：

> 用 `validate_entities` 和 `split_records` 两个真实 step，证明 HelixPipe 可以解释
> records 在数据编译过程中为什么被保留、丢弃、遮蔽或警告，并能把 component-level
> facts 投影成 step-level view。

其中 v0 实现优先落在 `validate_entities` / `MoleculePropertyFilterer` 的 facts 闭环；
`split_records` 的旧 summary 路径已清掉。当时计划直接补 fold-scoped facts；后续设计已经确认
research-scope selection 与 fold visibility 不属于 data-change AuditFact，因此该计划取消。

这意味着接下来一周的重点不是铺开更多 pipeline，而是把一个可审计 view 的最小闭环打实：

- `AuditFact` 是目标事实来源；summary API 不再作为实现主线存在。
- step overview 暂时可作为 ledger metadata，但长期应由 facts 之外的 query / projection
  生成。
- warning 是 step 编排 / dispatch / contract 异常，不是常规 drop 通道。
- capability 可以返回机械计算证据，但不掌握业务语义，也不是 audit 基本单元。
- view API 应从真实查询需求中长出来，暂不抽完整 DSL；recipe 也不急于实现，
  先把 facts 和最小 query helper 做实。

---

## 已完成基线

### 1. Task graph split audit 样板

状态：旧 summary 样板已清理；当时计划以 fold-scoped facts 重做，此方向后来取消。

结论：

- `split_records` 的 component / step 结构仍然成立。
- 旧 component summary / step summary 不再作为实现主线。
- ~~补 `TaskRecordPartitioner`、`EvaluableLabelSplitter`、`BackgroundLeakageFilter` 的
  fold-scoped facts~~：已取消。正常 fold visibility 进入 manifest / provenance / Metrics。

后续价值：

- 当时希望把它作为 step overview projection 样板；当前不再以 fold-scoped AuditFact 实现。
- 后续 View API 从 fold diagnostics 下钻到 per-fold manifest / provenance / Metric evidence。

### 2. Entity validation component 化

状态：已完成主体结构，仍需细化 drop reason。

结论：

- `MoleculeEntityValidator` / `ProteinEntityValidator` 作为 entity validation component
  的两个内部 validator 是可接受的。
- `validate_entities` step 读取 graph ontology category，而不是维护手写 entity type 名单。
- 缺少 molecule 或 protein category 应 fail fast。
- 未知 entity type 通过 `AuditWarning` 记录为 contract / dispatch warning，
  不伪装成 component drop。

后续价值：

- 它是第二个真实 step，可用来验证 record-level facts、step warning、event code
  和 view 查询之间的边界。

### 3. Audit ownership 与语义边界

状态：已记录。

结论：

- component 是最小 audit 责任单元。
- step 是本地 pipeline orchestrator，并可产出临时 overview metadata。
- root run orchestrator 拥有 shared `AuditLedger` 生命周期；Pipeline 拥有本段 fact append points /
  audit segment，standalone Pipeline 可以创建 local ledger。
- audit context 只是坐标 helper，不持有运行状态。
- graph-view 语义已经在 ADR 中明确：task graph 不回写 physical facts，protocol /
  fold-conditioned visibility 应通过 task view / mask / reason 表达。

---

## 2026-07-10 前主目标

> 以下 M1/M2 是旧主线的历史执行计划，不是当前实现指令。旧 summary 迁移已经完成；当前契约以
> 本文顶部状态、ADR-020 和 ADR-021 为准。

做出一个最小但真实的 audit-view 样板，使用户可以追问：

- 哪些 records 被 drop？
- 为什么被 drop？
- drop 属于哪个 component？
- step overview 如何投影 component facts？
- 哪些问题是 step warning，而不是业务 drop？

### M1. 细化 `validate_entities` drop reason

任务量：M

内容：

- 保持 capability 不理解 `FilteringConfig` 和业务语义。
- 将 molecule filtering 拆为：
  - policy helper：`FilteringConfig -> row-level criteria`
  - evaluator capability：`properties + criteria -> passed / failed criteria`
  - entity validation component：把 evaluator 证据翻译进 component audit。
- 将具体失败条件上浮到 audit summary，例如：
  - `MW_below_min`
  - `MW_above_max`
  - `LogP_below_min`
  - `LogP_above_max`
  - `HBD_above_max`
  - `HBA_above_max`
  - `QED_below_min`
  - `SA_Score_above_max`
  - `is_pains`
- 明确 sample records / metadata / failed condition counts 的放置方式。

验收：

- molecule property filter 不再只给粗粒度 drop。
- component summary 可以说明具体失败 criteria。
- processor / component 可以在各自语义位置构造 criteria，但底层 capability 只有唯一
  criteria evaluator。
- 目标测试通过。

### M2. 提炼最小 view API 需求形状

任务量：M

内容：

- 从 `validate_entities` / `MoleculePropertyFilterer` 先反推 facts 和最小查询需求；
  `split_records` 用作设计兼容性检查，不在 v0 同步接入。
- 不先做完整声明式 DSL。
- 优先支持少量明确查询：
  - by step
  - by component
  - by drop reason
  - warnings
  - sample records
  - step overview counts
- 明确 view API 读取的是 `AuditLedger` / audit facts 和必要 run/context metadata，
  而不是重新执行 pipeline。
- 旧计划当时仍把 summary 当作待废除的过渡结构；它现在已经删除。当前查询直接基于 facts，
  不恢复 summary 兼容层。

验收：

- 能写出一个小的 API 草案或 helper 轮廓。
- 每个查询都能对应到目标 `AuditFact` 字段，必要时说明它目前如何从旧 summary
  过渡迁移。
- 没有为了单个 step 设计不可迁移的特殊结构。
- 能区分 `AuditFact`、`AuditLedger`、最小 query helper、未来 `AuditViewRecipe`。

### M3. 做出最小 AuditFact / AuditLedger 原型

任务量：M-L

状态：进行中。已新增 `AuditFact` / `AuditLedger` 最小结构和查询 helper，
`MoleculePropertyFilterer` 已能产出 record-level dropped facts；recipe registry、
artifact join 和 `split_records` fact emitter 仍推迟。

内容：

- 提供一个轻量 facts 层和 query helper，用于从 `AuditLedger` 中取出：
  - component-scoped facts
  - drop reason counts
  - warning records
  - sample records
- 先服务本地 diagnostics / review，不急着做用户界面、dashboard、recipe registry
  或 artifact join。
- 先让 `MoleculePropertyFilterer` 能写入 record-level facts；`split_records` 暂作为
  设计兼容对象。

验收：

- 至少一个真实 component 能写入并查询 record-level facts。
- view API 不改变 pipeline 执行语义。
- facts / query helper 不依赖旧 summary 作为事实来源，也不把 warning 当作常规 drop。
- 目标测试通过。

---

## 当前优先级

### P0. 完成并审查 criteria / evaluator 重构

状态：进行中。

内容：

- 审查 `components/molecule_property_filtering/molecule_property_filterer_policy.py`
  的边界：它可以理解
  `FilteringConfig`，但不是 capability。
- 审查 `molecular_properties.py` 的边界：它只计算 property facts，不理解
  source policy 或 criteria schema。
- 审查 `criteria_evaluator.py` 的边界：它只机械评价 field / operator / value，
  不理解 molecule property schema。
- 审查 `components/molecule_property_filtering/molecule_property_filterer.py`
  的边界：filter component 负责 source-aware policy 组合和 audit 语义解释。
- 审查测试是否覆盖 failed criteria、source filtering config 自动发现、processor
  criteria 构造入口。

验收：

- `docs/review_ledger.md` 中对应文件被审完。
- 目标测试和格式检查通过。
- 提交时的 commit message 说明为什么采用 criteria-based evaluator，而不是让 capability
  读取 `FilteringConfig`。

### P1. 将 failed criteria 接入 component audit

状态：实现完成，待结合当前 diff 审查。`MoleculePropertyFilterer` 已区分 property
calculation failure 与 criteria failure；criteria failure 的 `AuditFact.event.detail`
仅保存实际失败 criterion 的 observed value、effective threshold 与 policy source。

内容：

- 保持 `AuditFact` 作为唯一事实来源；counts、samples 和 overview 都由 facts 投影，
  不再为 molecule filtering 扩展 summary 结构。
- 对 molecule property filtering 先使用 component-scoped event 语义：
  `event_type=dropped`、`event_code=molecule_property_criteria_failed`、
  单 criterion failure 使用 `condition_code=<criterion_code>`；多 criterion failure
  保持 `condition_code=None` 并由 `detail["failures"]` 表达全部直接条件。
- `condition_code` 只表达直接触发条件，不承载 policy identity。
- 不复制完整 criteria table、properties 或 config；detail 只保留实际失败所需 evidence。
- 不把稳定 criterion evidence 作为自由 metadata 黑箱；未稳定字段才进入
  `AuditFact.metadata`。

验收：

- `validate_entities` 的 molecule filtering drop reason、有效阈值与 policy source 可审计。
- property calculation failure 不伪装成 criteria failure。
- 不引入新的全局 event ontology 或 event 表；event code 保持 component-scoped。

### P1. 从真实查询提炼 view helper

状态：进行中。已在 `AuditLedger` 上提供 `facts_for`、`event_counts`、
`detail_value_counts` 和 `sample_facts`，暂不引入 `AuditViewRecipe`。

内容：

- 用 `validate_entities` 和 `split_records` 写出最小查询需求。
- 先做 helper / prototype，不急着命名为最终 `AuditView`。
- 将查询边界写进 review ledger 或 ADR 草案。

验收：

- 能回答 by step / by component / by reason / warning / sample records。
- 代码调用形状足够清楚，可以判断是否值得抽正式 API。

### P1. 固定 selector 作为 biological subject language

状态：进行中。`EntitySelector` / `RelationSelector` 已开始从 audit 内部类型迁移为
`domain` 下的跨层 subject selector，并对齐 `node_types` / `node_categories`
命名；后续仍需让更多 selector 编译路径复用 graph ontology。

内容：

- selector 是全框架 biological subject language，不再长期理解为 store-facing config。
- 目标命名为 `EntitySelector` / `RelationSelector`，去掉 `Config` 后缀；不额外引入
  `EntitySubjectSelector` / `RelationSubjectSelector` wrapper。
- `SubjectSelector` 只是类型含义：`EntitySelector | RelationSelector`。
- `EntitySelector` v0 保持小而结构化：`auth_ids`、`node_types`、`node_categories`、
  `sources`。`LogicID` 属于 IDMapper / graph / training backend，不进入 selector 核心。
- `RelationSelector` v0 由 `source`、`target`、`relation_types`、`sources` 和
  `directed: bool = False` 表达；不以 relation record id、row id 或 graph edge id 为核心身份。
- `sources` v0 默认 any-match；exact/all source matching 等 operator 后续按真实需求扩展。

验收：

- 文档明确 selector 与 `LogicID` / graph id / row id 的关系：selector 表达 biological
  subject，backend 负责转换。
- selector 迁移应保持窄范围：只移动跨层 subject selector 和字段命名，不顺手迁移
  `SelectorExecutor`、`IDMapper` 或 config selector。
- 后续 `AuditFact.subject_selector` 可以直接使用 `EntitySelector | RelationSelector`。

### P2. 为 table-backed audit facts 预留轻量接口

状态：待开始。当前判断是，已有抽象主要在定义语义层和责任边界，和未来
Parquet / DuckDB / SQLite 等 table-backed 存储方向兼容；后续迁移应是执行层替换，
不是推翻 `AuditFact` / selector / component ownership。

内容：

- 保持 `AuditFact` 的语义核心不变：
  `context + subject_selector + event + metadata`。
- 增加稳定的 row serialization 边界，例如 `AuditFact -> AuditFactRow`，避免未来
  table backend 直接依赖嵌套 dataclass 的 `to_dict()` 形状。
- 提炼小的 `AuditFactQuery` / fact selector 对象，覆盖：
  - context selector：`run_id`、`data_layer`、`pipeline_step`、`component`、可选 fold/view。
  - subject selector：`EntitySelector | RelationSelector`。
  - event selector：`event_type`、`event_code`、`condition_code`。
- 将 `AuditLedger` 收敛成 backend protocol：
  `append_fact`、`extend_facts`、`query_facts`、`count_facts`、`sample_facts`。
  当前 list-backed 实现可保留为 `InMemoryAuditLedger`；后续再增加 table-backed 实现。
- 明确 selector 编译由 backend 负责。语义 selector 不以 row id、graph edge id 或 storage
  id 为核心身份，但 table backend 可以保存这些技术定位键作为 secondary/debug/provenance
  字段。
- 为 `event.detail` / `AuditFact.metadata` 逐步增加 component-local field spec，说明哪些
  detail key 可查询、可 group by、是 list 还是 scalar，避免稳定证据继续流入自由 metadata。
- 保持 summary / counts / samples 作为 projection；未来可由 SQL view / materialized query
  result 生成，不继续扩展为第二事实层。

验收：

- 现有 in-memory helper 仍能服务当前 review / diagnostics。
- 新接口不要求立即引入数据库、SQL DSL、recipe registry 或 artifact join。
- table-backed 迁移只需要替换 ledger backend / projection backend，不需要重写 component
  audit ownership 或 selector 语义。
- 对 `event_code` / `condition_code` 的查询继续默认绑定 step / component，避免把
  component-local code 误当作全局 ontology。

### P2. 文档 SSOT 轻量整理

状态：待开始。

内容：

- `glossary.md` 保留稳定术语和语义边界。
- `project_structure.md` 保留模块放置和所有权。
- `current_week_plan.md` 只记录短期执行路线。
- `review_ledger.md` 只记录当前 diff 审查和停车场。

验收：

- 同一条规则不需要在多个文档里同步维护。
- 新读者能区分长期定位、术语、当前计划和审查状态。

---

## 当前不做

- 不做完整 graph-view diagnostics 产品化。
- 不做完整声明式 query DSL。
- 不做 dashboard / report 层。
- 不一次性 component 化所有 pipeline。
- 不把 capability 变成 audit 基本单元。
- 不把 step warning 当成常规 drop 通道。
- 不把 task / fold-local visibility 决策回写为 physical graph facts。
- 不为 exporter 引入数据变更审计责任。

---

## 7 月 10 日验收标准

- 至少一个真实 component 能输出具体 drop condition counts。
- 至少一个 step 能同时展示 component drops 和 step warnings。
- 至少两个真实 step 验证 step overview projection 不是单例特化。
- 有一个最小 view helper / API 草案能查询 step、component、reason、warning 和 samples。
- `docs/review_ledger.md` 能清楚标记哪些文件已审、哪些问题仍在停车场。
- 目标测试通过。

---

## 7 月 10 日之后

后续再逐步推进：

- protocol-aware graph-view diagnostics。
- global physical facts 与 protocol / fold-conditioned task view 的查询区分。
- graph artifact、seed usage、delta 的 view API。
- diagnostics artifact 与 baseline exporter 的连接。
- Python 版本基线从 3.9 升级到 3.10 / 3.11 的可行性评估。

---

## 验证命令

当前 audit-view 主线的目标回归命令：

```text
env PYTHONPATH=src /e/zhucj/envs/nasnet-gnn/bin/python -m pytest tests/data_processing/services/test_entity_validator.py tests/data_processing/services/test_molecules_by_properties.py tests/data_processing/services/test_id_validation_service.py tests/diagnostics/test_audit.py tests/pipelines/test_main_pipeline.py
```

最近结果：

```text
36 passed, 23 warnings
```

配套格式检查：

```text
/e/zhucj/envs/nasnet-gnn/bin/python -m ruff check <changed files>
/e/zhucj/envs/nasnet-gnn/bin/python -m ruff format --check <changed files>
```
