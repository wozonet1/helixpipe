# HelixPipe 当前焦点

> 更新时间：2026-08-20。本文件只保存当前正在推进的主线与下一个 checkpoint；完成的过程由
> ADR 和 git 历史保存。

## 当前工作区执行主线

维护者已经为 `urgent-adapter-prototype` worktree 明确打开快速交付阶段：在现有实现上尽快建立
供所有受支持 baseline 共用的最小 exporter frame，并以 NASNet-DTI 作为首个具体 exporter 和
端到端验收切片。当前 docs 与已接受 ADR 继续约束语义所有权，但本 worktree 不以扩展完整上层
架构为主要设计战场。

唯一执行计划 owner 是：
[Baseline Exporter Frame v1 快速交付计划](notes/delivery/baseline_exporter_v1_delivery_plan.md)。

当前顺序是：

1. `source_root / workspace_root / cache_root` 拆分已经审核、测试并形成独立 checkpoint；
2. ADR-035 / ADR-036 已固定 Processor–Exporter 信息流以及 `Provided ⊨ Required -> closed
   Projection` 的根模型；长期 writer 绑定 HelixPipe 规范结果，legacy reader 不成为公共契约；
3. 对选定真实产物运行 preflight，并在上游补齐 nodes / features 对齐、NASNet committed scope、
   train labels 负样本三个已知阻断项；
4. 实现最小共用 frame 与 NASNet exporter，再使用 `/e/zhucj/envs/nasnet-gnn` 完成
   validate-only、受控 smoke run 和 release 冻结。

本交付通道不取代既有 diagnostics 架构决定。完成 v1 后，diagnostics 主线仍从下面的已接受状态
继续推进。

## Diagnostics 架构背景

HelixPipe 的 GraphView 统计总体、MetricFormula、Metric、DiagnosticPack、Computation identity、
Pipeline / Pack checkpoint、Pack Projection、ComparisonProjection、LayerMode 与 Scope Transition
顶层语义已经稳定。代表性 diagnostics 已完成语义表达能力速通，“连通覆盖与碎片化”的方向
解释、关系投影、可比条件与抽样可达性边界也已经形成第一版科研语义。

ADR-032 已固定运行前不可变的类型化实验表达树、GraphScopeDefinition、图根植 Formula、
GraphViewExpression、Result Algebra、Graph Anchor、Metric -> View -> Metric ancestry 与 Hub
责任。ADR-033 又用连通划分与关系参与主体完整图度数两个纵向切片，固定“缩小 graph operator
可读 universe”与“Formula-local 评价主体选择”的边界。ADR-034 进一步固定 result-rooted nearest-
graph replay、Partition-mapped Formula application、动态 Result axis 与 author-invisible automatic
promotion。Formula / application / lowering 的语义 checkpoint 已完成，下一步进入语言无关的
expression categories、binding、类型传播与 source mapping 接口准备。

该专题只讨论研究子图选择、增强检查和 fold 验证所需的诊断能力与可视证据。先从科研问题和用户
需要判断什么出发，不设计具体界面，也不重新进行宽泛文献搜索。它是已经接受的架构背景，不是
本 worktree 当前 baseline exporter v1 的实现范围。

## 当前对话恢复点

- **当前主线：** ADR-037 checkpoint 已审核并提交；当前回到 NASNet Writer Required Contract，先以
  实际模型消费路径确定最小公共结果输入。
- **当前澄清分支：** 已确认 NASNet 无条件读取旧 base files 是独立 loader compatibility gap；模型
  Required Contract 只表达模型实际消费的规范结果与关系，不为兼容现有 loader 伪造语义要求。
- **澄清后返回：** 从真实 NASNet Required 与当前 Provided 的对照中，固定最小有类型结果、关系
  约束与封闭机械 Projection 边界；diagnostics interface-readiness 保留为 exporter v1 后续主线。
- **下一问题：** 检查当前 fold producer 怎样形成 train / test relation-valued results、negative
  samples 与 labels，再把 NASNet 模型自身需要的返回类型、label alignment / domain 等 Required
  Contract，与 root experiment 已保证的 split、sampling、leakage 语义分开。
- **状态：** 有类型结果主体与模型契约 / loader 兼容分离均已由维护者确认但尚未正式记录；真实检查
  已发现 feature identity、committed scope、train labels、train-graph coverage 与 protocol manifest
  缺口；fold 作为相同约束的坐标平移已确认。维护者进一步纠正：PairSet 不作为独立根类型，而按
  relation-valued expression result + label constraint 理解；fold / train / test 身份由框架 result
  coordinate、编译谱系与完整性绑定承担。ADR-032 已有 expression coordinate、result coordinate
  与 source mapping 的概念基础，但具体稳定 tag / schema 尚未固定。维护者已确认：框架只允许消费
  预先声明的公共结构位置；绑定地址由 root PipelineComputationID + 稳定 result / expression
  coordinate 构成；规范化 Required / Projection Contracts 与真正影响行为的 core conditions 共同
  确定 Export Computation，物理 materialization 不形成第二套身份。该结论已由 ADR-037 正式记录并
  提交。针对真实 NASNet 的接口检查进一步确认：模型按 feature row count 建立完整邻接矩阵并消费
  孤立节点，而 HelixPipe GraphView 已拥有完整 entity universe；维护者已确认节点总体直接取自
  committed train GraphView 的公共 entity-universe coordinate，不另设独立 EntitySet 根输入，
  features 对其声明 indexed_by，legacy nodes.csv 只负责恢复历史物化。具体表面语法、通用求解器、扩展 primitive、registry /
  ontology generation 与公共 API 延后。

## 已接受的直接前提

这里只提供当前推导入口，不建立第二份架构摘要：

- awareness 根模型：[`architecture/awareness_model.md`](architecture/awareness_model.md)
- Author-aware 公共语言与受控扩展边界：
  [`ADR-026`](adr/026-author-aware-public-language-and-extension-boundary.md)
- Processor、内部 Pipelines 与 Exporter 共享规范结果词汇的端到端信息流：
  [`ADR-035`](adr/035-canonical-result-vocabulary-and-processor-exporter-flow.md)
- Provided / Required Contract satisfaction 与封闭机械 Projection：
  [`ADR-036`](adr/036-provided-required-contract-satisfaction-and-closed-export-projection.md)
- 框架声明的公共结果坐标与 Export Computation identity：
  [`ADR-037`](adr/037-framework-declared-result-coordinate-and-export-computation-identity.md)
- 当前决定索引：[`architecture/decision_map.md`](architecture/decision_map.md)
- 只读查询、Metric 与 action 的历史统一边界：
  [`ADR-019`](adr/019-unified-semantic-view-and-action-boundary.md)
- Computation identity、Hub、Result 与 checkpoint：
  [`ADR-020`](adr/020-computation-identity-dependency-hubs-and-reproducibility.md)
- LayerMode、Scope Transition 与 task projection：
  [`ADR-023`](adr/023-layer-modes-scope-transitions-and-task-projections.md)
- GraphView 统计总体、MetricFormula 与 AuditQuery：
  [`ADR-024`](adr/024-graph-view-metric-formula-and-audit-query-boundary.md)
- MetricFormula 抽象计算、RegisteredFormula 与运行时 binding：
  [`ADR-028`](adr/028-metric-formula-registration-and-runtime-binding.md)
- Metric、DiagnosticPack 与领域内 Computation 组合：
  [`ADR-029`](adr/029-metric-pack-and-domain-scoped-computation-composition.md)
- Pack Projection、双 Pack Comparison 与可计算 Delta 延后：
  [`ADR-030`](adr/030-pack-projection-and-comparison-boundary.md)
- GraphWorldEnvelope、正向 GraphView、Factory 展开与 Pack / Metric / Hub 分工：
  [`ADR-031`](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md)
- 类型化实验表达树、GraphScopeDefinition、图锚定与 Computation 提升：
  [`ADR-032`](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)
- MetricFormula 评价主体选择、完整 receiver、连通划分与关系参与主体度数：
  [`ADR-033`](adr/033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md)
- Result-rooted replay、Partition-mapped Formula application 与动态 Result axis：
  [`ADR-034`](adr/034-result-rooted-replay-and-partition-mapped-formula-application.md)
- Ligand-context 与 augmentation 的 2×2 配对图世界历史推导：
  [`ADR-027`](adr/027-ligand-context-committed-scope-and-paired-graph-worlds.md)
- 当前图诊断设计专题：
  [`notes/design/graph_diagnostics.md`](notes/design/graph_diagnostics.md)
- 既有文献与软件证据：
  [`notes/references/graph_diagnostics_literature.md`](notes/references/graph_diagnostics_literature.md)、
  [`notes/references/graph_diagnostics_libraries.md`](notes/references/graph_diagnostics_libraries.md)

这些文件中已经接受的结论直接作为后续讨论前提。

## 当前科研问题：连通覆盖与碎片化

“连通”直白地说，是图中的两个对象能否沿着一条或多条关系路径互相到达；“碎片化”则是一个图
被分成了多少彼此到不了的部分，以及主要对象是否集中在少数大块中。这很重要，因为一个范围选择
即使保留了很多节点和边，也可能切断研究所需的传播路径，或让某些对象落入很小的孤立结构。

当前要确定的不是“指标越多越好”，而是同一组可复用图指标怎样回答三类实验问题：

1. 候选研究子图覆盖了多少相互可达的结构，哪些研究对象落在主要连通部分之外；
2. 同一 FrozenResearchGraph 的不同 LayerMode 是否实质改善了连接结构，以及改善落在哪里；
3. 每个 fold 的 committed scope 收紧后，训练图是否出现新的断裂、孤立或覆盖偏移。

指标的机械计算可以复用，但必须绑定明确的图世界、LayerMode、scope、对象投影和比较参照，才能
成为可解释的 experiment-aware 证据。

当前已经确认，连通 Metric 的基底结果必须覆盖 bound input GraphView 的完整 entity universe：
每个 entity 都属于且只属于一个 ConnectivityGroup，孤立 entity 形成单成员 group；完整
ConnectivityPartition 可查询每个 group 的成员，group count、size、最大 group 和孤立比例只是默认
Result Algebra / Projection 读取。MetricFormula 是
不绑定具体 GraphView identity、Selector 或 ontology 的图根植抽象算法；具体 MetricComputation
绑定唯一 input GraphViewComputationID，GraphOperator / backend 只负责匿名机械计算。

Formula 已经确认采用基础结构检查、参数、有序返回签名与一个主要输出；FormulaDescription 独立
承担人类说明，并与 MetricFormula 共同组成 RegisteredFormula。缩小 graph operator 可读
entity / relation universe 的类别、来源、关系层、端点角色和阈值条件由 GraphScopeDefinition 或
其他 graph-valued preparation expression 先形成输入 View；Formula 可以用固定 graph-formal
attribute axis 的有类型不透明绑定值选择评价主体，但不解释具体 ontology 名称或隐藏 scope 变化。
Formula 不消费上游 MetricResult 做普通 value 运算，也不调用 Formula。标准计数、聚合和集合读取
由 Result Algebra 承担。Application 层可以把 typed Partition return coordinate 作为动态 group axis，
整体形成一个 mapped Metric computation 和 keyed MetricResult；per-group executions 不形成动态
Computations。完整历史与当前决定见 ADR-028、ADR-029、ADR-032、ADR-033 与 ADR-034。

Metric 是产生独立有效统计证据的最小语义单位，MetricComputationID 用于 Pack 内失效、复用与
下钻；DiagnosticPack 是默认公共执行、引用、checkpoint、summary 和查询边界。Pack Hub 只组织
正式 Metric evidence；完整 typed ancestry 可以包含 Metric -> GraphView -> Metric，中间 Views
通过普通 Computation dependencies 存在。Pack 保证 evidence、Graph Anchor 与输入图可恢复；
后端可以按 Metric 物化，但不把这种物理拆分提升为公共 Result identity。完整决定见 ADR-029 与
ADR-032。Result leaf 的图上下文先恢复唯一最近 GraphView，再用 evidence/context select 读取；动态
Partition groups 只形成一个 mapped MetricResult 内的坐标。完整补充见 ADR-034。

Pack Projection 读取已有 Metric evidence，并可调用注册的 Result Algebra 做标准、有类型的容器
读取；ComparisonProjection 在明确 experiment comparison coordinate 上并列两个 Packs。自动配对
只在相同 MetricFormulaID、相同参数且候选关系唯一时成立；同一 Formula 多次绑定造成歧义时，
不按 Factory 路径、生成顺序或显示名称猜测。单边或歧义结果分别呈现，两侧下钻保持独立。当前
不根据返回类型自动执行 subject alignment 或 Delta；可计算 Comparison / Delta 等待用户显式
声明。完整决定见 ADR-030、ADR-031 与 ADR-032。

GraphWorldEnvelope 当前统一表示具体 View 的最大可读图世界：population condition
（DTI-only / ligand-context）与 relation-layer condition（base / augmented）形成 2×2 sibling
Envelopes。Augmentation facts 由上游计算，Envelope 只组织读取上界。GraphScopeDefinition 在 bound
Envelope 或输入 View 内用正向 entity / relation clauses 与 endpoint closure 描述实际可见总体；
切换 Envelope
不是 Scope Transition，只有共享同一规范 Envelope 的实际 View dependency 才能形成 preserving /
narrowing transition。完整决定见 ADR-031；2×2 科研设计与纯 DTI 跨编译等价 control 的历史推导见
ADR-027。

每个具体 DiagnosticPackComputation 先绑定唯一 root GraphView；该 View 已经固定 Envelope、最大
实际 scope 与 allowed-content contract。Factory 是运行前展开后消失的 preset / 语法糖，只能在
root View 内形成 preserving / narrowing 的 GraphViewExpressions 与 Metrics，不能枚举或切换
Envelope；present content 只提供实际证据、warning 与处置，不默认改变 Pack topology。规范 Pack
保存展开后的类型化表达结构、提升后的 Computation ancestry 与正式 Metric / Hub evidence 结构。
相同 Pack 声明绑定 sibling root Views 时形成不同 Pack computations，再由 ComparisonProjection
并列。完整决定见 ADR-031 与 ADR-032。

连通方向当前采用分层解释：无向连通与忽略方向后的弱连通是同一 partition，作为覆盖与碎片化
的默认第一层；强连通保留方向，回答双向 / 循环可达结构，只与弱连通作解释性并列。指定起点的
单向可达性不产生完整 ConnectivityPartition，通用 diagnostics 不允许点名某个 entity；需要个体层
证据时，使用预先
声明、对称、可复现的起点抽样，并保留每个样本的完整可达证据。

关系投影默认固定完整 entity universe，只过滤关系，使未覆盖对象保留为孤立点；端点裁剪 View
回答的是已参与对象内部怎样连接，两者不能直接比较。跨 View 的连通结果只有在 entity universe、
方向 / traversal 规则和比较轴对齐时才可直接比较。固定总体且只加边时，分量不能被拆分；该
单调性只是一致性检查，不表示加边必然改善科研质量。完整边界见专题设计笔记。

## 下一个合理 checkpoint

先用 ADR-036 的 `Provided ⊨ Required` 根模型为选定真实产物生成只读 preflight failure report，
并以该纵向切片确定 v1 contract 的最小有类型表达单位和封闭操作集合。只有 nodes / features 对齐、
NASNet committed scope 与显式 train / test 正负集合均成立后，才进入 NASNet Projection。

Diagnostics 主线已经完成 Formula v0、动态 Partition mapping、result-rooted replay 与 automatic
promotion 的纸面编译；其下一 checkpoint 是语言无关的 interface-readiness 契约。本次交付不重新
打开这些已经稳定的根边界。

## 当前明确不做

- 不让 reader、组装器或具体 exporter 决定 ligand 筛选、scope、split、negative sampling、
  cold-start 或 leakage policy；
- 不把最小 exporter frame 扩张成动态插件发现、复杂继承 / 注册体系或最终 `PipelineResult` schema；
- 不在 v1 实现完整规范结果词汇、Ontology Registry 模板生成或 requirement binding API，也不把
  legacy artifact 列名固化为第二套 export schema；
- 不要求所有 baseline 读取同一种物理文件；统一的是语义输入，具体 exporter 保留模型原生格式；
- 不把 smoke run 指标当作正式 benchmark 结果；
- 不固定 class、field、storage schema 或最终 Python API；
- 不固定 MetricFormula DSL 的具体语法、完整类型系统或 GraphOperator backend protocol；
- 暂不设计 preset / Factory 的枚举、冲突、去重、命名与展开接口；
- 不设计 dashboard、具体交互界面或报告布局；
- 不从 Formula 返回类型自动推导可计算 Comparison / Delta，不隐藏 subject alignment；
- 不把正常 research-scope selection、fold task projection 写成 drop `AuditFact`；
- 不把 diagnostics 变成自动替代研究者判断的通用健康 verdict；
- 不为补充指标列表而重新开展宽泛文献或软件搜索。

## 维护规则

本文件是短期、可覆盖的 living doc。主线变化时直接替换已经完成的内容，只保留理解当前任务
所需的最短前提和链接。需要长期解释的决定进入 owning living doc 或新 ADR；尚未固定的科研
设计进入 `notes/design/`。
