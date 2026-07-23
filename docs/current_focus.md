# HelixPipe 当前焦点

> 更新时间：2026-07-23。本文件只保存当前正在推进的主线与下一个 checkpoint；完成的过程由
> ADR 和 git 历史保存。

## 当前阶段

HelixPipe 的 GraphView 统计总体、MetricFormula、Metric、DiagnosticPack、Computation identity、
Pipeline / Pack checkpoint、Pack Projection、ComparisonProjection、LayerMode 与 Scope Transition
顶层语义已经稳定。代表性 diagnostics 已完成语义表达能力速通；Formula、binding、MetricResult、
Pack 与只读比较根边界已经收敛。ADR-031 已进一步固定 GraphWorldEnvelope 最大视野、GraphView
正向选择、allowed / present content、Factory 规范展开以及 Pack / Metric / Hub 责任。本轮随后完成
“连通覆盖与碎片化”的方向解释、关系投影、可比条件与抽样可达性边界。下一步可以用这个完整
科研案例进入最小声明语言设计。

当前只讨论研究子图选择、增强检查和 fold 验证所需的诊断能力与可视证据。先从科研问题和用户
需要判断什么出发，不设计具体界面，不修改实现，也不重新进行宽泛文献搜索。

## 已接受的直接前提

这里只提供当前推导入口，不建立第二份架构摘要：

- awareness 根模型：[`architecture/awareness_model.md`](architecture/awareness_model.md)
- Author-aware 公共语言与受控扩展边界：
  [`ADR-026`](adr/026-author-aware-public-language-and-extension-boundary.md)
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

当前已经确认，连通 Metric 的基底结果必须覆盖 bound GraphView 的完整 entity universe：每个
entity 都属于且只属于一个连通分量，孤立 entity 形成单成员分量；每个分量的成员、数量与比例
都可查询，最大分量和孤立比例只是默认薄投影。MetricFormula 是不绑定 GraphView、Selector 或
具体 identity 的抽象表达式；具体 GraphViewComputation 只在 MetricComputation 中绑定为唯一
`universe` receiver，并只提供完整 Graph、EntitySet 与 RelationSet；GraphOperator / backend 只负责
机械计算。

Formula 已经确认采用基础结构检查、显式输入和参数、有序返回签名与一个主要输出；
FormulaDescription 独立承担人类说明，并与 MetricFormula 共同组成 RegisteredFormula。Binding 只
连接、检查和规范化 producer bindings，不执行 Data，也不隐藏选择、转换或 identity 对齐。第一版
不支持 Formula 调用 Formula；独立有效中间统计通过 Pack 内 Metric dependencies 表达。完整决定
见 ADR-028 与 ADR-029。

Metric 是产生独立有效统计证据的最小语义单位，MetricComputationID 用于 Pack 内 DAG、失效、复用
与下钻；DiagnosticPack 是默认公共执行、引用、checkpoint、summary 和查询边界。Sequential Hub
当前表示根级组合内部的有序因果 children：Pipeline 内组织 Components，Pack 内组织 Metrics，
“数据世界主干”只是前者的领域解释。Pack 保证 evidence 与 bound universe 可恢复；后端可以按
Metric 物化，但不把这种物理拆分提升为公共 Result identity。完整决定见 ADR-029。

Pack Projection 只读取已有 Metric evidence；ComparisonProjection 在明确 experiment comparison
coordinate 上并列两个 Packs。自动配对只在相同 MetricFormulaID、相同参数且候选关系唯一时成立；
同一 Formula 多次绑定造成歧义时，不按 Factory 路径、生成顺序或显示名称猜测。单边或歧义结果
分别呈现，两侧下钻保持独立。当前不根据返回类型自动执行 subject alignment 或 Delta；可计算
Comparison / Delta 等待用户显式声明。完整决定见 ADR-030 与 ADR-031。

GraphWorldEnvelope 当前统一表示具体 View 的最大可读图世界：population condition
（DTI-only / ligand-context）与 relation-layer condition（base / augmented）形成 2×2 sibling
Envelopes。Augmentation facts 由上游计算，Envelope 只组织读取上界。GraphViewDefinition 在 bound
Envelope 内用正向 entity / relation clauses 与 endpoint closure 描述实际可见总体；切换 Envelope
不是 Scope Transition，只有共享同一规范 Envelope 的实际 View dependency 才能形成 preserving /
narrowing transition。完整决定见 ADR-031；2×2 科研设计与纯 DTI 跨编译等价 control 的历史推导见
ADR-027。

每个具体 DiagnosticPackComputation 先绑定唯一 root GraphView；该 View 已经固定 Envelope、最大
实际 scope 与 allowed-content contract。Factory 是展开后消失的 preset / 语法糖，只能在 root View
内形成 preserving / narrowing 的派生 Views 与 Metrics，不能枚举或切换 Envelope；present content
只提供实际证据、warning 与处置，不默认改变 Pack topology。规范 Pack 保存 root
GraphViewComputationID 与展开后的 Metric / Hub DAG。相同 Pack 声明绑定 sibling root Views 时形成
不同 Pack computations，再由 ComparisonProjection 并列。完整决定见 ADR-031。

连通方向当前采用分层解释：无向连通与忽略方向后的弱连通是同一 partition，作为覆盖与碎片化
的默认第一层；强连通保留方向，回答双向 / 循环可达结构，只与弱连通作解释性并列。指定起点的
单向可达性不是连通分量，通用 diagnostics 不允许点名某个 entity；需要个体层证据时，使用预先
声明、对称、可复现的起点抽样，并保留每个样本的完整可达证据。

关系投影默认固定完整 entity universe，只过滤关系，使未覆盖对象保留为孤立点；端点裁剪 View
回答的是已参与对象内部怎样连接，两者不能直接比较。跨 View 的连通结果只有在 entity universe、
方向 / traversal 规则和比较轴对齐时才可直接比较。固定总体且只加边时，分量不能被拆分；该
单调性只是一致性检查，不表示加边必然改善科研质量。完整边界见专题设计笔记。

## 下一个合理 checkpoint

审核本次“连通覆盖与碎片化”科研语义记录并完成独立 checkpoint。随后以该案例反推正向 View、
Factory 展开与 RegisteredFormula 的最小声明语言纵向切片，不重新打开已经稳定的根边界；下一项
科研指标专题保留为“度数与连接集中”。

## 当前明确不做

- 不固定 class、field、storage schema 或最终 Python API；
- 不固定 MetricFormula DSL 的具体语法、完整类型系统或 GraphOperator backend protocol；
- 不设计 dashboard、具体交互界面或报告布局；
- 不从 Formula 返回类型自动推导可计算 Comparison / Delta，不隐藏 subject alignment；
- 不把正常 research-scope selection、fold task projection 写成 drop `AuditFact`；
- 不把 diagnostics 变成自动替代研究者判断的通用健康 verdict；
- 不为补充指标列表而重新开展宽泛文献或软件搜索。

## 维护规则

本文件是短期、可覆盖的 living doc。主线变化时直接替换已经完成的内容，只保留理解当前任务
所需的最短前提和链接。需要长期解释的决定进入 owning living doc 或新 ADR；尚未固定的科研
设计进入 `notes/design/`。
