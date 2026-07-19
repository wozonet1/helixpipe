# HelixPipe 当前焦点

> 更新时间：2026-07-19。本文件只保存当前正在推进的主线与下一个 checkpoint；完成的过程由
> ADR 和 git 历史保存。

## 当前阶段

HelixPipe 的 GraphView 统计总体、MetricFormula、MetricComputation、Computation identity、
Pipeline checkpoint、LayerMode 与 Scope Transition 顶层语义已经稳定。当前主线继续推进
experiment-aware（面向具体实验条件）的图诊断科研设计。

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
- Ligand-context committed scopes 与配对图世界：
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
都可查询，最大分量和孤立比例只是默认薄投影。MetricFormula 不使用 Selector 或具体 identity，
GraphOperator / backend 只负责机械计算。

当前还确认 ligand-context presence 与 augmentation 是正交实验轴。唯一 PhysicalGraph 之后先
建立 preserving ligand-context 与 narrowing DTI-only committed scopes，每个 branch 再分别建立
FrozenResearchGraph 和 base / augmented LayerModes；纯 DTI 从头 compilation 用于验证 forked
DTI-only 的跨编译语义等价。完整决定见 ADR-027。

## 下一个合理 checkpoint

先完成 ADR-027 及 ligand-context comparison living docs 的小规模审核—修正—提交闭环。随后回到
“连通覆盖与碎片化”，继续讨论一至三个紧密相关问题：

- 连通分量采用怎样的方向解释，哪些关系投影可以直接比较；
- 指标需要哪些对象投影和比较坐标，哪些结果不能直接横向比较；
- 哪些指标可直接复用成熟图算法库，哪些 experiment-aware 语义必须由 HelixPipe 持有。

## 当前明确不做

- 不固定 class、field、schema 或公共 API；
- 不设计 MetricFormula DSL、factory API、匿名集合类型或 GraphOperator backend protocol；
- 不设计 dashboard、具体交互界面或报告布局；
- 不把正常 research-scope selection、fold task projection 写成 drop `AuditFact`；
- 不把 diagnostics 变成自动替代研究者判断的通用健康 verdict；
- 不为补充指标列表而重新开展宽泛文献或软件搜索。

## 维护规则

本文件是短期、可覆盖的 living doc。主线变化时直接替换已经完成的内容，只保留理解当前任务
所需的最短前提和链接。需要长期解释的决定进入 owning living doc 或新 ADR；尚未固定的科研
设计进入 `notes/design/`。
