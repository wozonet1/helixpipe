# HelixPipe 当前焦点

> 更新时间：2026-07-18。本文件只保存当前正在推进的主线与下一个 checkpoint；完成的过程由
> ADR 和 git 历史保存。

## 当前阶段

HelixPipe 的 View、Metric、Computation identity、Pipeline checkpoint、LayerMode 与 Scope
Transition 顶层语义已经稳定。living docs 的职责整理也已完成，当前主线已经转向
experiment-aware（面向具体实验条件）的图诊断科研设计。

当前只讨论研究子图选择、增强检查和 fold 验证所需的诊断能力与可视证据。先从科研问题和用户
需要判断什么出发，不设计具体界面，不修改实现，也不重新进行宽泛文献搜索。

## 已接受的直接前提

这里只提供当前推导入口，不建立第二份架构摘要：

- awareness 根模型：[`architecture/awareness_model.md`](architecture/awareness_model.md)
- 当前决定索引：[`architecture/decision_map.md`](architecture/decision_map.md)
- 统一 QueryView、Metric 与 action 边界：
  [`ADR-019`](adr/019-unified-semantic-view-and-action-boundary.md)
- Computation identity、Hub、Result 与 checkpoint：
  [`ADR-020`](adr/020-computation-identity-dependency-hubs-and-reproducibility.md)
- LayerMode、Scope Transition 与 task projection：
  [`ADR-023`](adr/023-layer-modes-scope-transitions-and-task-projections.md)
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

## 下一个合理 checkpoint

围绕“连通覆盖与碎片化”讨论一至三个紧密相关问题，并只记录维护者明确确认的结论：

- 首批指标分别观察什么现象，为什么对候选选择、增强检查或 fold 验证有用；
- 指标需要哪些对象投影和比较坐标，哪些结果不能直接横向比较；
- 哪些指标可直接复用成熟图算法库，哪些 experiment-aware 语义必须由 HelixPipe 持有。

checkpoint 形成后，先完成小规模 diff 的审核—修正—提交闭环，再进入下一组指标问题。

## 当前明确不做

- 不固定 class、field、schema 或公共 API；
- 不设计 dashboard、具体交互界面或报告布局；
- 不把正常 research-scope selection、fold task projection 写成 drop `AuditFact`；
- 不把 diagnostics 变成自动替代研究者判断的通用健康 verdict；
- 不为补充指标列表而重新开展宽泛文献或软件搜索。

## 维护规则

本文件是短期、可覆盖的 living doc。主线变化时直接替换已经完成的内容，只保留理解当前任务
所需的最短前提和链接。需要长期解释的决定进入 owning living doc 或新 ADR；尚未固定的科研
设计进入 `notes/design/`。
