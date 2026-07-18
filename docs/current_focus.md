# HelixPipe 当前焦点

> 更新时间：2026-07-18。本文件只保存当前正在推进的主线与下一个 checkpoint；完成的设计历史
> 由 ADR 和 git 保存，不按日期向本文件持续追加。

## 当前阶段

HelixPipe 的 View、Metric、Computation identity、Pipeline checkpoint、LayerMode 与 Scope
Transition 顶层语义已经稳定。当前工作从架构恢复转向两条有顺序的主线：

1. 先完成 living docs 的职责收敛，避免同一架构结论继续在多个文件中同步维护；
2. 随后回到 experiment-aware 图诊断科研设计，从“连通覆盖与碎片化”开始逐组确定指标能力。

当前不设计具体界面，不修改实现，也不重新进行宽泛文献搜索。

## 已接受的直接前提

这里只提供当前推导入口，不复述完整决定：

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

这些文件中已经接受的结论直接作为前提；本文件不建立第二份架构摘要。

## 当前工作批次：living docs 职责收敛

本批次只处理文档所有权，不扩展图诊断设计：

1. 收敛科研定位、未来能力和当前实现差距的职责，退役重复的 baseline export 原则文件；
2. 将 awareness、design principles 与 decision map 归组为权威 architecture 文档，并精简内部重复；
3. 单独判断根 README 的当前定位与对外叙事，不把它混入内部结构整理。

预期文档职责：

- 根 `README.md`：项目是什么、面向谁、如何开始；
- `docs/README.md`：文档导航；
- `research_positioning.md`：科研定位、生态位与长期愿景；
- `architecture/awareness_model.md`：主要架构边界从什么问题推导；
- `architecture/design_principles.md`：跨决定长期成立的原则；
- `glossary.md`：当前术语的准确含义；
- `architecture/decision_map.md`：当前决定到 owning ADR 的短索引；
- `adr/`：决定形成时的问题、推导与取舍；
- `project_structure.md`：代码现在应放在哪里；
- 本文件：当前正在推进什么；
- `implementation_gaps.md`：当前接受范围内尚未闭合的实现差距；
- `roadmap.md`：未来可能推进什么；
- `notes/design/` 与 `notes/references/`：尚未固定的设计和外部证据。

## 下一科研问题

文档职责 checkpoint 完成后，继续讨论“连通覆盖与碎片化”：

- 一个候选或 committed graph scope 覆盖了多少相互可达的结构；
- 图被分成了多少彼此不连通的部分，主要成员集中在哪里；
- 同一实验坐标下，候选选择、augmentation sibling 和 fold scope 收紧怎样改变这些证据。

第一次使用具体图论指标时，先说明它观察的现象及科研意义，再讨论公式、比较坐标和适用限制。

## 下一个合理 checkpoint

本批次完成条件：

- `current_focus.md` 成为唯一当前执行入口，旧计划文件已经删除；
- `project_structure.md` 不再复述 glossary、ADR、awareness 或 diagnostics 设计；
- `research_positioning.md`、`roadmap.md` 与 `implementation_gaps.md` 分别只承担定位、未来能力和
  当前实现差距；
- baseline exporter 的稳定边界由 ADR / Decision Map 拥有，不再维护独立原则文件；
- docs 导航能明确区分当前焦点、代码放置、实现差距、路线图与临时 notes；
- 根 README 是否进入下一独立批次已有明确结论；
- diff 经维护者当场审核后再提交。

## 当前明确不做

- 不修改实现或固定 class / field / API；
- 不设计 dashboard、具体交互界面或报告布局；
- 不把正常 research-scope selection、fold task projection 写成 drop `AuditFact`；
- 不在整理 living docs 时继续扩展 ADR-023；
- 不为保存历史而在当前入口重复维护旧 checkpoint 摘要。

## 维护规则

本文件是短期、可覆盖的 living doc。主线变化时直接替换已经完成的内容，只保留理解当前任务
所需的最短前提和链接。需要长期解释的决定进入 owning living doc 或新 ADR；已完成过程由 git
历史恢复。
