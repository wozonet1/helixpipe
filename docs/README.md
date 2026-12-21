# HelixPipe 文档入口

> 给维护者、协作者和 agent 的阅读顺序：先读当前文档，再读 ADR，最后才读历史归档。

---

## 当前入口

- `project_structure.md`：当前仓库布局与代码放置规则；不重复术语、架构推导或历史迁移。
- `current_focus.md`：当前正在推进的主线、下一组问题和最近 checkpoint 条件。
- `research_positioning.md`：HelixPipe 的科研定位、生态位和长期愿景，不承担工程契约。
- `roadmap.md`：尚未进入当前主线的未来能力与依赖顺序。
- `implementation_gaps.md`：当前接受范围内，已有实现证据支持但尚未闭合的具体差距。
- `documentation_gaps.md`：已由仓库证据确认、但尚未闭合的文档一致性、历史可恢复性与
  fork-readiness 差距；不承担架构决定或实现 backlog。
- `architecture/README.md`：当前权威架构 living docs 的职责与阅读顺序：
  - `awareness_model.md` 从 awareness 根模型推导主要边界；
  - `design_principles.md` 保存跨 ADR 长期成立的原则；
  - `decision_map.md` 提供当前决定到 owning living doc / ADR 的短索引。
- `glossary.md`：术语契约文档，用于固定 `entity`、`node`、`RelationRecord`、`EdgeType` 等核心概念。

## 当前设计专题与证据索引

- `notes/README.md`：尚未固定的 design notes 与外部 reference notes 的权威边界、维护规则和
  当前索引。
- `notes/design/graph_diagnostics.md`：当前图诊断科研指标设计记录，组织可复用的
  graph-aware 原子指标与候选选择、augmentation 检查、fold 验证三类 experiment-aware 诊断；
  它不是 ADR 或最终 API 契约。
- `notes/design/metric_execution.md`：从已退役旧工作笔记中保留的 Metric formula facade、
  执行路由和 MetricResult 下钻线索；只在进入接口与执行设计时读取，不是当前 API 契约。
- `notes/design/diagnostics_metrics_backlog.md`：从旧探索脚本中保留下来的候选诊断指标与迁移
  备忘，不是当前指标契约。
- `notes/references/graph_diagnostics_literature.md`：图诊断论文、论文直接结论、项目启发和
  适用限制的临时文献地图。
- `notes/references/graph_diagnostics_libraries.md`：图算法、profiling、图比较、split 检查和
  可视分析工具的临时软件版图。

## 架构决策

- `adr/README.md`：ADR 的编号、状态、不可变性和修订规则。
- `adr/`：Architecture Decision Records，保存重要决定在形成时面对的问题、推导和取舍。

ADR 是有时间性的决策记录，不是当前完整架构的唯一说明书。已接受 ADR 的原始问题、推导和
决定原则上保留；如果后续决定改变了原问题的答案，应新增 ADR，并在旧 ADR 顶部标明取代或
修订关系，而不是把新模型回填进旧正文。当前应遵守的完整架构由本页“当前入口”列出的
living docs（持续维护的当前文档）和仍有效的最新 ADR 共同表达。

建议优先阅读：

- `adr/README.md`
- `architecture/decision_map.md` 中与当前问题相关的决定及其 owning ADR

## 阅读原则

1. 当前执行主线以 `current_focus.md` 为准；未来能力以 `roadmap.md` 为准；当前可确认的具体缺口以 `implementation_gaps.md` 为准。
2. 已退出活跃工作的过程由 git 历史保存，不在当前导航中保留重复快照。
3. 如果发现术语冲突，优先更新 `glossary.md`；如果当前架构边界变化，更新 owning living doc；如果这项变化改变了已接受的决定，新增 ADR 并标记旧 ADR 的状态，不重写旧 ADR 正文。
4. 如果同一条设计动机跨多个 ADR 反复出现，优先沉淀到 `architecture/design_principles.md`，再从具体 ADR 指回该原则。

## 文档同步节奏

一次设计记录默认只完成最小权威闭环：保存完整决定的 ADR 或 owning living doc、被取代 ADR
顶部的状态 / 指针、`architecture/decision_map.md` 的短索引，以及仍在直接依赖该决定的活跃设计
记录。核心术语含义改变时，还应同步 `glossary.md`，或至少留下明确的 supersession 指针。

Glossary 保存当前定义。具有 ADR 决定历史的简单术语只需指向 owning ADR；经过多个 ADR 实质
演进的核心概念还应保存最小 decision lineage，按时间顺序列出引入、正式定义、修订、取代或
显著强化语义的里程碑，不收集普通提及。相邻的新旧 ADR 应通过 amended / superseded 指针双向
可达；Decision Map 只索引当前 owner 与主要决定链，不复制完整历史。

次要叙述性文档可以暂时落后，但不得静默保留与最新决定相反的当前答案。全局措辞同步留到根
抽象整体稳定、即将进入 API / 实现、准备重要 milestone，或明确开展一致性审查时集中完成。
ADR 的历史正文可以保留旧模型；当前权威文档之间不能在 Computation identity、Scope、Audit
ownership、leakage 或 exporter 输入边界上长期并存冲突答案。
