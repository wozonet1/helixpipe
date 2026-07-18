# HelixPipe 文档入口

> 给维护者、协作者和 agent 的阅读顺序：先读当前文档，再读 ADR，最后才读历史归档。

---

## 当前入口

- `project_structure.md`：当前仓库布局与代码放置规则；不重复术语、架构推导或历史迁移。
- `current_focus.md`：当前正在推进的主线、下一组问题和最近 checkpoint 条件。
- `research_positioning.md`：HelixPipe 的科研定位、生态位和长期愿景，不承担工程契约。
- `roadmap.md`：尚未进入当前主线的未来能力与依赖顺序。
- `implementation_gaps.md`：当前接受范围内，已有实现证据支持但尚未闭合的具体差距。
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

## 风险备忘

- `risks/model_risks.md`：HGT + alpha-entmax 可解释 DTI 模型方向的技术风险备忘。它偏模型与论文论证，不是 HelixPipe core 的当前任务入口。

## 历史归档

- `archive/bug_audit.md`：2026-05-11 的数据引擎正确性审计，保留原始分析和修复记录。
- `archive/weekly_plan.md`：2026-05-11 到 2026-05-12 的历史周计划，已经不符合当前项目目标，只保留背景价值。

## 阅读原则

1. 当前执行主线以 `current_focus.md` 为准；未来能力以 `roadmap.md` 为准；当前可确认的具体缺口以 `implementation_gaps.md` 为准。
2. 历史归档只用于理解上下文，不应直接作为当前任务列表。
3. 如果发现术语冲突，优先更新 `glossary.md`；如果当前架构边界变化，更新 owning living doc；如果这项变化改变了已接受的决定，新增 ADR 并标记旧 ADR 的状态，不重写旧 ADR 正文。
4. 如果同一条设计动机跨多个 ADR 反复出现，优先沉淀到 `architecture/design_principles.md`，再从具体 ADR 指回该原则。
