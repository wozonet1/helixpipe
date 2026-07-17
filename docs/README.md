# HelixPipe 文档入口

> 给维护者、协作者和 agent 的阅读顺序：先读当前文档，再读 ADR，最后才读历史归档。

---

## 当前入口

- `project_structure.md`：当前项目结构、包边界、输出契约和近期不再采用的结构假设。
- `current_week_plan.md`：当前一周的执行计划，包含任务量、优先级和验收标准。
- `roadmap.md`：当前阶段、考研碎片时间阶段、Alpha 阶段的路线图。
- `known_issues.md`：当前仍需要处理的问题和风险，按优先级整理。
- `awareness_model.md`：以 biology-aware 事实成立性、experiment-aware 实验有效性、持续服务实验
  的 graph-aware 和横切 computation-aware 推导主要架构边界的根模型。
- `design_principles.md`：跨 ADR 的设计原则，用于解释 HelixPipe 为什么强调语义边界、薄 projection 和 component/action ownership。
- `glossary.md`：术语契约文档，用于固定 `entity`、`node`、`RelationRecord`、`EdgeType` 等核心概念。
- `diagnostics_metrics_backlog.md`：从旧探索脚本中保留下来的图诊断指标迁移计划。
- `baseline_export_principles.md`：外部 baseline 适配原则，固定 HelixPipe 与 NASNet-DTI、DrugBAN 等模型仓库之间的职责边界。

## 架构决策

- `adr/`：Architecture Decision Records，记录重要设计选择及其背景。

建议优先阅读：

- `adr/008-refactor-interaction-managing-with-InteractionStore.md`
- `adr/011-strict-type-system-and-node-ontology.md`

## 风险备忘

- `risks/model_risks.md`：HGT + alpha-entmax 可解释 DTI 模型方向的技术风险备忘。它偏模型与论文论证，不是 HelixPipe core 的当前任务入口。

## 历史归档

- `archive/bug_audit.md`：2026-05-11 的数据引擎正确性审计，保留原始分析和修复记录。
- `archive/weekly_plan.md`：2026-05-11 到 2026-05-12 的历史周计划，已经不符合当前项目目标，只保留背景价值。

## 阅读原则

1. 当前一周执行以 `current_week_plan.md` 为准，长期方向以 `roadmap.md` 和 `known_issues.md` 为准。
2. 历史归档只用于理解上下文，不应直接作为当前任务列表。
3. 如果发现术语冲突，优先更新 `glossary.md`；如果发现架构边界变化，优先更新 `project_structure.md` 或新增 ADR。
4. 如果同一条设计动机跨多个 ADR 反复出现，优先沉淀到 `design_principles.md`，再从具体 ADR 指回该原则。
