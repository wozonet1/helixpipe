# Review Ledger

> 工作台文件：用于跟踪当前 diff 审查主线和临时停车场。稳定结论应沉淀到
> `docs/glossary.md`、`docs/project_structure.md`、ADR 或 `docs/current_week_plan.md`；
> 本文件可以在一轮工作完成后清空或归档。

## 当前审查

- 范围：审查研究子图候选与冻结、GraphViewDefinition、FoldPlan、声明式查询语言方向及其
  定位 / 原则 / 旧文档一致性修订。
- 当前阶段：仅文档设计；尚未修改实现文件。
- Processor：继续推迟，不进入本轮范围。
- `split_records` fold-scoped AuditFact：已取消。research-scope selection 与 fold visibility 进入
  manifest / provenance / Metrics，不写成 data-change AuditFact。
- 提交状态：尚未提交，等待维护者逐文件审查。
- 文档校验：提交前运行 `git diff --check` 和全仓冲突引用搜索。

## Review mainline

1. 研究子图候选、增强感知检查、用户选择和冻结边界是否准确。
2. GraphViewDefinition、FoldPlan、Selector、Registry / Ontology 与后端查询的责任是否准确。
3. fold 角色与可见性是否应收束为一个完整动作，而不是旧三个 component 的固定链条。
4. 研究定位与 design principles 是否只提炼长期边界，没有复制过多接口细节。
5. 旧 ADR、glossary、project structure 和 current week plan 是否清楚区分历史实现与未来方向。

## 当前文件检查清单

- [ ] [AGENTS.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/AGENTS.md)
  - 增加通俗中文、术语解释和遇到实质歧义时先澄清的协作规则。
- [ ] [docs/adr/018-research-subgraph-candidates-and-freeze.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/adr/018-research-subgraph-candidates-and-freeze.md)
  - 新增候选研究子图、增强感知检查、用户选择、科研主张范围和冻结边界。
- [ ] [docs/adr/019-unified-semantic-view-and-action-boundary.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/adr/019-unified-semantic-view-and-action-boundary.md)
  - 记录 GraphViewDefinition、统一只读 View、FoldPlan、Registry / Ontology 驱动 DSL、储存解耦与动作写入边界。
- [ ] [docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md)
  - 保留 protocol / fold / leakage 结论，标明旧三个 split component 分解被 ADR-019 取代。
- [ ] [docs/adr/016-policy-computation-and-auditable-action-ownership.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/adr/016-policy-computation-and-auditable-action-ownership.md)
  - 保留完整动作与 capability 边界，标明旧 split 当前落点被 ADR-019 取代。
- [ ] [docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md)
  - 正式拥有 Computation / Hub 身份、Result 分层、lazy logical hashing 与 checkpoint 边界。
- [ ] [docs/decision_map.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/decision_map.md)
  - 更新 D09，新增 D16 研究子图决策和 D17 统一 View 决策。
- [ ] [docs/design_principles.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/design_principles.md)
  - 新增逻辑语义先于物理储存、便利声明编译为不可变计划，并扩充框架级查询原则。
- [ ] [docs/research_positioning.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/research_positioning.md)
  - 解释 HelixPipe 作为实验编译工具链的前端、中间表示、后端与目标输出。
- [ ] [docs/glossary.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/glossary.md)
  - 新增 Research Subgraph、GraphViewDefinition、FoldPlan，并修正旧 split component 语义。
- [ ] [docs/current_week_plan.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/current_week_plan.md)
  - 增加 2026-07-13 架构覆盖说明，推迟 split facts、旧 split 迁移和 Processor。
- [ ] [docs/project_structure.md](/e/zhucj/helixpipe_all/graph-diagnostics-design/docs/project_structure.md)
  - 保留当前目录事实，同时说明旧 task_graph_split 布局不再定义未来语义。

## 已审结论

- [x] 物理图保存全局可信事实；研究子图是封闭实验范围，未选中不等于无效。
- [x] 采样可以产生多个候选并在报告后暂停，等待用户选择，再冻结正式研究子图。
- [x] 当前条件性增益验证可以选择增强条件较强但结构健康的候选；结论不能冒充现实平均收益。
- [x] 正式无增强 / 有增强比较共享同一个冻结研究子图。
- [x] GraphViewDefinition 是不可变的全局有条件读定义；component 拥有策略、迭代、计算和写入。
- [x] 外部 YAML / preset 先展开为不可变 split / visibility policy 与 PipelineDefinition，后续
  component 不重新解释原始协议。
- [x] 同一个 FoldTaskGraphPipelineDefinition 按 fold_key 建立独立 per-fold computations；FoldPlan
  只以 keyed parallel hub 组织 children，不内嵌 fold 内命名 GraphViewDefinition。
- [x] Selector 字段逻辑和 View 集合组合长期由 Registry / Ontology 驱动的有类型 DSL 支持。
- [x] fold 角色与模型可见性属于一个完整动作；旧三个 split 对象是待迁移实现，不是未来固定边界。
- [x] Audit 是观察与解释系统，不是算法控制面；正常候选、统计和图数据属于实验产物。

## 待定设计问题

- [x] FoldPlan 本身就是组织 per-fold PipelineComputations 的 parallel dependency hub；跨 fold
  约束与汇总由独立 diagnostics / MetricComputation 表达，不成为 FoldPlan Result。
- [x] Metric 是只读计算机械能力；Diagnostics 是 QueryView / Metric 最终停在观察结果的工作流。
  Component 若消费 MetricComputation 并改变主干，该 Metric 属于 policy evidence，而不是最终
  Diagnostics；不再使用“叶子 Computation”作为对象类别。
- [ ] GraphViewDefinition 的最小 Python 字段、GraphViewResult / GraphViewArtifact 和组合 API。
- [ ] Relation 集合默认按原始关系事实还是规范关系判断身份。
- [ ] 未知字段值的取反语义和 Ontology 子类型默认展开规则。
- [ ] FoldPlan 预览、用户确认、冻结和恢复的具体生命周期接口。

## Parking lot

- [x] `split_records` fold-scoped AuditFact：已取消；旧 split 代码迁移继续推迟。
- [ ] Processor 的 step/component 化与 source-facing audit。
- [ ] 完整 View DSL、Registry / Ontology API 和 SQL 后端。
- [ ] Python 3.10 / 3.11 升级评估。
