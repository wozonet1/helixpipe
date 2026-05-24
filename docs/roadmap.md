# HelixPipe 阶段路线图

> 本路线图服务于当前目标：先把 DTI reference workflow 跑稳，再把可泛化的异构图数据框架能力逐步抽出来。

---

## 当前阶段：DTI 工作流跑通与诊断 MVP

目标：让 HelixPipe 在当前 DTI 场景下形成一个可信的 alpha 基线。

重点任务：

- 跑通 `tests/fixtures/mini_dti/` 对应的 pipeline smoke test。
- 完成 diagnostics MVP，至少能产出节点/边规模、类型分布、关系分布、连通性、度分布、source contribution 等基础 insight，并为后续 kept/dropped audit 留好接口。
- 建立 `glossary.md`，固定 `entity`、`node`、`RelationRecord`、`BaseRelation`、`EdgeType`、`physical graph`、`task graph` 等术语。
- 把核心已知问题收敛到 `known_issues.md`，不再依赖旧的 `archive/bug_audit.md` 作为当前任务入口。
- 更新 README 或最小用户指南，说明如何从配置运行一次 DTI pipeline。

阶段产物：

- 一个能在小型 fixture 上稳定运行的 DTI reference recipe。
- 一份可读的诊断报告。
- 一组能保护核心数据契约的测试。

### 当前阶段验收清单

从旧版 `archive/weekly_plan.md` 中保留下来的有效验收点如下。它们比“按天完成”更重要：

- `tests/fixtures/mini_dti/` 能跑通 DTI + BRENDA 辅助数据的 pipeline smoke test。
- `tests/fixtures/mini_dti/` 能跑通包含 STRING PPI 的 pipeline smoke test。
- 图输出中能看到 `protein_protein_association` 这类 PPI 边。
- 图输出保留边级 provenance，例如 `source_dataset`。
- 如果关系本身有置信度或强度，图输出应保留 `score`，例如 STRING `combined_score` 归一化结果、相似性边的 cosine score。
- `nodes.csv`、`node_features.npy`、graph CSV、label CSV 这些产物能被下游模型或分析脚本稳定消费。
- 冷启动或评估切分后，需要能检查训练图中没有 evaluable relation record / edge 泄漏。
- 在小型真实数据上跑一次 DTI + PPI，确认图规模、节点数、边数、关系分布处在合理范围内。

---

## 考研碎片时间阶段：低风险加固

目标：用碎片时间做不会大规模打断主架构的工作。

适合任务：

- 补文档：术语表、配置说明、Processor 接入说明、diagnostics 指标说明。
- 补小测试：ID 规范化、多节点类型、selector 边界、空图/空 split 场景。
- 清理命名：确保对外 API 使用稳定命名，不保留无必要的旧 alias。
- 梳理 ADR：记录关键架构决策，尤其是为什么采用 `IDMapper + InteractionStore + SelectorExecutor` 这条路线。

不适合任务：

- 大规模底层引擎替换。
- 过早引入复杂插件系统。
- 在核心数据契约不稳时拆出新的模型训练包。

---

## Alpha 阶段：从 DTI 工具变成泛化框架雏形

目标：让外部用户不仅能跑你的 DTI 数据，也能比较自然地接入自己的异构图数据。

重点任务：

- Processor 接入面稳定化：提供模板、最小接口说明、示例数据集。
- Entity enrichment provider 抽象：把当前 DTI-specific `StructureProvider` 逐步转为可注册属性补全机制，支持用户接入自己的 API、本地库或外部脚本。
- Validator 插件化：把 DTI/source-specific 规则从核心 validator 中分离出来。
- Diagnostics 核心化：形成 `DiagnosticContext`、`DiagnosticAudit`、`MetricResult`、`DiagnosticReport`、renderer 等稳定抽象。
- DiagnosticPack 分层：按 stage 和 detail level 组合 audit、profiling 和 checks，避免把诊断逻辑写成一次性分析脚本。
- Filter rule / Normalizer 插件化：让用户可以注册自己的清洗、过滤和分数变换逻辑，并提供结构化 `drop_reason` / `DropEvent` 元信息。
- Exporter 明确化：至少支持面向 PyG/张量训练的稳定导出契约。
- Task Spec 初步明确：把 link prediction、cold-start split、evaluation scope 等任务语义从散落配置中整理出来。
- Provenance 契约稳定化：明确哪些输出必须保留 `source_dataset`、哪些派生关系用 `computed_from_{function_name}` 这类可追踪来源标记。
- Score 契约稳定化：明确每类 `EdgeType` / `BaseRelation` 的 `score` 含义、范围、是否归一化、缺失值策略。
- EdgeResolver 抽象：把 `RelationRecord -> ResolvedEdge` 的路由、合法性、方向和归一化策略选择从 GraphBuilder 中抽出，供 diagnostics、GraphBuilder、exporter 共享。
- `record_id` 追踪：为 relation record 增加稳定身份，让 drop reason、resolved edge、task edge 和 exported edge 能追溯到同一条原始/规范化关系记录。
- Diagnostics 分层：RelationRecord 层做轻量输入质量统计，ResolvedEdge 层做主要 physical graph 统计，TaskEdge 层做 split/leakage 统计。
- Diagnostics 报告展示：短期先做好 Markdown/JSON、plots、table preview、reference artifacts 和轻量 overview；正式 executive summary / finding 抽象等 audit、packs 和 checks 稳定后再定型。
- 数据编译可观测性：processor、validation、normalization、relation filter、edge resolution、task split 等阶段都能至少产出 basic audit summary；主数据流只传递 kept data，失败数据进入 summary/sample/full dump sidecar。

阶段产物：

- DTI 作为官方 reference recipe。
- 至少一个非 DTI 或弱 DTI 的小型示例，证明框架不是完全写死的。
- 用户能通过“写 Processor + 写配置 + 选 diagnostics/exporter”的方式完成一个新图数据接入。
- 从旧探索脚本整理出的 diagnostics 指标按 `diagnostics_metrics_backlog.md` 逐步迁移，优先补 relation-level degree health、multiplex redundancy 和 source entropy bias。

---

## 更长期方向

长期目标不是做一个包罗万象的生态，而是把一个细分但常见的痛点做到清晰：

```text
任意科研异构数据
  -> 声明式接入与清洗
  -> 强可控的节点/边选择
  -> 可检查的数据编译过程与图结构诊断
  -> split-aware 的 ML-ready 图产物
```

优先级应该始终是：

1. 数据契约清楚。
2. 扩展点清楚。
3. 诊断结果可信，且能解释数据是怎样被保留、过滤、路由和切分的。
4. DTI reference workflow 稳定。
5. 性能优化在正确性和接口稳定之后再做。

### 数据规模风险

STRING/PPI 这类辅助数据源可能让图规模急剧膨胀。短期策略不是重写引擎，而是先把数据入口控制好：

- `StringProcessor` 或对应 processor 应支持按 `combined_score` 阈值过滤。
- DTI reference recipe 中应提供保守默认值，例如只取高置信度 PPI。
- diagnostics 报告应能显示每个数据源、每种 `EdgeType` / `BaseRelation` 对节点数和边数的贡献。
- 如果 PPI 边导致图过密，应优先通过配置收紧数据，而不是在模型阶段被动处理。

---

## 暂不作为中心目标

- 暂不把独立模型训练框架作为近期主线。
- 暂不追求覆盖所有图数据库/知识图谱生态。
- 暂不为了“看起来通用”牺牲 DTI reference workflow 的可运行性。
- 暂不为了性能重写底层 pandas 数据结构，除非真实数据规模已经证明它是瓶颈。
