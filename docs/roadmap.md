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
- Diagnostics 核心化：形成 `DiagnosticContext`、`MetricResult`、`DiagnosticReport`、renderer 等稳定抽象，并只读消费需要的 `AuditLedger` projection。
- DiagnosticPack 分层：按 diagnostics target 和 detail level 组合 metrics；warning rule 先作为带 `warnings` / `severity` 的 metric 实现，避免过早引入独立 checks 系统。
- Filter rule / Normalizer 插件化：让用户可以注册自己的清洗、过滤和分数变换逻辑，并声明结构化 `AuditFact` event / condition / detail 契约。
- Exporter 明确化：至少支持面向 PyG/张量训练的稳定导出契约。
- Baseline exporter 原则稳定化：HelixPipe 负责研究对象与评估协议，baseline adapter 只做格式翻译；CV1/CV2/CV3、负采样、train/val/test fold、泄漏控制和 node ID 映射应由 HelixPipe 统一产出，详见 `baseline_export_principles.md`。
- Task Spec 初步明确：把 link prediction、cold-start split、evaluation scope 等任务语义从散落配置中整理出来。
- Provenance 契约稳定化：明确哪些输出必须保留 `source_dataset`、哪些派生关系用 `computed_from_{function_name}` 这类可追踪来源标记。
- Score 契约稳定化：明确每类 `EdgeType` / `BaseRelation` 的 `score` 含义、范围、是否归一化、缺失值策略。
- EdgeResolver 抽象：把 `RelationRecord -> ResolvedEdge` 的路由、合法性、方向和归一化策略选择从 GraphBuilder 中抽出，供 diagnostics、GraphBuilder、exporter 共享。
- `record_id` 追踪：为 relation record 增加稳定身份，让 drop reason、resolved edge、task edge 和 exported edge 能追溯到同一条原始/规范化关系记录。
- Diagnostics target 分层：RelationRecord / Entity 编译过程主要由 audit 解释，不默认作为独立 diagnostics target；PhysicalGraph 做核心图结构诊断，FrozenResearchGraph 的 base / augmented visibility branches 做增强对比诊断，per-fold TaskGraph 做 split/leakage 诊断。
- PhysicalGraph 不变量：进入 finalized physical graph 的事实边不应再被后续 step 判定 invalid 或 drop；后续只能产生 augmented view、task view、mask、split、label 或 export view。
- Diagnostics 报告展示：短期先做好 Markdown/JSON、plots、table preview、reference artifacts 和轻量 overview；正式 executive summary / finding 抽象等 audit、packs 和 warning metrics 稳定后再定型。
- 数据编译可观测性：processor、validation、normalization、relation filter、edge resolution 等
  data-affecting Components 产出 record-level `AuditFact`；主数据流只传递 kept/output data，失败
  数据通过 ledger projection、sample 或 full dump 解释。研究子图选择与 task split visibility
  进入 manifest / provenance / Metrics，不写成 data-change AuditFact。
- Audit 契约稳定化：使用 `AuditLedger` 保存 run-level facts，以 `data_layer -> pipeline_step -> component` 坐标组织 component-authored `AuditFact`；counts、samples、overview 和 report sections 由只读 projection 生成。
- Audit reason schema：核心组件和用户注册的 data-affecting Components 使用稳定 event /
  condition codes，并能声明 component-scoped detail schema；只有真实插件需求证明必要时，才重审
  是否建立独立 `DropReasonSpec` registry。

阶段产物：

- DTI 作为官方 reference recipe。
- 至少一个非 DTI 或弱 DTI 的小型示例，证明框架不是完全写死的。
- 用户能通过“写 Processor + 写配置 + 选 diagnostics/exporter”的方式完成一个新图数据接入。
- 从旧探索脚本整理出的 diagnostics 指标按 `notes/design/diagnostics_metrics_backlog.md` 逐步迁移，优先补 relation-level degree health、multiplex redundancy 和 source entropy bias。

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

### 已确认的长期能力方向

以下方向来自 ADR-017 之后对扩展边界的进一步讨论。它们已经被认为与 HelixPipe 的长期定位
一致，但不是当前 diagnostics MVP 的实现承诺。具体接口、后端和排期仍需由真实 workload 验证。

#### Feature provenance 与用户声明的可见性

预训练 embedding、外部 feature、GO / KG-derived feature 和相似度矩阵都属于模型可见的数据
条件。HelixPipe 不替研究者断言某个预训练资源在所有科研语境中都安全，而应逐步提供：

- feature / embedding 的 source inputs、family、模型或资源版本、生成策略与风险说明；
- protocol / fold / cold-start / temporal 条件下的用户声明 visibility policy；
- framework-enforced 的可见性执行；
- per-fold manifest / provenance 与 diagnostics 中的实际可见资产记录；
- feature-level ablation 和 `user_review_required` 风险标记。

长期原则是：

```text
user-declared, framework-enforced, provenance-recorded
```

#### Task recipe 与显式 policy compilation

异构关系在不同任务中可能分别承担 label、context、augmentation、membership、similarity、
evidence 或潜在 shortcut 角色。该角色不应固化为全局 ontology 字段。

长期可以提供 task recipe / preset，把高层科研意图编译成显式底层配置，例如：

- `evaluation_scope`
- `pool_scope`
- background / leakage policy
- feature visibility policy
- derived-view recipes
- exporter settings
- diagnostics checks

底层 config 仍是权威、可审查、可复现的输入；recipe 只是更友好的入口。编译结果必须进入
manifest，不能成为不可追踪的隐式行为。

#### Schema-derived / metapath Views

部分异构图模型不直接消费完整 task graph，而需要 schema-level path template 形成的派生视图，
例如：

```text
protein -> GO_term -> protein
drug -> protein -> GO_term -> protein
drug -> disease -> gene/protein
```

同一 recipe 可能产出 weighted edge list、adjacency matrix、random-walk corpus、typed subgraph、
feature aggregation 或 exporter-only projection。长期 View 扩展面应允许插件声明 derived relation
schema、source View、visibility 条件、threshold / top-k / degree cap 与 provenance；具体
materializer 不应由各 exporter 私自实现。

这一方向需要在 fold visibility 之后执行，并防止高频 GO term、hub node 或高阶路径造成组合爆炸。

#### 本地表式查询后端

`AuditFact`、relation records、resolved edges、fold-visible edges、MetricResult tables 和 derived
View materializations 都可以自然投影为表。DuckDB 是当前值得验证的本地分析后端候选，可用于：

- audit / fact query；
- relation / edge filtering、join 和 aggregation；
- fold-visible View 查询；
- resource contribution 与 diagnostics tables；
- join-based metapath materialization；
- CSV / Parquet checkpoint 的本地可复现查询。

DuckDB 不是 GNN 训练后端，也不是已经确定的基础依赖。长期应先定义 backend protocol，使业务层
不依赖具体 SQL 产品；只有真实原型证明收益后再决定默认后端。PyG / DGL / sparse tensor /
GraphBLAS 等仍负责训练或通用图计算机械能力。

#### 下游 diagnostics target 的渐进扩展

RelationRecord / Entity 编译过程主要由 Audit 解释，不为了层级对称强行增加 diagnostics target。
Diagnostics 从已经成立的图或训练产物开始按需扩展：

- `PhysicalGraphDiagnostics`：事实图的规模、类型、degree、component、source contribution；
- FrozenResearchGraph base / augmented branch diagnostics：增强覆盖、edge explosion、hub
  broadcast、source dominance；
- per-fold TaskGraph diagnostics：split、label/background visibility、leakage 与 shortcut 风险；
- Sampling diagnostics：正负样本分布、conflict、false-negative risk 与 entity coverage；
- Context/Subgraph diagnostics：模型上下文的 size、relation、anchor connectivity 和 hub budget。

动作本身仍由 Component / policy / sampler 拥有。Diagnostics 只读观察产物；若系统需要依据
Metric evidence 自动 reject、resample 或 fail，应由 owning Component 显式推进主干。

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
