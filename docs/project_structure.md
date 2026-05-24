# HelixPipe 项目结构与演进边界

> 当前结构目标：HelixPipe 首先是一个 data-centric 的异构图数据编译、验证、诊断与导出框架。模型训练层未来可以继续接入，但它不应该成为当前项目结构的中心。

---

## 总体定位

```text
HelixPipe/
├── src/
│   ├── helixpipe/            # 图数据编译、验证、诊断、导出主包
│   └── helixlib/             # 跨项目复用的轻量基础设施
├── conf/                     # Hydra 配置树，也是用户的主要声明式控制面
├── tests/                    # 单元测试、集成测试、小型可追踪 fixture
├── docs/                     # ADR、术语表、路线图、问题记录
├── data/                     # 本地真实数据，不进 git
└── analysis_outputs/         # 生成的诊断/分析输出，不进 git
```

HelixPipe 的主流程可以理解为：

```text
用户科研数据
  -> 标准化 entities 与 relation records
  -> 经过验证和路由的 resolved edges / physical graph
  -> split-aware 的 task edges 与标签产物
  -> 图结构诊断与质量报告
  -> 面向 ML/GNN 的导出结果
```

这意味着项目的核心不是“训练一个特定模型”，而是把杂乱、来源不同、语义不完全统一的科研数据，编译成可检查、可切分、可复用、可导出的异构图资产。

---

## `src/helixpipe/`

`helixpipe` 是主包。它应该尽量保持 model-agnostic，重点负责数据接入、实体/节点注册、relation record 管理、图构建、诊断、切分与导出。

```text
helixpipe/
├── configs/                  # 结构化配置 schema
├── data_processing/
│   ├── datasets/             # Processor：把外部数据接入 canonical schema
│   └── services/             # IDMapper、InteractionStore、Splitter 等核心服务
├── diagnostics/              # 一等诊断模块：metrics、reports、renderers、plotting
├── features/                 # 节点特征抽取与特征产物管理
├── pipelines/                # 主流程编排
├── analysis/                 # 一次性分析入口；可复用逻辑应沉淀到 diagnostics
├── utils/
├── data_loader_strategy.py
├── run.py
└── typing.py
```

### 核心服务

- `IDMapper`：节点身份、同义名、类型、LogicID 的单一事实来源。它管理的是实体身份到图节点身份的编译过程。
- `InteractionStore`：规范化关系记录集合的仓库。它管理 relation records / edge facts，并提供过滤、采样、差集、合并等图数据变换能力。`InteractionStore` 是历史命名，概念上更接近 `RelationRecordStore`。
- `SelectorExecutor`：执行声明式 selector，让用户不需要写很多过程式代码也能精细控制节点与边集合。
- `DataSplitter`：负责任务切分、泄漏控制、训练图与标签图的分离。
- `HeteroGraphBuilder`：把经过验证和切分的 store/materialized data 构造成下游图产物。
- `LabelGenerator`：生成监督学习所需的正负样本与标签产物。

### 边数据流

HelixPipe 的边数据流应理解为三个阶段：

```text
RelationRecord -> ResolvedEdge -> TaskEdge
```

含义分别是：

- `RelationRecord`：数据事实层。它记录某个数据源或派生函数给出的关系事实，包含两端 ID、两端类型、`BaseRelation`、`source_dataset`、`raw_score` 等信息。
- `ResolvedEdge`：物理图语义层。它在 relation record 基础上增加图内节点 ID、`EdgeType`、方向、归一化策略、标准化 `score`、`resolution_status` 和 `drop_reason`。
- `TaskEdge`：任务语义层。它在 resolved edge 基础上增加 fold、split、usage role、label、negative sampling 等任务信息。

原则上，边信息应该单向增量，不应无声丢弃。没有进入下一阶段的记录应尽量保留可追踪状态，例如：

```text
resolution_status = dropped
drop_reason = invalid_target_node
```

这里的“保留”主要指进入 diagnostics / audit sidecar，而不是让失败数据继续污染主数据流。主流程只把仍可继续构图的数据传入下一阶段；每个小阶段应把被过滤或丢弃的数据汇总成 audit summary、可选 samples 或可选 full dump，然后从主路径移除。

长期建议为 `RelationRecord` 增加稳定的 `record_id`，让一条关系记录能跨阶段追踪：

```text
record_id -> resolved edge -> task edge / label / exported edge
```

这会让关系记录和节点一样拥有独立生命周期。它不改变“先验证 entity/node，再过滤 relation record，再做 edge ontology 路由，再做 task split”的编译顺序。

当前实现中，部分 edge routing 逻辑仍在 `GraphBuilder` 内。长期目标是抽出共享的 `EdgeResolver`，让 diagnostics、GraphBuilder 和 exporter 使用同一套 `RelationRecord -> ResolvedEdge` 语义。

### 输出契约

当前 DTI reference workflow 至少应稳定产出以下文件：

- `nodes.csv`：节点元数据，包括 LogicID、节点类型、原始 ID、来源信息等。
- `node_features.npy`：按 `nodes.csv` 顺序排列的节点特征矩阵。
- graph CSV：训练图边列表，至少包含 source、target、edge type；对于可解释和诊断任务，应保留 `source_dataset` 和 `score`。
- label CSV：监督任务标签，至少包含 source、target、label。
- diagnostics report：图规模、节点/边类型分布、关系分布、连通性、度分布、split 后泄漏风险等 insight。

边级 provenance 是 HelixPipe 的重要数据契约之一。真实数据源产生的边应该尽量保留 `source_dataset`；相似性、诊断派生或算法派生的边应使用明确的派生来源标记，例如 `computed_from_{function_name}`，而不是静默混入原始事实边。

score provenance 与 source provenance 是两件事。`source_dataset` 应描述数据或派生边的来源；归一化来源应由 `normalization_strategy` / `normalization_params` 等字段描述，不应合并进 `score` 列名或 `source_dataset`。

### `diagnostics`

图诊断逻辑应该沉淀为可复用的 diagnostics 核心模块，而不是长期停留在一次性分析脚本里。旧探索脚本中的有价值指标已整理到 `docs/diagnostics_metrics_backlog.md`，后续按优先级迁移为可测试 metric。

```text
helixpipe/diagnostics/
├── context.py                # DiagnosticContext：统一持有图、配置、IDMapper 等上下文
├── audit.py                  # DiagnosticAudit / DropEvent：阶段审计和丢弃原因汇总
├── metrics.py                # 可组合的图指标函数
├── packs.py                  # DiagnosticPack：按阶段/详细度组合指标与检查
├── checks.py                 # 诊断规则：基于 audit/metrics 给出 warning/error
├── report.py                 # MetricResult / DiagnosticReport 等结构化结果
├── renderers.py              # Markdown / JSON / HTML 等输出渲染
└── plot_utils.py             # 通用静态图片生成工具
```

脚本层应该逐渐变薄，只负责加载配置、调用 diagnostics API、写出报告；真正的数学定义和数据访问逻辑应该进入可测试的核心函数。

diagnostics 的内部语义应分为三层：

- audit：记录数据编译过程中的 kept/dropped/change summary。
- profiling / metrics：计算当前 record、edge 或 graph 的统计画像。
- checks：基于 audit 和 metrics 给出潜在问题提示。

当前 MVP 不需要一次性实现完整 checks；先把 audit/profiling 的接口和报告结构做稳。

报告展示层短期应保持克制。可以由 renderer 临时提取少量关键字段形成轻量 overview，但不要过早固化复杂的 report-level executive summary 模型；正式 summary 应等 audit、packs 和 checks 的信息来源稳定后再设计。

diagnostics 应按边数据阶段分层：

- RelationRecord 层：做轻量输入质量和编译损耗统计，例如 source_dataset 分布、BaseRelation 分布、raw_score 缺失率、无法进入 ResolvedEdge 的数量与原因。
- ResolvedEdge 层：做主要 physical graph 统计，例如 edge_type 分布、节点/边规模、连通性、度分布、score 分布、数据源到 edge_type 的贡献。
- TaskEdge 层：做 split 和任务正确性检查，例如泄漏、cold-start、正负样本比例、fold 分布稳定性。

每个 pipeline 小阶段都可以至少产出 basic audit pack，例如 processor、validation、normalization、relation filter、edge resolution、task split。更重的领域特定 pack 应按配置启用，避免 diagnostics 变成另一个不可控主流程。

---

## `src/helixlib/`

`helixlib` 是轻量基础设施包，应该保持 domain-light。它可以容纳：

- 路径管理
- cache 辅助工具
- 配置加载工具
- 可复现实验相关工具
- 与具体 DTI/生信语义无关的通用函数

如果某个工具依赖具体图 schema、节点类型、关系类型或科研任务语义，它更适合留在 `helixpipe`。

---

## `conf/`

`conf/` 不只是内部配置目录，而是 HelixPipe 的主要用户接口之一。用户应该能通过配置声明数据来源、过滤策略、图构建策略、切分策略、诊断策略和导出策略。

```text
conf/
├── config.yaml               # 主入口配置
├── data_structure/           # 原始数据/规范化数据 schema 与文件布局
├── data_params/              # 过滤、采样、特征、数据源参数
├── dataset_collection/       # 主数据集与辅助数据集 recipe
├── relations/                # 关系开关与关系 preset
├── training/                 # split/task 相关配置
├── validators/               # 验证规则配置
├── analysis/                 # 诊断与报告配置
└── experiment/               # 实验级 override
```

长期方向：

- DTI 应作为一个 reference recipe，而不是写死在框架核心里。
- Processor、Validator、Diagnostic Metric、Exporter、Task Spec 都应该逐渐成为清晰的扩展点。
- Filter rule、Normalizer、EdgeResolver 和 DiagnosticPack 也应该逐渐成为清晰的扩展点，并能注册结构化 `drop_reason` / `DropEvent` 元信息。
- 当前 `StructureProvider` 应理解为 DTI-specific enrichment provider。长期应抽象为可注册的 Entity Enrichment Provider，让用户能接入自己的外部 API、本地数据库或属性补全脚本。
- 配置应该表达“用户想要什么图”，核心代码负责稳定地把它编译出来。

---

## `tests/`

测试数据应该小、合成、可追踪。真实大数据、下载数据、生成缓存、特征张量和分析输出不应该进入 git。

```text
tests/
├── data_processing/
├── pipelines/
├── fixtures/
│   └── mini_dti/             # 当前小型 DTI fixture；如果体积小，可以追踪
└── fixture_scripts/          # 可选的 fixture 生成/再生成脚本
```

`tests/fixtures/mini_dti/` 如果是为了让 pipeline smoke test 在干净 worktree 中稳定运行，就应该进入 git；如果它未来变成较大的真实数据副本，则应改为符号链接、本地说明或下载脚本。

`tests/fixture_scripts/` 只记录 fixture 的生成方式，不应该成为测试运行前的必需步骤。测试应该直接消费已经生成并追踪的小型 fixture。

---

## `docs/`

```text
docs/
├── README.md                 # 文档入口和阅读顺序
├── adr/                      # 架构决策记录
├── archive/                  # 历史审计、旧计划等归档材料
├── risks/                    # 模型/论文/应用层风险备忘
├── assets/                   # 文档图片和图示资源
├── glossary.md               # 术语契约：entity/node/RelationRecord/EdgeType 等
├── current_week_plan.md      # 当前一周执行计划
├── known_issues.md           # 当前仍然需要处理的问题
├── roadmap.md                # 阶段性路线图
└── project_structure.md      # 本文件
```

文档的优先级应该是：

1. 固定术语边界，尤其是 `entity`、`node`、`RelationRecord`、`BaseRelation`、`EdgeType`、`physical graph`、`task graph`。
2. 说明扩展点，让未来用户知道如何接入自己的数据、指标、导出器和任务。
3. 保留 ADR，记录为什么做某个架构选择，而不只是记录最终结果。
4. 把历史 bug 审计与当前路线图分开，避免旧问题和新计划混在一起。

---

## 当前不再采用的结构假设

早期文档曾经把一个独立的 `helixmodel` sibling package 作为近期中心目标。这不再符合当前阶段的计划。

当前更合理的边界是：

- `helixpipe` 先把数据编译、图控制、诊断和导出做好。
- 模型训练层可以作为未来 exporter/task layer 的消费者存在。
- 如果以后确实需要独立训练包，可以在已有数据契约稳定后再拆分，而不是现在让训练包牵引主架构。

换句话说，HelixPipe 的近期中心不是“模型框架”，而是“科研异构图的数据编译器与诊断工作台”。
