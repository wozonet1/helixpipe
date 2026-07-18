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

HelixPipe 的主事实轴应理解为 record / entity / biological semantics，而不是“把所有东西尽快变成图”。Graph 是从这些事实中受控派生出的检查、建模和导出视角：

```text
用户科研数据
  -> 标准化 entities 与 relation records
  -> entity identity / ontology / provenance
  -> resolved edge / physical graph 检查视角
  -> augmented graph / task graph 派生视图
  -> training labels 与面向 ML/GNN 的导出结果
```

这意味着项目的核心不是“训练一个特定模型”，而是把杂乱、来源不同、语义不完全统一的科研数据，编译成可检查、可切分、可复用、可导出的异构图资产。

`resolved edge` / `physical graph` 不应被理解为从此取代 relation records 的主世界；它们是把 record/entity 事实投影到图结构后的受控视角，用于诊断、构建派生边和生成下游图资产。Task graph split 可以合法依赖前面的 entity/source/relation 语义，例如 `pool_scope`、`evaluation_scope`、`source_dataset`、node category 和 leakage policy，而不只是依赖拓扑节点属性。相似性边属于 entity-semantic derived edges：它们不是原始实验事实，但仍然来自可解释的生物学或化学实体相似性，而不是纯粹为了图论结构而生成的边。

---

## `src/helixpipe/`

`helixpipe` 是主包。它应该尽量保持 model-agnostic，重点负责数据接入、实体/节点注册、relation record 管理、图构建、诊断、切分与导出。

```text
helixpipe/
├── configs/                  # 结构化配置 schema
├── data_processing/
│   ├── datasets/             # Processor：把外部数据接入 canonical schema
│   └── services/             # Core Object、Capability、Component 等可复用数据处理能力
├── diagnostics/              # 一等诊断模块：metrics、reports、renderers、plotting
├── features/                 # 节点特征抽取与特征产物管理
├── pipelines/                # 高阶流程编排：数据编译 pipeline 与 diagnostics pipeline
├── analysis/                 # 一次性分析入口；可复用逻辑应沉淀到 diagnostics
├── utils/
├── data_loader_strategy.py
├── run.py
└── typing.py
```

### 数据处理服务分层

`data_processing/services/` 不是单一抽象层。这里会同时出现 `Core Object`、`Capability` 和 `Component`；三者的术语定义以 `docs/glossary.md` 为准。

- `Core Object`：长生命周期、持有状态或身份映射的共享对象，例如 `IDMapper`、`InteractionStore`、`SelectorExecutor`、`StructureProvider`。它们通常是 component / step 的依赖或产物，不默认 author `AuditFact`。
- `Capability`：可复用的底层能力，例如分子属性计算、SMILES / protein sequence 验证、UniProt accession 格式检查、graph context 转换。它们供 component 调用，默认不承担 audit 责任。
- `Component`：面向一个完整动作责任来源的业务处理单元，例如 `MoleculeEntityValidator`、
  `ProteinEntityValidator`，以及未来统一拥有 fold 角色与可见性分配的动作组件。从这一层开始
  可以返回领域产物和 record-level `AuditFact`。

`datasets/Processor` 语义上也是 component：它负责 source ingestion，把外部 raw source 转成 canonical records，仍处在 record / 生物语义视角内，应该可审计。它之所以可以独立成 ingestion / source-facing 区域，是因为用户更可能直接新增或修改 processor，并且 processor 需要面对外部 schema、provenance 和数据源版本。

`exporters/` 与 data compilation component 不同。Exporter 是外部接口 / artifact adapter，负责把
已经确定的 split、node mapping、label、graph 和 manifest 翻译成 baseline 或下游格式。它可以
记录 export manifest 和 artifact metadata，但默认不追加 data-change AuditFact。source record 若被
data-affecting processor、validator、resolver 或 sampler 真正排除或改变，由 owning Component
author AuditFact；正常 research-scope selection 和 fold visibility 进入 manifest / provenance /
Metrics，不由 exporter 或 splitter 伪装成 drop audit。

当前第一阶段先收拢 entity validation 相关文件：

```text
data_processing/services/
├── capabilities/
│   ├── molecular_properties.py
│   ├── structure_validation.py
│   └── id_validation.py
├── components/
│   ├── entity_validation.py
│   └── task_graph_split/
│       ├── partitioner.py
│       ├── label_splitter.py
│       └── background_leakage.py
```

`TaskRecordPartitioner`、`EvaluableLabelSplitter`、`BackgroundLeakageFilter` 已迁入
`services/components/task_graph_split/`。entity validation / structure validation /
ID validation 的旧兼容 re-export 已移除，新代码应直接使用 `components/` 与
`capabilities/` 路径。core objects 仍保留在 `services/` 外层；
不要在 drive-by 目录整理中移动 `IDMapper`、`InteractionStore`、`SelectorExecutor`
或 `StructureProvider`。

上面的 `task_graph_split/` 目录如实描述当前代码，不再代表未来语义边界。ADR-019 已将
fold 角色和各使用阶段模型可见性收束为一个完整动作；后续迁移可以合并或重新解释这三个
对象，但本轮文档提交不提前改动实现目录。

现有核心对象含义如下：

- `IDMapper`：canonical entity identity 的单一事实来源。它聚合权威实体身份、候选类型和来源信息，并在 finalize 后分配 `LogicID`、确定 graph ontology 类型角色、输出 nodes metadata，供 selector、diagnostics、task split、graph build、label 和 exporter 共同使用。
- `InteractionStore`：规范化关系记录集合的仓库。它管理 relation records / edge facts，并提供过滤、采样、差集、合并等图数据变换能力。`InteractionStore` 是历史命名，概念上更接近 `RelationRecordStore`。
- `SelectorExecutor`：执行声明式 selector，让用户不需要写很多过程式代码也能精细控制节点与边集合。
- `HeteroGraphBuilder`：把经过验证和切分的 store/materialized data 构造成下游图产物。
- `LabelGenerator`：生成监督学习所需的正负样本与标签产物。

### Baseline exporter 边界

外部 baseline 适配应遵循 `docs/baseline_export_principles.md` 中的职责划分：

```text
HelixPipe 负责研究对象与评估协议。
Baseline 负责模型训练和预测。
Baseline adapter 只做格式翻译。
```

因此，CV1 / CV2 / CV3、负采样、train / val / test fold、cold-start 泄漏控制、node ID 映射、train graph 与 label edge 分离，都应由 HelixPipe 统一决定和导出。NASNet-DTI、DrugBAN、MolTrans、DeepDTA、iGRLDTI 等 baseline 可以拥有各自的文件布局，但它们应消费同一套 split manifest、fold identity、negative pool 和 node mapping。

Exporter 默认不是 data compilation audit component。到 exporter 阶段时，数据已经从 record / graph compilation 视角进入训练数据或外部接口视角；如果 exporter 发现 schema 或文件格式问题，应记录为 export metadata / manifest validation，而不是追加 data-change `AuditFact` 重新解释 record 生命周期。

长期目录可以演进为：

```text
helixpipe/
├── exporters/
│   ├── base.py
│   ├── nasnet_dti.py
│   ├── drugban.py
│   ├── moltrans.py
│   └── pyg_hetero.py
```

baseline 仓库侧只应增加很薄的输入读取接口，例如 `--dataset-dir`、`--fold-dir`、`--output-dir`、`--run-name`、`--seed` 和 `--device`。如果 baseline 原始代码仍保留内部 split，它只能用于复现对照或调试；主实验应读取 HelixPipe 导出的 fold。

### 边数据流与图产物

HelixPipe 的边数据流应区分“输入事实层”和“图产物层”：

```text
Entity + RelationRecord
  -> audit-heavy compilation
  -> canonical entity identity + resolved edge view
  -> PhysicalGraph
  -> FrozenResearchGraph (base facts + eligible augmentation layers)
  -> per-fold TaskGraph
```

核心对象含义如下：

- `RelationRecord`：数据事实层。它记录某个数据源或派生函数给出的关系事实，包含两端 ID、两端类型、`BaseRelation`、`source_dataset`、`raw_score` 等信息。
- `ResolvedEdge`：物理图语义层。它在 relation record 基础上增加 canonical identity / graph-facing node ID、`EdgeType`、方向、归一化策略和标准化 `score`。
- `PhysicalGraph`：finalized 物理图资产。进入该图的 node / edge 不应再被质量过滤或语义丢弃。
- `FrozenResearchGraph`：经候选、增强感知检查和选择后冻结的共同研究 population；它保存可供
  View 选择显示的 task-independent augmentation layers，但不要求额外的 Augmentation Pipeline。
- `TaskEdge`：任务语义层。它在 resolved edge 基础上增加 fold、split、usage role、label、negative sampling 等任务信息。

`Entity -> canonical identity / graph node role` 与 `RelationRecord -> ResolvedEdge` 是平行但不完全对称的场域转换：

```text
Entity / RelationRecord: 外部数据事实场域
canonical identity / ResolvedEdge: 编译后的内部身份与图视角
```

RelationRecord 从 processor 产出后一直是 RelationRecord；中间会经历清洗、过滤、验证、endpoint resolution 和 edge ontology routing。只有最终成功进入图场域时，才成为 ResolvedEdge。

`IDMapper.finalize_with_valid_entities()` 不是把 entity 语义永久移交给图论视角，而是把候选实体身份编译为 finalized canonical identity。当前代码中 `NodeProfile`、`node_type`、`nodes_by_type` 等命名保留 graph-facing 历史语义；未来若做独立命名清理，可考虑引入 `EntityProfile` / `canonical_type` 等别名或迁移路径。

因此，edge resolution 中的丢弃仍然属于 relation record 编译 audit：

```text
data_layer = relation_record
pipeline_step = resolve_edges
component = EdgeResolver
```

原则上，边信息应该单向增量，不应无声丢弃。没有进入下一阶段的 source record 不应继续污染
主数据流；owning Component 应为其返回 record-level `AuditFact`，并按需提供 rejected payload
binding / full dump。Counts、samples 和 overview 由 ledger projection 得到，Step 不构造 summary。

长期建议为 `RelationRecord` 增加稳定的 `record_id`，让一条关系记录能跨阶段追踪：

```text
record_id -> resolved edge -> augmented edge / task edge / label / exported edge
```

这会让关系记录和节点一样拥有独立生命周期。它不改变“先验证 entity/node，再过滤 relation record，再做 edge ontology 路由，再做 task split”的编译顺序。

当前实现中，部分 edge routing 逻辑仍在 `GraphBuilder` 内。长期目标是抽出共享的 `EdgeResolver`，让 diagnostics、GraphBuilder 和 exporter 使用同一套 `RelationRecord -> ResolvedEdge` 语义。

Physical graph finalization 后应保持事实有效性稳定。后续步骤可以：

- sample / select / freeze 研究范围，并在冻结产物中保存合格的 augmentation layers。
- split、mask、sample、assign role、generate label。
- 生成 task view 或 export view。

但后续步骤不应再把 physical graph 中的事实边判定为 invalid 或从 physical graph 中删除。如果某个规则会改变 physical facts 的有效性，它应属于 physical graph finalization 之前的编译 step。

### 输出契约

当前 DTI reference workflow 至少应稳定产出以下文件：

- `nodes.csv`：节点元数据，包括 LogicID、节点类型、原始 ID、来源信息等。
- `node_features.npy`：按 `nodes.csv` 顺序排列的节点特征矩阵。
- graph CSV：训练图边列表，至少包含 source、target、edge type；对于可解释和诊断任务，应保留 `source_dataset` 和 `score`。
- label CSV：监督任务标签，至少包含 source、target、label。
- diagnostics report：图规模、节点/边类型分布、关系分布、连通性、度分布、split 后泄漏风险等 insight。

边级 provenance 是 HelixPipe 的重要数据契约之一。真实数据源产生的边应该尽量保留 `source_dataset`；相似性、诊断派生或算法派生的边应使用明确的派生来源标记，例如 `computed_from_{function_name}`，而不是静默混入原始事实边。

score provenance 与 source provenance 是两件事。`source_dataset` 应描述数据或派生边的来源；归一化来源应由 `normalization_strategy` / `normalization_params` 等字段描述，不应合并进 `score` 列名或 `source_dataset`。

### `pipelines`

`pipelines/` 表示可编排的高阶流程，不等同于所有数据处理组件。它应按流程性质分层：

```text
helixpipe/pipelines/
├── main_pipeline.py          # 顶层数据编译 orchestrator
├── compilation/              # 会生成或改变数据产物的编译流程
│   ├── feature_pipeline.py
│   ├── physical_graph/
│   │   ├── audit.py
│   │   ├── pipeline.py
│   │   └── validate_entities_step.py
│   └── task_graph/
│       ├── pipeline.py
│       └── split_records_step.py
└── diagnostics/              # 观察已有产物并生成报告的诊断流程
    └── diagnostics_pipeline.py
```

仓库仍处于内部开发阶段，因此不保留旧顶层 pipeline re-export，也不保留旧的 `compilation/physical_graph_pipeline.py`、`compilation/physical_graph_audit.py`、`compilation/validate_entities_step.py`、`compilation/task_graph_pipeline.py` 或 `compilation/task_graph_audit.py` 兼容入口。新代码应直接导入当前分层路径，例如 `helixpipe.pipelines.compilation`、`helixpipe.pipelines.compilation.physical_graph`、`helixpipe.pipelines.compilation.task_graph` 或 `helixpipe.pipelines.diagnostics`。

`compilation` pipeline 是数据编译流程：它可以产生新的 graph、feature、task、label、export artifact，也可以改变研究对象集合。`diagnostics` pipeline 是以 QueryView / Metric 为主体并最终停在观察结果的流程：它消费已有图产物、`DiagnosticContext` 和可选 `AuditLedger`，不推进主干，也不追加 data-change audit facts。若 Component 消费 MetricComputation 并改变数据世界，该 Metric 是 policy evidence，这段流程属于 Component action 而不是 diagnostics pipeline。

`physical_graph`、`augmented_graph`、`task_graph`、`feature` 不再作为通用架构层级里的 `stage` 概念使用。它们应按语境理解为 data layer、artifact layer、diagnostics target 或 pipeline family，不等于唯一固定流程。

同一个 data layer / artifact layer 下可以存在多个 pipeline。若需要复用 step 级编排，优先新增或调整 pipeline；若需要跨场景复用底层逻辑，优先抽到 component / capability，而不是让 step 脱离所属 pipeline family、data layer、audit 坐标和 overview projection。

### Audit ownership

`AuditLedger` 是一次 data compilation run 的外部事实账本，不应由具体 component 或单个 pipeline 私自拥有。

`AuditPipelineContext` / `AuditStepContext` / `AuditComponentContext` 是不可变的 audit 坐标 helper，用来显式表达 `data_layer -> pipeline_step -> component` 三层归属。它们不是运行状态容器，不持有 `AuditLedger`，也不负责生成 projection。

约定如下：

- `main_pipeline` / run orchestrator 创建或接收 run-level `AuditLedger`。
- 会追加 data-change facts 的 compilation pipeline 接收可选 `audit_ledger` 参数；如果未传入，说明该 pipeline 被 standalone 调用，可以创建本地 ledger 并返回。
- pipeline 在自己的 append points 把 Component 返回的 `AuditFact` 追加到 ledger；
  Component/service 不应持有 `AuditLedger`，Pipeline 也不替 Component 创作业务事实。
- pipeline 可以创建 `AuditPipelineContext(data_layer=...)` 并派生 step context；step 再派生 component context。context 只自动填充公共坐标字段，不替代 component 的业务判断。
- `AuditLedger`、`AuditFact`、`AuditEvent`、selector、view metadata 和 result 字段契约的语义规则以 `docs/glossary.md` 为准；
  跨 ADR 反复出现的边界原则以 `docs/design_principles.md` 为准；本文件只说明代码放置和所有权。
- `data_processing/services/` 是可复用数据处理能力层，也是 audit component 的主要落点；但并非所有 service 都是 component。`InteractionStore`、`IDMapper`、`SelectorExecutor` 这类基础对象通常是 component dependency，不默认生成 audit facts。
- component/service 文件优先使用能够表达完整动作责任的名词命名；pipeline step 使用动词式
  命名，例如 `split_records`。最内层同一 Step 直接拥有的多个 Components 必须互不依赖；
  若存在结果或上下文的因果传递，应拆成有先后的嵌套 Steps / SequentialComputationHub，或合并
  回同一个 Component。不能只因查询在代码中连续执行就拆成多个 component。
- 具体 step builder 应靠近拥有该语义的 pipeline step。例如
  `pipelines/compilation/task_graph/split_records_step.py` 当前仍知道旧的三个 split 对象；未来
  它应消费外部协议展开后的 split / visibility policy；若协议必须一次全局求解，再建立共享
  SplitAssignmentComputation。随后由同一个 FoldTaskGraphPipelineDefinition 按 fold_key 产生独立
  per-fold computations。FoldPlan
  只在之后以 keyed parallel hub 组织这些 children，不是 split action 的输入。
- pipeline step 应被视为可递归嵌套的局部编排器：它围绕一个 local aspect / audit question
  组织无相互依赖的 Components 或其他 Steps，并把临时业务值和 audit facts 交回父级编排器。
  Step 不拥有稳定 ResultBundle 或独立复现身份；`main_pipeline` 不应长期承载内部 Component 细节。
- pipeline step 可以是纯函数式 helper，也可以是有状态对象。简单 step 不需要强制 class 化；
  需要持有 iterator、cache、component 实例或生命周期 guard 的 step 可以做成薄对象。step
  state 属于局部编排状态，不应上升为全局 pipeline state；当前
  `EvaluableLabelSplitter` iterator 只是待迁移实现，不再定义长期 FoldPlan 生命周期。
- ComponentResultBundle 应联合保存或解析 `data`、`audit_facts`、provenance 与必要统计，并由
  ComponentComputationID 索引。Step 可以使用临时执行返回值，但不建立稳定 result 契约。
  PipelineResultBundle 由 PipelineComputationID 索引，负责完整逻辑 checkpoint 的物理绑定与读取；
  下游依赖只引用 producer ComputationID 或 thin ComputationHubID，不引用 ResultBundle。
- PipelineDefinition 应把 Step nesting 规范化为 Component / ComputationHub DAG。Parallel hub 表达
  keyed independent siblings，Sequential hub 表达 causal mainline；二者不执行，也没有 ResultBundle。
  `GraphViewDefinition` 始终是只读 QueryView，不直接推进主干。
- diagnostics pipeline 默认消费既定 artifact 和可选 `AuditLedger` projection，不生产 data-change audit facts；若未来需要 diagnostics 自身运行日志，应放在 report metadata 或 diagnostics run metadata，而不是 data compilation audit。

### `diagnostics`

图诊断逻辑应该沉淀为可复用的 diagnostics 核心模块，而不是长期停留在一次性分析脚本里。旧探索脚本中的有价值指标已整理到 `docs/notes/design/diagnostics_metrics_backlog.md`，后续按优先级迁移为可测试 metric。

```text
helixpipe/diagnostics/
├── context.py                # DiagnosticContext：统一持有图、配置、IDMapper 等上下文
├── audit.py                  # AuditLedger / AuditFact / AuditEvent / audit contexts
├── metrics.py                # 可组合的图指标函数
├── packs.py                  # DiagnosticPack：按 target/level 组合 metrics
├── report.py                 # MetricResult / DiagnosticReport 等结构化结果
├── renderers.py              # Markdown / JSON / HTML 等输出渲染
└── plot_utils.py             # 通用静态图片生成工具
```

脚本层应该逐渐变薄，只负责加载配置、调用 diagnostics API、写出报告；真正的数学定义和数据访问逻辑应该进入可测试的核心函数。

diagnostics 与 audit 的职责应分开：

- audit：记录 biology -> graph 编译以及真正创建、改变或排除 graph/task facts 的 owning
  Component 行为，并由 projection 生成 overview。正常 research-scope selection 与 fold
  visibility 进入 manifest / provenance / Metrics，不写成 data-change AuditFact。
- Metric：对确定图产物提供可复用的只读计算机械能力。
- diagnostics：组织 QueryView、MetricResult 和 warning evidence，并最终停在观察结果。

当前 MVP 不需要一次性实现独立 checks 系统；warning rule 可以先作为普通 metric 实现，并通过 `MetricResult.warnings` / `severity` 表达。

audit 的命名应避免和 diagnostics target 混淆：

- `data_layer`：审计所处的数据语义层，例如 `relation_record`、`graph_augmentation`、`task_graph`。
- `pipeline_step`：AuditFact 的编排坐标，例如 `load_records`、`validate_entities`、`resolve_edges`。
- `component`：具体执行者，例如某个 processor、validator、resolver 或 splitter。

`AuditFact` 是当前主要 audit 单元；它携带 context、subject selector、event 和 metadata，便于未来树状展示、扁平表导出或 SQL-backed query。

不建议把 `operation` 做成必需字段或固定枚举。动作语义通常由 `pipeline_step + component` 表达；如果某个组件需要补充动作类型，可以放入 `metadata`。

`pipeline_step` 的边界应由审计问题决定，而不是由代码函数或文件边界决定。多个子动作如果只是顺序上相邻，但回答不同审计问题，应拆成不同 step；如果它们共同回答同一个审计问题，则可以留在同一个 step。

`component` 用于表达某个 step 内的责任来源。它适合两类情况：

- 平行同构组件，例如 `load_records` step 下的 `BindingDBProcessor`、`BRENDAProcessor`、`STRINGDBProcessor`。
- 性质不同但紧密互补、共同完成同一审计问题的组件，例如 `validate_entities` step 下的 ID validator 和属性 filter。

如果某个 step 内没有多个独立责任来源，就保留一个 component 即可。不要把连续的子流程强行塞进同一个 component；例如 task graph 阶段中的 split、negative sampling、train graph build 和 export 通常应是不同 `pipeline_step`，而不是一个 `build_task_graph` step 下的多个 component。

主数据流不应长期携带 dropped records。Component 或 step 可以在自身内部产生临时 rejected side table 并填写稳定机器码形式的原因字段，但最终应写成 `AuditFact` 或 artifact reference。Step 只消费 component result，不应接收 component 的 side table 后替 component 生成事实。diagnostics 和未来 view API 应优先消费 `AuditLedger` facts 及其 projection，而不是直接读取临时 DataFrame。

audit 内部也应遵循 SSOT 与分层原则。`AuditFact` 是细颗粒度事实层；
counts、samples、tables 和 step overview metadata 是常用 materialized views /
aggregate projections；Markdown/JSON/report 是展示层。当前第一版先保留轻量 ledger helper，
暂不引入独立 `AuditView` 或声明式 audit query。`AuditFact` 的 subject 应复用 selector-shaped record
descriptor 来描述 entity record 或 relation record；`data_layer` 是 audit context 中的
主导 awareness 坐标，不表示事实层直接转向 graph edge / artifact 本体。

报告展示层短期应保持克制。可以由 renderer 临时提取少量关键字段形成轻量 overview，但不要过早固化复杂的 report-level executive summary 模型；正式 summary 应等 `AuditLedger`、packs 和 warning metrics 的信息来源稳定后再设计。

diagnostics 应面向确定图产物，而不是强行对每个中间数据阶段做对称报告：

- RelationRecord / Entity 编译过程：主要由 audit 解释，不默认作为 diagnostics target。
- PhysicalGraph：核心 diagnostics target，负责解释 finalized 物理图是什么样，例如 edge_type 分布、节点/边规模、连通性、度分布、hub、isolated node、score 分布、数据源到 edge_type 的贡献。
- FrozenResearchGraph augmented-visible branch：可选 diagnostics target。当派生边、相似性边或
  辅助边显著改变图结构时，检查增强边是否压倒基础事实、degree 是否爆炸、component 是否异常连通。
- TaskGraph：任务 diagnostics target。它做 split、fold 和 label 相关检查，例如泄漏、cold-start、正负样本比例、fold 分布稳定性、辅助边是否跨 split 引入信息泄漏。

不是每个 pipeline step 都必须产生 AuditFact。真正处理 source records 或创建、改变 graph/task
facts 的 owning Component author record-level facts；Pipeline 只负责 append points。只读范围选择、
fold visibility、feature coverage 或运行统计进入 manifest / provenance / Metrics，并按需由
projection 形成 counts 或 overview。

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
- Filter rule、Normalizer 和 EdgeResolver 也应该逐渐成为清晰的扩展点，并能声明稳定 event code、
  condition code 与 `AuditFact.detail` schema；DiagnosticPack 则注册只读 Metrics，不 author AuditFact。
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
├── awareness_model.md        # 推导主要架构边界的 awareness 根模型
├── design_principles.md      # 跨决定反复出现的架构原则
├── glossary.md               # 术语契约：entity/node/RelationRecord/EdgeType 等
├── current_focus.md          # 当前主线与最近 checkpoint
├── known_issues.md           # 当前仍然需要处理的问题
├── roadmap.md                # 阶段性路线图
└── project_structure.md      # 本文件
```

文档的优先级应该是：

1. 固定术语边界，尤其是 `entity`、`node`、`RelationRecord`、`BaseRelation`、`EdgeType`、`physical graph`、`task graph`。
2. 说明扩展点，让未来用户知道如何接入自己的数据、指标、导出器和任务。
3. 保留 ADR，记录为什么做某个架构选择，而不只是记录最终结果。已接受 ADR 的正文原则上
   不回填后期架构；改变旧决定时按 `docs/adr/README.md` 新建 ADR，并在旧 ADR 顶部标明取代关系。
4. 把历史 bug 审计与当前路线图分开，避免旧问题和新计划混在一起。

---

## 当前不再采用的结构假设

早期文档曾经把一个独立的 `helixmodel` sibling package 作为近期中心目标。这不再符合当前阶段的计划。

当前更合理的边界是：

- `helixpipe` 先把数据编译、图控制、诊断和导出做好。
- 模型训练层可以作为未来 exporter/task layer 的消费者存在。
- 如果以后确实需要独立训练包，可以在已有数据契约稳定后再拆分，而不是现在让训练包牵引主架构。

换句话说，HelixPipe 的近期中心不是“模型框架”，而是“科研异构图的数据编译器与诊断工作台”。
