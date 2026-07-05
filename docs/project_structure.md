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

- `Core Object`：长生命周期、持有状态或身份映射的共享对象，例如 `IDMapper`、`InteractionStore`、`SelectorExecutor`、`StructureProvider`。它们通常是 component / step 的依赖或产物，不默认生成 component summary。
- `Capability`：可复用的底层能力，例如分子属性计算、SMILES / protein sequence 验证、UniProt accession 格式检查、graph context 转换。它们供 component 调用，默认不承担 audit 责任。
- `Component`：面向一个审计责任来源的业务处理单元，例如 `MoleculeEntityValidator`、`ProteinEntityValidator`、`TaskRecordPartitioner`、`EvaluableLabelSplitter`、`BackgroundLeakageFilter`。从这一层开始可以返回 `data` / `audit_summary` 并生成 `AuditComponentSummary`。

`datasets/Processor` 语义上也是 component：它负责 source ingestion，把外部 raw source 转成 canonical records，仍处在 record / 生物语义视角内，应该可审计。它之所以可以独立成 ingestion / source-facing 区域，是因为用户更可能直接新增或修改 processor，并且 processor 需要面对外部 schema、provenance 和数据源版本。

`exporters/` 与 data compilation component 不同。Exporter 是外部接口 / artifact adapter，负责把已经确定的 split、node mapping、label、graph 和 manifest 翻译成 baseline 或下游格式。它可以记录 export manifest 和 artifact metadata，但默认不追加 data-change audit step；record 为什么被保留或丢弃，应由 processor、validator、resolver、splitter 或 sampler 的 audit 解释。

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

Exporter 默认不是 data compilation audit component。到 exporter 阶段时，数据已经从 record / graph compilation 视角进入训练数据或外部接口视角；如果 exporter 发现 schema 或文件格式问题，应记录为 export metadata / manifest validation，而不是通过 `AuditComponentSummary` 重新解释 record 生命周期。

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
  -> optional AugmentedGraph
  -> TaskGraph
```

核心对象含义如下：

- `RelationRecord`：数据事实层。它记录某个数据源或派生函数给出的关系事实，包含两端 ID、两端类型、`BaseRelation`、`source_dataset`、`raw_score` 等信息。
- `ResolvedEdge`：物理图语义层。它在 relation record 基础上增加 canonical identity / graph-facing node ID、`EdgeType`、方向、归一化策略和标准化 `score`。
- `PhysicalGraph`：finalized 物理图资产。进入该图的 node / edge 不应再被质量过滤或语义丢弃。
- `AugmentedGraph`：在 physical graph 基础上加入派生边、相似性边、辅助边或算法生成边后的建模图资产。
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

原则上，边信息应该单向增量，不应无声丢弃。没有进入下一阶段的记录应进入 audit sidecar，而不是让失败数据继续污染主数据流。主流程只把仍可继续构图的数据传入下一阶段；每个会导致 drop 或改变研究对象集合的 step 应把被过滤或丢弃的数据汇总成 audit summary、可选 samples 或可选 full dump，然后从主路径移除。

长期建议为 `RelationRecord` 增加稳定的 `record_id`，让一条关系记录能跨阶段追踪：

```text
record_id -> resolved edge -> augmented edge / task edge / label / exported edge
```

这会让关系记录和节点一样拥有独立生命周期。它不改变“先验证 entity/node，再过滤 relation record，再做 edge ontology 路由，再做 task split”的编译顺序。

当前实现中，部分 edge routing 逻辑仍在 `GraphBuilder` 内。长期目标是抽出共享的 `EdgeResolver`，让 diagnostics、GraphBuilder 和 exporter 使用同一套 `RelationRecord -> ResolvedEdge` 语义。

Physical graph finalization 后应保持事实集合稳定。后续步骤可以：

- 添加派生/辅助边，形成 `AugmentedGraph`。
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
│   ├── physical_graph_pipeline.py
│   ├── feature_pipeline.py
│   └── task_graph/
│       ├── pipeline.py
│       └── split_records_step.py
└── diagnostics/              # 观察已有产物并生成报告的诊断流程
    └── diagnostics_pipeline.py
```

仓库仍处于内部开发阶段，因此不保留旧顶层 pipeline re-export，也不保留旧的 `compilation/task_graph_pipeline.py` / `compilation/task_graph_audit.py` 兼容入口。新代码应直接导入当前分层路径，例如 `helixpipe.pipelines.compilation`、`helixpipe.pipelines.compilation.task_graph` 或 `helixpipe.pipelines.diagnostics`。

`compilation` pipeline 是数据编译流程：它可以产生新的 graph、feature、task、label、export artifact，也可以改变研究对象集合。`diagnostics` pipeline 是观察流程：它消费已有图产物、`DiagnosticContext` 和可选 `AuditTrail`，通常不应追加 data-change audit step。

`physical_graph`、`augmented_graph`、`task_graph`、`feature` 不再作为通用架构层级里的 `stage` 概念使用。它们应按语境理解为 data layer、artifact layer、diagnostics target 或 pipeline family，不等于唯一固定流程。

同一个 data layer / artifact layer 下可以存在多个 pipeline。若需要复用 step 级编排，优先新增或调整 pipeline；若需要跨场景复用底层逻辑，优先抽到 component / capability，而不是让 step 脱离所属 pipeline family、data layer、audit 坐标和 overview projection。

### Audit ownership

`AuditTrail` 是一次 data compilation run 的外部上下文，不应由具体 component 或单个 pipeline 私自拥有。

`AuditPipelineContext` / `AuditStepContext` / `AuditComponentContext` 是不可变的 audit 坐标 helper，用来显式表达 `data_layer -> pipeline_step -> component` 三层归属。它们不是运行状态容器，不持有 `AuditTrail`，也不负责追加 summary。

约定如下：

- `main_pipeline` / run orchestrator 创建或接收 run-level `AuditTrail`。
- 会追加 audit step 的 compilation pipeline 接收可选 `audit_trail` 参数；如果未传入，说明该 pipeline 被 standalone 调用，可以用 `ensure_audit_trail(...)` 创建本地 trail 并返回。
- pipeline 可以追加 `AuditStepSummary`，但 component/service 不应持有 `AuditTrail`。
- pipeline 可以创建 `AuditPipelineContext(data_layer=...)` 并派生 step context；step 再派生 component context。context 只自动填充公共坐标字段，不替代 component 的业务判断。
- `AuditStepSummary`、`AuditComponentSummary`、`AuditFact`、`DropEvent`、
  view metadata 和 result 字段契约的语义规则以 `docs/glossary.md` 为准；
  跨 ADR 反复出现的边界原则以 `docs/design_principles.md` 为准；本文件只说明代码放置和所有权。
- `data_processing/services/` 是可复用数据处理能力层，也是 audit component 的主要落点；但并非所有 service 都是 component。`InteractionStore`、`IDMapper`、`SelectorExecutor` 这类基础对象通常是 component dependency，不默认生成 component summary。
- component/service 文件优先使用名词命名，例如 `TaskRecordPartitioner`、`EvaluableLabelSplitter`、`BackgroundLeakageFilter`；pipeline step 使用动词式命名，例如 `split_records`。当一个 step 需要多个语义 component 时，由 step 显式编排它们的 result 和上下文传递。
- 具体 step builder 应靠近拥有该语义的 pipeline step，例如 `pipelines/compilation/task_graph/split_records_step.py` 可以知道 fold、`TaskRecordPartitioner`、`EvaluableLabelSplitter`、`BackgroundLeakageFilter` 和 `leaky_background_edge`。
- pipeline step 应被视为微型编排器：它对应一个独立动作，负责调用 component/service、接收业务输出和 component summary / component result、生成自己的 `AuditStepSummary`，再把结果交回上层 pipeline。`main_pipeline` 应主要编排 step，而不是长期承载每个 step 的内部执行细节。
- pipeline step 可以是纯函数式 helper，也可以是有状态对象。简单 step 不需要强制 class 化；需要持有 iterator、cache、component 实例或生命周期 guard 的 step 可以做成薄对象。step state 属于局部编排状态，例如 `EvaluableLabelSplitter` iterator 或下一个 fold index guard；它不应上升为全局 pipeline state。
- step/component result 应使用 `data` / `audit_summary` 字段契约；`data` 的具体形状由拥有该语义的 step/component 自己定义。
- diagnostics pipeline 默认消费 `AuditTrail`，不生产 data-change audit；若未来需要 diagnostics 自身运行日志，应放在 report metadata 或 diagnostics run metadata，而不是 data compilation audit。

### `diagnostics`

图诊断逻辑应该沉淀为可复用的 diagnostics 核心模块，而不是长期停留在一次性分析脚本里。旧探索脚本中的有价值指标已整理到 `docs/diagnostics_metrics_backlog.md`，后续按优先级迁移为可测试 metric。

```text
helixpipe/diagnostics/
├── context.py                # DiagnosticContext：统一持有图、配置、IDMapper 等上下文
├── audit.py                  # AuditTrail / AuditStepSummary / DropEvent；未来承载 AuditFact 事实层
├── metrics.py                # 可组合的图指标函数
├── packs.py                  # DiagnosticPack：按 target/level 组合 metrics
├── report.py                 # MetricResult / DiagnosticReport 等结构化结果
├── renderers.py              # Markdown / JSON / HTML 等输出渲染
└── plot_utils.py             # 通用静态图片生成工具
```

脚本层应该逐渐变薄，只负责加载配置、调用 diagnostics API、写出报告；真正的数学定义和数据访问逻辑应该进入可测试的核心函数。

diagnostics 与 audit 的职责应分开：

- audit：记录数据编译、增强和切分过程中的 kept/dropped/change summary。
- diagnostics：对确定图产物计算 metrics，并通过 warning metric 给出潜在问题提示。

当前 MVP 不需要一次性实现独立 checks 系统；warning rule 可以先作为普通 metric 实现，并通过 `MetricResult.warnings` / `severity` 表达。

audit 的命名应避免和 diagnostics target 混淆：

- `data_layer`：审计所处的数据语义层，例如 `relation_record`、`graph_augmentation`、`task_graph`。
- `pipeline_step`：主流水线中的审计汇总动作，例如 `load_records`、`validate_entities`、`resolve_edges`、`split_records`。
- `component`：具体执行者，例如某个 processor、validator、resolver 或 splitter。

`AuditStepSummary` 是报告中的主要 audit 单元；它可以包含多个 `AuditComponentSummary`。`AuditComponentSummary` 也应携带 `data_layer` 和 `pipeline_step`，便于未来树状展示或扁平表导出。

不建议把 `operation` 做成必需字段或固定枚举。动作语义通常由 `pipeline_step + component` 表达；如果某个组件需要补充动作类型，可以放入 `metadata`。

`pipeline_step` 的边界应由审计问题决定，而不是由代码函数或文件边界决定。多个子动作如果只是顺序上相邻，但回答不同审计问题，应拆成不同 step；如果它们共同回答同一个审计问题，则可以留在同一个 step。

`component` 用于表达某个 step 内的责任来源。它适合两类情况：

- 平行同构组件，例如 `load_records` step 下的 `BindingDBProcessor`、`BRENDAProcessor`、`STRINGDBProcessor`。
- 性质不同但紧密互补、共同完成同一审计问题的组件，例如 `validate_entities` step 下的 ID validator 和属性 filter。

如果某个 step 内没有多个独立责任来源，就保留一个 component 即可。不要把连续的子流程强行塞进 `component_summaries`；例如 task graph 阶段中的 split、negative sampling、train graph build 和 export 通常应是不同 `pipeline_step`，而不是一个 `build_task_graph` step 下的多个 component。

主数据流不应长期携带 dropped records。Component 或 step 可以在自身内部产生临时 rejected side table 并填写稳定机器码形式的 `drop_reason`，随后调用 audit collector 聚合为 `drop_reason_counts`、samples 和可选 dump 路径；复杂 component 也可以通过统一模板 / 工厂函数生成组件级 summary 来保留靠近该组件业务条件的 metadata。Step 只消费 component result，不应接收 component 的 side table 后替 component 生成 summary。diagnostics 和未来 view API 可以消费 `AuditTrail` / summary / metadata 结构；当 `AuditFact` 落地后，应优先消费事实层和其 projection，而不是直接读取临时 DataFrame。

长期来看，audit 内部也应遵循 SSOT 与分层原则。`AuditFact` 是细颗粒度事实层；
`drop_reason_counts`、`output_group_counts`、`dropped_group_counts`、
`DropEvent` 等是常用 materialized views / aggregate projections；Markdown/JSON/report
是展示层。当前第一版先保留预聚合字段以降低接入成本，暂不引入独立 `AuditView`
或声明式 audit query。`AuditFact` 的 subject 应复用 / 扩展 selector-shaped record
descriptor 来描述 entity record 或 relation record；`data_layer` 是 audit context 中的
主导 awareness 坐标，不表示事实层直接转向 graph edge / artifact 本体。

报告展示层短期应保持克制。可以由 renderer 临时提取少量关键字段形成轻量 overview，但不要过早固化复杂的 report-level executive summary 模型；正式 summary 应等 `AuditTrail`、packs 和 warning metrics 的信息来源稳定后再设计。

diagnostics 应面向确定图产物，而不是强行对每个中间数据阶段做对称报告：

- RelationRecord / Entity 编译过程：主要由 audit 解释，不默认作为 diagnostics target。
- PhysicalGraph：核心 diagnostics target，负责解释 finalized 物理图是什么样，例如 edge_type 分布、节点/边规模、连通性、度分布、hub、isolated node、score 分布、数据源到 edge_type 的贡献。
- AugmentedGraph：可选 diagnostics target。当派生边、相似性边或辅助边显著改变图结构时，检查增强边是否压倒物理事实、degree 是否爆炸、component 是否异常连通。
- TaskGraph：任务 diagnostics target。它做 split、fold 和 label 相关检查，例如泄漏、cold-start、正负样本比例、fold 分布稳定性、辅助边是否跨 split 引入信息泄漏。

不是每个 pipeline step 都必须产生重 audit。原则是：会导致 drop、改变研究对象集合、影响可追溯性或影响复现的 step 应产生 audit summary。feature extraction 这类不改变 physical facts 的步骤可以只记录 coverage summary 或 artifact metadata。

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
