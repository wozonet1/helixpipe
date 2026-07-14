# HelixPipe 术语表

> 本文档目前固定概念边界，不承诺所有未来字段已经实现；具体字段和枚举会在对应模块落地时细化。

---

## Abstraction Layers / 抽象层级

HelixPipe 中常见处理对象按抽象层级区分为 `Core Object`、`Capability`、`Component`、`Step` 和 `Pipeline`。它们不是严格的继承体系，而是代码放置、审计责任和用户可编程接口的分层原则。

原则上，每一层对下一层应尽量只做编排和契约收束，而不是重新实现下一层细节：

```text
Capability -> Component -> Step -> Pipeline
        Core Object 被 Component / Step 共享使用或产出
```

`Core Object` / 核心对象指长生命周期、持有状态或身份映射的领域对象，通常是多个 component / step 的共享依赖或产物。例：`IDMapper`、`InteractionStore`、`SelectorExecutor`、`StructureProvider`。

`Capability` / 基础能力指可复用的函数、算法、外部库适配或轻量服务。它提供底层能力，但不直接代表用户可理解的审计责任来源，因此默认不生成 audit summary。例：SMILES canonicalization、molecular property calculation、UniProt accession format check。

`Component` / 业务组件指面向一个审计责任来源的业务处理单元。它调用 capability，消费或产生 core object / DataFrame / 领域数据，并从这一层开始承担审计职责：需要时应返回 `data` 和 record-level `AuditFact`。例：`MoleculeEntityValidator`、`ProteinEntityValidator`，以及未来统一拥有 fold 角色与可见性分配的动作组件。

`Step` / 流程步骤指一个用户可理解的审计问题或编译动作。它编排一个或多个 component，生成 `StepResult`，并把 component facts 交给 run-level `AuditLedger`。例：`validate_entities`、`split_records`。

`Pipeline` / 流程指串联多个 step 的高阶编排层。它负责 run-level context、`AuditLedger` 生命周期、产物落盘和可选 diagnostics 调度；不应长期承载某个 step 内部的 component 细节。

`Component` 的第一性质是 audit responsibility unit，而不是普通代码复用单元。判断一个对象是否是 component，优先看它是否处在 record / entity / graph / task compilation 的研究对象生命周期内，是否会读入、过滤、改写、归一化、采样、切分或解释一批研究对象，以及用户是否需要知道它保留了什么、丢弃了什么、为什么。

`Step` 和 `Pipeline` 的第一性质是编排器。它们可以产生临时 overview metadata 或管理 `AuditLedger`，但不应成为新的事实来源；事实来源应是 component-authored `AuditFact`，overview 则由 query / projection 生成。

Step 和 pipeline 的边界都应由主要关注点（primary concern）的切换决定，而不是由代码文件、函数长度或临时实现方便性决定。二者是同构的编排层：pipeline 围绕 awareness layer / constraint layer 的显性化重心组织产物生命周期，step 围绕更局部的 local aspect / audit question 组织 component。某个 concern 在其他位置并不会消失；它只是没有成为当前编排单元的主导方面。

`physical_graph`、`augmented_graph`、`task_graph`、`feature` 等不再作为通用架构层级里的 `stage` 概念使用。它们应按语境理解为 data layer、artifact layer、diagnostics target 或 pipeline family，不等于单一固定流程。不同项目、输入来源或实验协议可以在同一 data layer / artifact layer 下定义不同 pipeline。

Step 是 pipeline 的局部编排单元，不应被当作无上下文的通用函数。一个 step 的边界应来自它回答的 local aspect / audit question，例如实体完整性、实体准入严谨性、关系归一化、fold view 可见性或 leakage policy，而不是来自连续代码片段是否刚好相邻。跨场景复用时，优先复用 component / capability；如果需要复用一组 step 级编排，应优先新增或调整 pipeline，而不是让 step 脱离所属 pipeline family、data layer、audit 坐标和 overview projection。

`Exporter` 默认不是 data compilation component。进入 exporter 前，record、graph、task split、负采样、fold identity 和 node mapping 应已经确定；exporter 只把既定训练/导出产物翻译成外部格式。它可以产出 export manifest、schema version、file list 或 artifact metadata，但通常不应追加 data-change `AuditFact`。如果需要解释某条 record 为什么没有进入训练集，应回到 filter、resolver、split 或 sampling audit。

## Policy Computation and Action Ownership

HelixPipe 中的 `Component` 更准确地说是一个完整动作的审计责任单元。一个动作不只包含“执行”，也可以包含执行前的 policy computation：

```text
config / context
  -> policy computation
  -> policy artifact
  -> execution
  -> component result / audit metadata
```

`Policy computation` / 策略计算指把静态配置、运行上下文、source、fold、ontology、protocol 或用户声明式设置，编译成本轮实际采用的 policy artifact。常见 artifact 包括 criteria table、rule specs、selector、mask、scope、visibility plan、negative sampling plan、repair plan 或 export plan。

策略计算本身通常不改变数据命运，因此默认不是独立 component，也不单独生成
`AuditComponentSummary`。但它决定后续执行动作如何解释和处理数据，因此它的
artifact 或摘要应按需进入所属 component 的 `metadata`、sample evidence、未来
view material 或 `AuditFact` evidence。

`Policy computation` 和 `execution` 可以在代码文件上拆开，但不应被理解为两个可独立跨动作复用的语义对象。真正应复用的是二者组成的最小语义动作：

```text
policy computation + execution + audit responsibility = auditable action / component
```

如果另一个调用方需要同一套 policy，优先复用完整 action/component；如果现有 action 不能覆盖新的调用场景，应扩展 action 的输入、输出或执行能力，而不是只把内部 policy builder 抽走给另一个 executor 使用。只有真正无语义的底层计算，例如 molecular property calculation、ID format check 或通用 criteria evaluator，才应作为 capability 独立复用。

Processor 是 source-facing orchestrator。当前 processor 内部直接执行的过滤、清洗或转换逻辑，可以被理解为尚未纳入统一 step-component 审计结构的 source-facing action。未来如果这些动作需要进入统一 audit/view 体系，应优先提取或复用完整 component/action，而不是让 processor 直接复用其他 component 内部的 policy builder。

多个 component 可以在同一 step 中串联，每个 component 都可以有自己的 policy computation 和 execution。后一个 component 的 policy computation 可以消费前一个 component 产出的 data、context 或 policy artifact。

但不能因为代码当前分成多个连续对象，就自动认定它们是多个长期 component。`split_records`
当前代码曾采用下面的级联实现：

```text
TaskRecordPartitioner
  -> 计算 evaluation_scope 并划分 evaluable / background
EvaluableLabelSplitter
  -> 基于 evaluable 子集计算 split / pool / fold policy 并产生 train/test labels
BackgroundLeakageFilter
  -> 基于 background 子集和 cold-start context 计算 leakage policy 并过滤背景边
```

ADR-019 已取代这套未来语义：fold 角色和各使用阶段模型可见性属于一个完整动作，内部可以
执行多个相互约束的 `GraphViewDefinition` 查询。上面三个对象保留为当前实现背景，不再作为长期 action / fact
authoring 边界。

当 policy computation 较小时，可以内联在 component 文件中。当它复杂到需要独立测试、会产生可审计/view 化的 policy artifact，或明显拖累 component 可读性时，可以拆成同一 component family 下的单独文件。拆分后应遵守命名约束：

```text
<action_stem>_policy.py
<action_stem>.py / <action_stem>_filterer.py / <action_stem>_resolver.py
```

同一个动作的 policy 文件和 executor/component 文件应共享明显的 `action_stem`，使读者能一眼看出二者是同一语义动作的两半。不要把 `*_policy.py` 当成自由 helper 到处 import；外部调用方应优先 import 完整 action/component。下面的目录记录当前 split 实现，不再代表未来必须保留三个动作：

```text
task_graph_split/
├── record_partition_policy.py
├── record_partitioner.py
├── label_split_policy.py
├── label_splitter.py
├── background_leakage_policy.py
└── background_leakage_filter.py
```

如果 policy 逻辑尚简单，则不需要仪式化拆文件；直接把 policy computation 放在对应 component 内部即可。

## Entity

`Entity` 指进入 HelixPipe 的外部科研对象身份，例如 PubChem CID、UniProt ID、疾病 ID、通路 ID 等。

它强调的是“外部世界中的对象”和“原始数据中的身份”。一个 entity 只有在通过验证、过滤和图编译后，才会成为最终图中的 node。

## Node

`Node` 指最终进入图结构的节点。

它强调的是图计算语义：具有 LogicID、node type、节点特征、节点元数据，并能参与 graph edges、split 和下游导出。

约定：

- 对外部原始身份、同义名、来源记录，可以使用 `entity`。
- 对图内产物、LogicID、node type、node feature，应使用 `node`。

`LogicID` 更准确地说是 HelixPipe 编译层的 canonical entity identity。它服务图构建和 tensor local mapping，但也服务 selector、task split、label、diagnostics 和 exporter。`IDMapper` 因此应理解为 canonical entity identity SSOT，而不是单纯的 graph node converter。

TODO: 当前代码中的 `NodeProfile`、`node_type`、`nodes_by_type` 等命名保留自 graph-facing 视角。未来可在独立命名清理中引入 `EntityProfile` / `canonical_type` 等别名或兼容迁移，避免在当前 audit / task graph 重构中扩大改动面。

## RelationRecord

`RelationRecord` 指 pipeline 数据层中的规范化关系记录，也就是尚未路由成最终 graph edge 的关系事实或候选边记录。

它可以来自原始数据源，也可以来自中间处理或派生过程。它不只表示生物化学意义上的“相互作用”，也可以表示 association、membership、synthetic lethality、co-expression、similarity 等任意可进入图的关系记录。

当前代码里的 `Interaction` / `InteractionStore` 是早期 DTI/PPI 场景留下来的历史命名；在概念文档中，推荐把它理解为更泛化的 `RelationRecord` / relation record store。

典型字段包括：

```text
source_id, source_type, target_id, target_type,
relation_type, source_dataset, raw_score
```

`RelationRecord` 还没有必然进入最终训练图；它可能会被过滤、采样、切分，或者作为 label 使用。

未来建议为每条 `RelationRecord` 增加稳定的 `record_id`。这会让关系记录拥有可追踪的独立身份，而不是只能依赖 `source_id + target_id + relation_type + source_dataset` 这类复合键被识别。

## RecordID

`record_id` 指一条 `RelationRecord` 的稳定身份编号。

它用于追踪一条关系记录在后续阶段的命运：

```text
RelationRecord -> ResolvedEdge -> TaskEdge / Label / ExportedEdge
```

没有 `record_id` 时，系统只能用复合键追踪边事实。但复合键在以下场景中不稳定：

- 同一 pair 来自多个数据源。
- 同一 pair 在同一数据源中有多条证据或多个 score。
- 同一 pair 同时具有多个 `BaseRelation`。
- 去重、合并、过滤或 split 后需要解释某条记录为什么被保留或丢弃。

加入 `record_id` 后，`RelationRecord` 才能更完整地成为一等数据对象。它仍然依赖两端 node/entity 才有图语义，但它拥有自己的生命周期和 diagnostics 可追踪性。

## BaseRelation

`BaseRelation` 指 `RelationRecord` 的基础谓词，例如 `interacts_with`、`inhibits`、`catalyzes`、`associated_with`、`similar_to`。

当前 canonical relation record 里的 `relation_type` 字段更接近 `BaseRelation`，而不是最终图里的 `EdgeType`。

## Edge

`Edge` 指最终进入 graph output 或 task graph 的图结构边。

它强调的是图计算视角：已经拥有图内 source node、target node、`edge_type`、可选 `score` 和 provenance，并会被下游 GNN、diagnostics 或 exporter 消费。

## EdgeType

`EdgeType` 指图本体中的最终边类型，例如 `drug_protein_interaction`、`protein_protein_association`、`drug_drug_similarity`。

它通常由下面三者路由得到：

```text
source_node_type + target_node_type + BaseRelation -> EdgeType
```

这样做的目的不是制造复杂本体，而是让 YAML flags、graph output 和 diagnostics 中的边类型可读、稳定、可配置。

## EdgeOntology

`EdgeOntology` 指合法边类型的注册表和路由表。它定义哪些 `source_node_type + target_node_type + BaseRelation` 组合可以成为最终图里的 `EdgeType`。

它回答的是：“这条 relation record 如果进入图，应该叫什么边，是否合法，采用什么方向和归一化策略？”

## ResolvedEdge

`ResolvedEdge` 指已经经过 node 有效性过滤、edge ontology 路由和 score 归一化策略解析后的物理图边视图。

它处于 `RelationRecord` 和最终 task/export graph 之间：

```text
RelationRecord -> ResolvedEdge -> PhysicalGraph -> AugmentedGraph / TaskGraph
```

典型字段包括：

```text
record_id,
source_node_id, target_node_id,
edge_type,
source_dataset,
raw_score, score,
normalization_strategy
```

`EdgeResolver` 的职责是回答：

- 这条 relation record 能否成为合法 graph edge？
- 如果可以，它的 `EdgeType` 是什么？
- 方向是否需要 canonicalize？
- score 使用了什么归一化策略？
- 如果不能进入图，原因是什么？

`ResolvedEdge` 本身只表示已经成功进入图场域的 valid edge。无法路由或被过滤的 relation record 不应静默消失，但它们不应混入 valid ResolvedEdge 主表；它们应进入 `data_layer = relation_record` 的 resolve edges audit summary、samples 或 optional rejected dump。

## TaskEdge

`TaskEdge` 指面向某个具体任务、split 或 fold 的边视图。

它在 `ResolvedEdge` 基础上增加任务语义，例如：

```text
fold_id,
split,
usage_role,
label,
negative_sampling_source,
mask_reason
```

其中 `usage_role` 可以表示：

```text
train_graph, train_label, val_label, test_label, background
```

同一条 `ResolvedEdge` 在不同 fold 中可能扮演不同角色。因此 task/split 信息不应污染 physical graph 本身。

## EdgeResolver

`EdgeResolver` 是计划中的共享服务，用于把 `RelationRecord` 转换为 `ResolvedEdge`。

它应该封装当前散落在 GraphBuilder 或相关逻辑中的路由、合法性检查、方向处理和归一化策略选择，使 diagnostics、GraphBuilder 和 exporter 共享同一套 edge resolution 语义。

概念流程是：

```text
InteractionStore / RelationRecordStore
  -> EdgeResolver
  -> ResolvedEdge view
  -> diagnostics / GraphBuilder / exporter
```

## Relation

`Relation` 是口语化总称。为了避免歧义，代码和文档中应优先使用更具体的 `BaseRelation`、`RelationRecord`、`Edge` 或 `EdgeType`。

## Source Dataset

`source_dataset` 指 relation record、edge 或 node identity 来自哪个数据源，例如 `bindingdb`、`gtopdb`、`brenda`、`stringdb`。

派生边不应伪装成原始事实边。相似性边、算法生成边或诊断派生边应使用明确的派生来源标记。

推荐约定：

```text
computed_from_{function_name}
```

例如：

```text
computed_from_tanimoto_similarity
computed_from_cosine_similarity
computed_from_sequence_identity
```

其中 `function_name` 应来自配置中注册的派生函数名。这样 diagnostics、可解释性报告和下游模型都能区分“原始事实边”和“由哪个算法计算出的派生边”。

## Score

`score` 指边的强度、置信度或相似度。

不同 `EdgeType` 或 `BaseRelation` 的 score 可能有不同来源和含义，因此不能默认跨类型直接比较。文档和 diagnostics 应说明每类 score 的含义、范围和归一化方式。

`raw_score` 和 `score` 应区分：

- `raw_score`：数据源或派生函数产生的原始分数，例如 Ki nM、STRING 0-1000、cosine similarity。
- `score`：面向图模型、diagnostics 或导出的标准化分数。

归一化来源不应混进 `score` 列名，也不应混进 `source_dataset`。推荐单独记录：

```text
normalization_strategy
normalization_params
```

其中 `normalization_strategy` 未来应来自配置中注册的 normalizer 名称。

## Awareness Layers / 约束层

`biology-aware`、`graph-aware` 和 `experiment-aware` 不是三个互斥阶段，
而是 HelixPipe 从一开始就同时携带的三层约束。Pipeline 的阶段化不是把
三者分配给不同阶段，而是按依赖顺序逐步把它们落实为可检查、可审计的产物。

因此，pipeline 边界不表示某个 awareness layer 从无到有，而表示当前产物生命周期的
primary concern 发生切换：record-grounded factual validity、graph construction /
diagnostics、protocol-conditioned fold/view materialization 等 concern 会在不同
pipeline family 中成为主导方面。

`biology-aware` 是基础约束：record、entity 和 relation 首先必须在生物语义、
化学语义或数据源语义上可信，否则后续图结构和实验协议都会建立在错误对象上。

`graph-aware` 依赖 biology-aware。它关注这些可信 record 是否能形成健康的整体图，
例如节点/边规模、连通性、degree、hub、isolated node、edge type 分布和数据源贡献。
在 record processing 早期，整体图对象尚未真正形成，因此 graph-aware 主要通过
audit 的持续统计流和 diagnostics 的图视图预备出来，而不应过早支配 record 丢弃。

`experiment-aware` 依赖 biology-aware 和 graph-aware。它关注模型在某个任务中被允许
看见什么，以及 fold、split、label scope、candidate pool、negative sampling、
cold-start 和 leakage policy 是否构成公平实验。它在 physical graph 之前已经作为
潜在约束存在，但主要在 task graph / split / sampling 阶段显性落实。

因此，HelixPipe 的主线可以理解为：

```text
biology-aware record grounding
  -> graph-aware graph construction and diagnostics
  -> experiment-aware fold/view construction
```

这不是视角替换，而是约束层递进：后者以前者为前提，前者也因后续实验目标而被要求更
可追踪、更可诊断。

## Physical Graph

`Physical Graph` 指经过 Processor、IDMapper、RelationRecord 过滤、EdgeOntology 路由和基础 score 处理后得到的物理底图。

它是任务切分之前的可信图资产，用于后续 split、label generation、diagnostics 和 export。概念上，physical graph 最适合由 `ResolvedEdge` 视图表达，而不是直接由尚未路由的 `RelationRecord` 表达。

在物理图阶段需要区分 record processing 和 graph object 两个状态：

- 在 diagnostics 之前，主要操作对象仍是 record / entity / relation record。此时系统可以
  是 graph-aware 的，但整体图还不能被当作已经稳定存在的研究对象。
- 当 record 被拼装为可诊断的图时，框架中第一次声明并构造出 initial physical graph。
  从这里开始，degree、hub、连通性、component 等图论视角才有明确对象。
- diagnostics 之后可以进行 graph repair / pruning。这一步允许基于图论诊断删减或修正
  图结构，但仍不应加入相似边等建模增强边。
- 经过 diagnostics / repair / pruning 后的图，才是 finalized physical graph，也就是
  task graph construction 的稳定输入。

Global physical graph 的修剪应保守。它主要删除所有实验协议都共享的无效对象或不可用对象，
例如非法 entity、无法路由的 relation、无效 score、无法 canonicalize 的 identity，
或明显不会被任何后续任务使用的孤立对象。复杂的 graph-health pruning 不应默认落在
global physical graph 上，因为 full physical graph 的第一职责是作为所有 protocol / fold
共享的完整、可信、record-grounded 底层事实图，而不是直接成为最适合训练的图。

如果某个 CV protocol、holdout policy 或 fold view 需要进一步保持图健康，应优先通过
protocol / fold-conditioned view 表达。也就是说，底层完整 physical graph 不被删除或改写；
诊断、修剪和修复计划作用在由 protocol / fold 投影出的可见图 view 上，并以 mask、
repair plan、repair reason 和 policy id 保留 provenance。

Physical graph 应满足一个重要不变量：

```text
进入 finalized physical graph 的 node / edge 不应再被质量过滤或语义丢弃。
```

换句话说，会让 relation record、entity 或 resolved edge 被判定为无效的规则，都应发生在 physical graph finalization 之前。后续阶段可以 split、mask、sample、assign role、generate label 或 export view，但不应再把 physical graph 中的事实边解释为 invalid。

如果某条 `RelationRecord` 在 edge resolution、ontology routing、valid node filtering 或 score requirement 中失败，它从未成为 finalized physical graph 的一部分；对应 drop audit 应归入 `data_layer = relation_record` 的编译过程。

## Research Subgraph

`Research Subgraph` / 研究子图指从 finalized physical graph 中选出、供一组正式实验共同
使用的封闭数据范围。它表达“本次研究选择了什么”，不改变未选中物理事实的有效性。

研究子图可以由多个候选经过物理结构和内部增强条件检查后产生。候选报告可以交给用户或
自动策略选择；确认后生成带稳定身份的冻结研究子图，再进入正式 split。用于比较无增强与
有增强的实验应共享同一个冻结研究子图。

候选、统计、随机种子和选择依据是正常实验产物。View 负责只读展示和比较；采样 component
负责生成候选、重新采样、接收选择和冻结。完整语义由 ADR-018 记录。

## Augmented Graph

`Augmented Graph` 指在 finalized physical graph 基础上加入派生边、相似性边、辅助边或算法生成边后的建模图资产。

当一个步骤改变的是“模型可看到哪些额外图事实或派生关系”时，应优先归入 augmented graph，而不是 task graph。它的主语是图事实 / 派生事实本身，例如新增 drug similarity edge、protein similarity edge、pathway membership edge、co-expression edge 或其他实体语义增强边。

它用于表达这类场景：

```text
PhysicalGraph
  + computed_from_tanimoto_similarity
  + computed_from_sequence_similarity
  + computed_from_coexpression
  -> AugmentedGraph
```

Augmented graph 不是“不真实的图”，而是“在物理事实图基础上为建模增强后的图”。它应明确保留 provenance，例如：

```text
source_dataset = computed_from_tanimoto_similarity
normalization_strategy = tanimoto_v1
derived_by = drug_similarity_builder
```

从 physical graph 到 augmented graph 的过程可能新增大量边，也可能过滤派生候选边，因此通常需要 audit。是否需要单独 diagnostics 取决于增强规模和用途：如果增强边显著改变图结构，应运行 augmented graph diagnostics；如果只是轻量补充，可以只保留 audit summary。

增强关系需要区分 candidate 和模型可见 materialization。全局层可以计算、缓存和诊断
augmentation candidates，例如相似度分布、候选边 degree 风险、hub 风险和来源覆盖；
但只要增强边会进入模型 message-passing graph 或改变模型可见世界，其 materialization
就应服从 split、fold、holdout 和 leakage policy。换句话说，可以有全局增强候选资产，
但模型可见增强边应由 experiment-aware 的 protocol / fold-conditioned view 决定。

与 physical graph 类似，augmented graph 的复杂 graph-health pruning 也应优先发生在
protocol / fold-conditioned augmented view 上，而不是直接改写全局增强候选资产。这样既能
诊断增强边对整体结构的潜在影响，也能避免在 CV2 / CV3 / CV4 等协议下让 test entity 或
test-side structure 通过增强边进入训练可见图。

相似性边、共表达边等增强边应理解为 entity-semantic derived edges。它们不是原始 relation record，也不应伪装成实验事实；但它们仍然来自实体属性、生物学语义或化学语义，而不是单纯为了图论拓扑而生成的边。

Augmented graph 不应表达 train / test role、fold、negative label、mask 或 evaluation scope。这些属于 task graph。

## Task Graph

`Task Graph` 指面向某个具体实验任务或 split 产出的图，例如 fold 内训练图、cold-start 训练图、evaluation scope 对应的图。

它强调任务语义和泄漏控制，不应与 physical graph 或 augmented graph 混同。

当一个步骤改变的是“同一批 graph / relation facts 在某个实验任务中如何被使用”时，应优先归入 task graph，而不是 augmented graph。它的主语是实验视图，例如 train graph、test labels、negative samples、fold assignment、cold-start entity set、evaluation scope、pool scope、mask 和 usage role。

Task graph 不应改变 physical facts 的有效性。它应通过 FoldPlan 中命名的
`GraphViewDefinition`、答案集合、
可见性约束和必要的成员索引表达“某条边在当前任务中如何被使用”，而不是从 physical graph
中删除事实或强制给全部关系复制逐行角色字段。

Task graph 也不应被理解为只在纯图论节点/边上操作。任务切分可以继续依赖 relation record、entity ontology 和 provenance，例如 `evaluation_scope`、`pool_scope`、`source_dataset`、node category、relation type 和 cold-start entity set。换句话说，task graph 是从 record/entity 事实主轴派生出的实验视图，而不是把前面的生物学语义压扁成拓扑后再操作。

如果任务图需要使用增强边，应先区分全局候选和 fold 可见边。全局 augmentation candidates
可以作为 graph-aware diagnostics 的对象；但只要某条增强边会进入训练图、message passing
或改变模型可见世界，它就属于 experiment-aware 的 materialization 问题，应由当前 protocol /
fold view 决定是否可见。

因此，`TaskGraph` 可以消费全局增强候选资产，但不应默认消费一个已经无条件 materialized
的全局 augmented graph。对于 CV2 / CV3 / CV4、cold-start 或其他 holdout 协议，增强边
是否进入训练可见图，应与 split / leakage policy、protocol-conditioned diagnostics 和
fold-conditioned repair plan 一起决定。

## GraphViewDefinition / 条件图 View 定义

`GraphViewDefinition` / 条件图 View 定义指对固定研究子图或其他基础产物的一次全局、
有条件、只读访问定义。它描述在某个 fold 和使用阶段中可以读取哪些实体、关系、特征和
派生资产，但不内嵌实际数据，也不隐式产生新事实。

`GraphViewDefinition` 绑定输入产物、Registry、Ontology 和返回对象类型。Selector 表达
字段和主体条件；View 再加入图上下文、实验上下文、集合组合和返回内容。View 可以引用其他 View，
并在类型允许时执行并集、交集和差集。取反必须绑定明确全集。

View 定义保存为不可变查询表达式，再由机械 capability 编译到 SQL、DataFrame 或其他后端。
执行后得到 `GraphViewResult`；需要持久化时形成 `GraphViewArtifact`。具体语法和 API 尚未
实现，长期契约由 ADR-019 记录。

## FoldPlan

`FoldPlan` 指外部实验协议展开后，框架内部使用的不可变 fold 计划。它不继续保留模糊的 CV
preset 或便利布尔开关，而是以具有明确字段语义的 `GraphViewDefinition` 表达各使用阶段的
模型输入和答案集合，例如 `train_inputs`、`train_targets`、`validation_inputs`、
`validation_targets`、`test_inputs` 和 `test_targets`。

实体或关系的角色可以由它属于哪些命名 `GraphViewDefinition` 推导，不要求建立一张复制
全部对象的角色状态表。FoldPlan 还保存输入研究子图身份、fold 身份、来源和跨 View 约束；需要实际数量、重叠、
样例和约束结果时，通过显式只读报告查询获得。

## Graph View Snapshot / Delta

`GraphViewSnapshot` 指任意图视图在某一时刻的诊断快照。只要 physical graph、
global augmentation candidates、fold augmented view、pruned view 或 task graph 能投影成
同一套 graph view schema，就可以生成 snapshot 并进行对比。

典型 snapshot 字段包括：

```text
view_id, graph_layer, protocol_id, fold_id,
node_count, edge_count,
node_type_counts, edge_type_counts, source_dataset_counts,
component_metrics, degree_metrics, hub_table, isolated_node_count
```

`GraphViewDelta` 指两个 graph view snapshots 之间的差异。它应尽量复用同一个比较引擎，
而不是为 `PhysicalGraph -> GlobalAugmentationCandidates`、`GlobalAugmentationCandidates
-> FoldAugmentedView`、`FoldAugmentedView before pruning -> after pruning` 分别写不同逻辑。

典型 delta 字段包括：

```text
left_view_id, right_view_id,
node_delta, edge_delta,
node_type_delta, edge_type_delta, source_delta,
component_delta, degree_delta,
hub_changes,
nodes_added_or_hidden, edges_added_or_hidden,
edges_changed_role, blocked_edges_by_policy,
repair_reason_counts
```

HelixPipe 的 graph view delta 不应只比较拓扑，还应利用 provenance 与 audit 追踪能力解释
变化来源，例如：

- 哪些 `source_dataset` 的边在 protocol / fold view 中被屏蔽。
- 哪些 augmentation policy 或 `derived_by` 来源造成 hub 风险。
- 哪些 node category、edge type 或 base relation 受 pruning 影响最大。
- 哪些增强候选在 CV2 / CV3 / CV4 中无法合法进入训练可见图。
- 最终 fold view 与 full physical graph 相比，是否仍保持主要语义结构。

底层 `GraphViewDelta` 引擎可以通用，但解释模板应随比较对象变化：

- `PhysicalGraph -> GlobalAugmentationCandidates`：解释 augmentation candidate 对事实底座的潜在结构影响。
- `GlobalAugmentationCandidates -> FoldAugmentedView`：解释 protocol / leakage policy 让多少增强候选仍然合法可见。
- `FoldAugmentedView before pruning -> after pruning`：解释 repair / pruning 对图健康的控制效果。
- `FoldAugmentedView fold_i -> fold_j`：解释 fold-to-fold 结构稳定性。
- `PhysicalGraph -> final fold view`：解释最终训练图与原始事实底座之间的距离和 provenance。

## Graph Artifacts / Diagnostics / Repair

Physical graph、global augmentation candidates、protocol / fold-conditioned view 和
repair plan 都应被视为可复用 graph artifacts。尤其是 physical graph 和 global
augmentation candidates，它们通常是反复尝试不同 diagnostics、augmentation materialization
或 pruning policy 的稳定 checkpoint。

Graph artifact 的 manifest 不应重复维护一套临时统计逻辑。它应主要记录索引和 lineage：

```text
artifact_id, artifact_type, schema_version,
input_artifact_ids,
config_hash, policy_hash,
diagnostics_snapshot_id,
repair_plan_id,
audit_trail_id
```

具体的节点/边规模、degree、component、hub、source contribution、edge type 分布等元信息，
应以 `DiagnosticsSnapshot` 为 SSOT。换句话说，diagnostics 不只是报告展示层，它也是 graph
artifact metadata 的主要来源。

`RepairPolicy` / `PrunePolicy` 应优先消费 diagnostics view，而不是各自临时扫描原始图。
给定同一个 artifact、diagnostics snapshot 和 policy config，应能确定性地产生同一个
`RepairPlan`。典型 repair plan 内容包括：

```text
policy_id, policy_version,
node_visible_mask, edge_visible_mask,
repair_reason, affected_counts,
diagnostics_before_id, diagnostics_after_id
```

这样可以形成内聚闭环：

```text
GraphArtifact
  -> DiagnosticsSnapshot
  -> RepairPolicy / PrunePolicy
  -> RepairPlan
  -> GraphViewArtifact
  -> GraphViewDelta
```

这个原则的目的，是让 diagnostics 成为观测接口，让 repair/prune 成为可解释控制动作，
让 artifact dump 成为可复现的实验资产，而不是让每个模块各自重新解释图结构。

## Graph View Meta-Analysis / 图视图元分析愿景

长期来看，HelixPipe 可以把每次固定 seed、固定 fold、固定 policy 的训练 run 变成一条
可分析样本：

```text
(graph diagnostics, augmentation policy, pruning policy, fold protocol)
  -> model performance
```

这意味着研究对象不只是“某个模型在某个数据集上的分数”，还可以是“什么样的 graph view
条件让模型有效或失效”。例如：

- 相似边比例、hub 风险、largest component ratio 与 DTI 指标之间是否有关。
- CV2 / CV3 下 augmentation candidates 的 fold survivability 是否解释性能差异。
- pruning 是提升了泛化，还是删掉了困难样本。
- 不同 seed / fold 的 graph diagnostics 是否解释模型方差。
- 哪些 source dataset、node category 或 edge type 的贡献在健康图视图中稳定有益。

这一愿景可以支持未来的 policy learning 或 AI-assisted graph construction：给定 physical
graph / augmentation candidate diagnostics，推荐 augmentation threshold、hub cap、
pruning rule 或 fold-safe materialization strategy。

这只是长期研究方向，不应成为近期实现负担。若未来实现，也必须避免 meta-overfitting：
policy recommender 的开发数据、验证数据和最终报告数据应区分，不能用同一批 final
performance 无限调策略。

## Seed Usage / 随机种子用途

在 fold、augmentation diagnostics 和 pruning policy 的设计中，随机种子同时可能承担两种
不同职责：

- 作为固定工作台，帮助研究者稳定复现某个 graph view、观察 diagnostics、调整
  augmentation / pruning policy。
- 作为最终评估的一部分，通过多个不同 split seeds 证明结论不是某个偶然划分的产物。

这两个职责应在 manifest、audit 或 diagnostics metadata 中显式声明，而不是只记录一个裸
`seed`。字段命名和 schema 可以后续再定，但原则上应能区分“用于设计 / 调试 / 策略选择的
seed”和“用于最终评估报告的 seed”。

根据固定 seed 的 graph diagnostics 调整 graph construction policy 是可以接受的，但应记录
这些 seeds 参与了策略设计。最终科研结论应在 policy 冻结后，通过未参与调参或另行声明的
evaluation seeds 重新评估。尤其不应根据 final evaluation seeds 的 test performance 反向调
augmentation threshold、hub cap、pruning rule 或其他 policy。

因此，HelixPipe 的可复现记录应逐步覆盖：

```text
seed,
seed usage / role,
policy version,
policy frozen status,
whether graph diagnostics were used for policy tuning,
whether test performance was used for policy tuning
```

核心原则是：随机种子本身不是问题，未声明 seed 的用途和调参关系才会削弱泛化声明。

## Processor

`Processor` 是外部数据源接入器，负责把原始数据翻译成 HelixPipe 的 canonical schema。

Processor 应尽量只处理数据源特定逻辑，不应侵入 IDMapper、InteractionStore、split 或 diagnostics 的核心职责。

从抽象层级看，Processor 是 source-facing component family：它处在 record / 生物语义视角内，会决定哪些 raw rows 进入 canonical records，因此属于需要审计的 component。它可以在目录上单独归入 ingestion / source 接入区域，因为用户更可能新增、修改或配置 processor，而且 processor 需要频繁面对外部 schema、provenance 和数据源版本。

## Entity Enrichment Provider

`Entity Enrichment Provider` 指为 entity/node 补充外部属性的组件。当前代码中的 `StructureProvider` 是 DTI reference workflow 的早期实现，主要负责：

- molecule / drug / ligand -> SMILES
- protein -> sequence

从泛化框架视角看，`structure` 这个词偏 DTI，不适合覆盖所有科研异构图。未来更合理的抽象是可注册的 enrichment provider / attribute provider，由用户声明它负责哪些 node type、查询哪个外部 API 或本地库、产出哪些字段。

例如：

```text
drug -> smiles, inchikey
protein -> sequence
disease -> ontology_id, definition
pathway -> member_genes
cell_line -> tissue, mutation_profile
```

enrichment provider 应与 cache、offline mode、provenance 和 diagnostics audit 打通。它至少应能报告 input count、cache hit、fetched count、failed count 和 failure reason。

## Diagnostics

`diagnostics` 指对一个已经形成明确预期的图产物进行质量诊断。

它和 `audit` 的边界是：

- `audit`：审计执行过程是否按配置正确发生，例如读入多少、过滤多少、为什么丢弃、由哪个 component 导致。
- `diagnostics`：诊断一个确定产物是否符合预期，例如 finalized physical graph 是否过稀、hub 是否异常、score 是否可疑、task split 是否泄漏。

因此，`RelationRecord` 层通常不作为独立 diagnostics target。它是输入事实层和编译过程，应主要由 `AuditTrail` 解释。真正的 diagnostics target 主要是：

- `physical_graph`：finalized physical graph，最核心的图结构诊断对象。
- `augmented_graph`：可选诊断对象，当派生/辅助边显著改变图结构时启用。
- `task_graph`：任务视图诊断对象，关注 split、fold、label 和 leakage。

quality rule / check 不需要单独形成一套平行注册系统。它可以作为一种 diagnostic metric：同样返回 `MetricResult`，只是在 `warnings` 和 `severity` 中表达阈值判断结果。

## AuditStepSummary

状态：已从当前实现主线删除。以下内容仅保留为旧 summary 模型的历史背景；新代码不应
继续依赖或重新导出 `AuditStepSummary`。

`AuditStepSummary` 指一个 pipeline step 的审计汇总。它回答的是：“这个流程步骤整体对数据做了什么？”

这里需要区分两个层级：

- `data_layer`：审计所处的数据语义层，例如 `relation_record`、`graph_augmentation`、`task_graph`。
- `pipeline_step`：主流水线中的具体审计汇总动作，例如 `load_records`、`validate_entities`、`resolve_edges`、`split_records`。

典型内容包括：

```text
data_layer,
pipeline_step,
input_count,
output_count,
dropped_count,
drop_reason_counts,
group_counts,
sample_records,
component_summaries,
warnings,
optional rejected_dump_path
```

`AuditStepSummary` 是当前代码中的 step-level 过渡结构。目标架构不再把它作为流程内
事实层或长期兼容 API；它应被 `AuditLedger` 中的 `AuditFact` 和后续 View API
projection 取代。

主数据流和审计流应该分离：主流程只把 kept/output data 传给下一阶段；被丢弃的数据进入 audit summary、可选 samples 或可选 full dump，不应长期污染主图对象。

`AuditStepSummary` 不应在业务代码中裸构造。step 可以使用通用 step 模板，也可以使用靠近业务语义的薄 builder，但最终应通过统一模板 / 工厂函数生成 summary。调用方可以决定传入哪些 `metadata`、component summaries 或 event payload，但不应自由改变顶层字段的含义。

pipeline step 应被视为一个微型编排器。它对应一个独立动作，负责实例化或调用 component/service、编排执行、接收业务输出和 component summary / component result，并生成自己的 `AuditStepSummary`。顶层 pipeline 应主要串联这些 step，而不是长期承载每个 step 的内部执行细节。

`AuditStepSummary.warnings` 是 step-level 的通用兜底字段，用于记录编排、dispatch、contract 衔接或 overview projection 中观察到的非正常情况。它不是常规业务 drop 通道，不应参与 `drop_reason_counts` 的自动归因。若某个 warning 长期稳定出现并代表预期中的业务筛除，应优先补上游 validation / processor component，或把该逻辑提升为正式 component。

`AuditWarning` 应是结构化对象，而不是自由文本。典型字段包括：

```text
code,
message,
owner,
count,
affected_record_samples,
metadata
```

其中 `affected_record_samples` 只保存少量证据样本，不承诺完整记录集合；完整记录若需要保留，应由未来 artifact reference / dump manifest 表达，而不是直接塞入 step summary。

对于表格形态清晰的 component，component 内部负责产生输入表、输出表和可选 rejected side table，并调用统一 collector 完成统计。Step 只消费 component result，不应接收 component 的 side table 后替 component 生成 summary。主流程临时表不应强制携带全局 `status` 字段，`drop_reason` 也不应成为 kept 主表的标准列。

对于同一 step 产生的平行产物，例如 task graph 的多个 fold，不应把 fold 建模为 `component`。fold 是 step 产物的 view dimension，应放入 step metadata：

```text
metadata.view_kind = fold
metadata.view_id = fold_1
metadata.fold_idx = 1
metadata.fold_count = 5
```

这让 `component` 继续表示真实动作责任来源，而 fold 只是 View 坐标。当前实现中的
`TaskRecordPartitioner`、`EvaluableLabelSplitter` 和 `BackgroundLeakageFilter` 不再被视为
未来必须保留的三个责任边界；统一 fold 角色与可见性动作及未来 `NegativeSampler` 才应按
实际动作边界产生审计解释。

## AuditComponentSummary

状态：已从当前实现主线删除。以下内容仅保留为旧 component summary 模型的历史背景；
新 component 应优先产出 record-level `AuditFact`。

`AuditComponentSummary` 指 `AuditStepSummary` 下的组件级审计记录。

它也应携带上级上下文，便于树状展示或扁平化成表：

```text
data_layer,
pipeline_step,
component,
input_count,
output_count,
dropped_count,
drop_reason_counts,
group_counts,
sample_records,
metadata
```

`component` 表示具体执行者，例如 `BindingDBProcessor`、`EntityValidator`、`EdgeResolver` 或用户注册的自定义组件。它不等同于 `pipeline_step`：一个 step 可以包含多个 component。

`AuditComponentSummary` 是当前代码中的组件级过渡结构。它不应作为长期兼容 API 继续扩展。
component 的目标职责应收敛为产出业务 data / artifacts 和 record-level `AuditFact`；
component-level counts、samples 或 overview 应由后续 query / projection 得到。

Component 内部可以采用两种生成方式：

- collector-derived：简单组件在内部整理 input/output/rejected side table，并调用 `AuditComponentContext` / `AuditCollector` 根据 `drop_reason`、`group_by` 等统一计算 counts、samples 和 group summary。
- component-authored：复杂组件在内部通过统一模板 / 工厂函数生成 `AuditComponentSummary`，用于保留靠近该组件业务条件的 metadata，例如负采样候选池大小、碰撞次数、重试上限是否触发、外部 API cache hit 等。Metadata 不是私有黑盒；它是受控扩展面，step-level view API 和未来更高层用户接口可以基于它查询、聚合或展示。后续可以通过注册 schema、metadata spec 或 `AuditFact` 让这些字段更直接地暴露给顶层用户。

无论哪种生成方式，组件级 summary 都必须遵守统一顶层字段；业务专属信息应放入 `metadata`，而不是新增不稳定顶层字段。

因此，audit 的扩展性不应来自“谁都能扩展 summary 顶层 schema”，而应来自受控的 `metadata`、`DropEvent` 与未来 `AuditFact` 事实层。模板函数负责保护公共契约；component/step 负责决定哪些业务事实需要进入 metadata、聚合 drop projection 或未来的细颗粒度 fact。

不建议把 `operation` 作为必需字段。组件的动作语义通常可以从 `pipeline_step` 和 `component` 中获得；若某个组件确实需要额外描述动作类型，可放入 `metadata`。

`pipeline_step` 切分审计问题，`component` 切分责任来源。多个 component 放在同一 step 下，
应当是平行同构，或性质不同但紧密互补、共同回答同一个审计问题。它们可以存在先后依赖，
但代码顺序本身不能证明 component 边界。`split_records` 的旧三段实现曾分别处理 evaluable /
background、train / test labels 和 background leakage；ADR-019 已将其未来语义改为一个统一
fold 角色与可见性动作，内部多个查询由 FoldPlan 约束。若多个动作分别回答不同审计问题，
仍应拆成多个 step。

`data_processing/services/` 是 component/service 的主要落点，但不是所有 service 都是 audit component。基础结构如 `InteractionStore`、`IDMapper`、`SelectorExecutor` 是 component dependency；直接执行 pipeline 语义动作并生成或参与 `AuditComponentSummary` 的 service 才是 audit component。step 可以依赖并理解自己编排的 component result，但这种依赖应局部停留在 step 内，不向更上层 pipeline 扩散。

例如：

```text
load_records
  -> BindingDBProcessor
  -> BRENDAProcessor
  -> STRINGDBProcessor
```

这里多个 processor 是平行同构组件。

而 task graph 构建中：

```text
split_records
sample_label_pairs
build_train_graph
export_task_artifacts
```

通常应是多个 step；它们不应只是因为在同一个函数中顺序执行，就被压进同一个 `build_task_graph` step 的 component 列表。

## ComponentResult / StepResult

`ComponentResult` 和 `StepResult` 是 component / pipeline step 返回值的轻量字段契约。它们不要求继承统一基类，但应优先暴露两个稳定字段：

```text
data
audit_facts
```

`data` 保存业务产物，形状由当前 component 或 step 自己定义。例如 entity validator component 的 `data` 可以是 valid mask 或 valid indices；task split step 的 `data` 可以是 train graph store、train labels store、test store 和 cold-start context。

`audit_facts` 保存 component-authored record-level facts。step result 可以携带临时
overview `metadata` 或 `warnings`，但不应重新引入 summary 作为事实层。

这个契约的目的不是提前抽象复杂泛型，而是让上层 pipeline 能稳定地区分业务流和审计流：

- 上层从 `data` 取得继续编译所需的业务对象。
- 上层从 `audit_facts` 取得可追加到 `AuditLedger` 的审计事实。
- audit 不应污染业务主数据；rejected side table、`drop_reason` 和 samples 可以在 component/step 内部临时存在，用于生成 summary 后从主路径移除。

若 result 还需要携带 fold、view、seed 或生命周期上下文，可以额外添加明确命名的 context 字段，例如 `fold_context`。这些上下文不应替代 `data` / `audit_summary` 两个主字段。

## AuditTrail

状态：已从当前实现主线删除，并被 `AuditLedger` 取代。以下内容仅保留为旧模型背景。

`AuditTrail` 指一次 pipeline run 的审计容器。

它不是新的 pipeline 阶段，而是多个 `AuditStepSummary` 的集合，用于统一传递和查询 audit 结果：

```text
AuditTrail
  -> AuditStepSummary(data_layer=relation_record, pipeline_step=load_records)
  -> AuditStepSummary(data_layer=relation_record, pipeline_step=validate_entities)
  -> AuditStepSummary(data_layer=relation_record, pipeline_step=resolve_edges)
  -> AuditStepSummary(data_layer=graph_augmentation, pipeline_step=build_derived_edges)
  -> AuditStepSummary(data_layer=task_graph, pipeline_step=split_records)
```

Diagnostics 应消费 `AuditTrail` 或其中的 summary 结构，而不是直接依赖各阶段临时 DataFrame 中的 `drop_reason` 列。

`AuditTrail` 的所有权属于 run orchestrator，例如 `main_pipeline`。会追加 audit step 的 compilation pipeline 应接收外部传入的 `AuditTrail` 并返回它；如果 pipeline 被单独调用且没有传入 trail，可以创建一个 local trail。component/service 不应持有 `AuditTrail`。

`AuditPipelineContext`、`AuditStepContext` 和 `AuditComponentContext` 是不可变的 audit 坐标模板，用于减少重复手写 `data_layer`、`pipeline_step` 和 `component`。它们只表达观测坐标，不持有 `AuditTrail`，不负责生命周期，也不应变成可变全局 context。

诊断流程通常消费 `AuditTrail`，不向其中追加 data-change audit step。diagnostics 自身的运行信息属于 diagnostics report metadata，而不是数据编译 audit。

长期命名上，`AuditTrail` 更适合演进或重命名为 `AuditLedger`。`Trail` 容易暗示
按流程路径组织的叙事轨迹，而未来底层更接近 append-only 的事实账本：

```text
AuditLedger
  facts: list[AuditFact]
  run_metadata
```

`AuditLedger` 的职责是保存一次运行产生的扁平 facts 和必要 run metadata，而不是保存
某个固定展示顺序的 summary tree。后续实现应直接迁移到 `AuditLedger` 语义，不需要把
`AuditTrail` 保留为长期兼容名。

## AuditFact

`AuditFact` 指未来 audit-view 的细颗粒度事实单元。它表示某个 component 对某个
可定位 subject 产生的一条可查询语义事实，而不是运行日志或简单统计事件。它服务于
record 命运解释：v0 的 subject 应收敛为 entity record 或 relation record，而不是把
graph artifact、step 或 view 都提前升格为 subject。

建议字段包括：

```text
context,
subject_selector,
event,
metadata
```

`context` 复用 `AuditPipelineContext`、`AuditStepContext` 或
`AuditComponentContext` 这样的不可变坐标 helper。它承载 `data_layer`、
`pipeline_step`、`component` 和可选的 `fold_id` 等坐标；不另设一套平行的
`AuditCoordinate`。`data_layer` 表示当前 step 中哪一种 awareness / pipeline
concern 占主导，不表示 audit fact 自己看见了 graph edge 或 artifact。

`subject_selector` 是 selector-shaped record descriptor，用于描述这条 fact 作用于
哪个 entity record 或 relation record。它不应另起 `AuditSubject` wrapper；v0 中
`SubjectSelector` 应理解为类型安全 union：

```text
SubjectSelector = EntitySelector | RelationSelector
```

`EntitySelector` 和 `RelationSelector` 是 HelixPipe 的 biological subject language，
不应长期保留 `Config` 后缀，也不应从属于 store 或 IDMapper。它们可以被 view API、
audit、IDMapper、InteractionStore、TaskGraph 和 exporter 共同识别；各 backend 负责把
selector 编译到自己的内部定位系统。

v0 的 `EntitySelector` 应保持小而结构化，核心字段为：

```text
auth_ids,
node_types,
node_categories,
sources
```

其中 `auth_ids` 是 selector 的生物学 / 数据原生身份字段；`LogicID` 属于
IDMapper、图构建和训练视角，不进入 selector 核心。需要互转时，由 IDMapper 负责
`EntitySelector(auth_ids=...) <-> LogicID` 映射。raw id、source-local id 或更细的
source reference 暂不进入 v0 顶层字段；若未来确实需要，应作为明确结构化字段补入，而
不是通过兜底 metadata 扩展。

Selector 不应包含兜底 `metadata` 字段。它是最细颗粒度的 biological subject
descriptor，表达的是框架应能稳定理解的实体 / 关系事实，而不是 component-local 的
自定义解释面。如果某类 entity 或 relation 需要额外字段才能被稳定选择，那么该字段应被
提升为显式结构化 selector 字段；如果某些记录缺少这个字段，应优先视为数据补齐或
schema 演进问题，而不是允许每个 component 通过自由 metadata 临时扩展 selector 语义。

v0 的 `RelationSelector` 应由 biological relation 本身定义：

```text
source: EntitySelector,
target: EntitySelector,
relation_types,
sources,
directed: bool = False
```

Relation selector 不以 record id 为核心身份。Relation 从 audit / biology-aware 视角看，
由两端 entity、relation type 和 source / evidence 这类显式字段确定；row id、storage ref
或 graph edge id 只是后端调试或训练实现细节。`directed=False` 表示 source / target 可以
按无向关系匹配；`directed=True` 表示 source -> target 顺序有语义。`sources` 默认采用
any-match 语义，精确 source set 匹配可在未来以显式 operator 扩展。

`event` 描述 component 对该 subject 发生了什么动作或非默认命运变化。建议结构为：

```text
event_type,
event_code,
condition_code,
detail
```

`event_type` 是少数跨 component 可联合查询的通用动词，例如 `dropped`、`blocked`、
`masked`、`assigned`、`resolved`、`created`、`updated` 或 `warned`。`event_code`
和 `condition_code` 是 component-local 的稳定机器码；常规查询应绑定
`pipeline_step` / `component` 使用，不应假设跨 component 的同名 event code 具有
统一统计语义。`condition_code` 表示当前 event 的直接触发条件或结果分支，而不是
policy id。`detail` 是可选的 component 承诺型结构化证据：只有 code 无法安全表达
本次决定时才使用，例如 failed criteria 的实际值、有效阈值和 policy source，或
resolved target、split role、leakage rule。大多数简单 event 可以保持空 detail；完整
policy artifact、全量 properties 或完整 config 不应复制进每条 fact。`event` 自身不再
另设兜底 metadata；尚未稳定、component-local 或临时信息放在 `AuditFact.metadata`。

当一次 event 存在多个彼此独立的直接条件，且单个 code 会造成虚假归因时，
`condition_code` 可以为空；component 应在其稳定 `detail` contract 中记录这些条件，
而不引入汇总用的伪 condition code。

`AuditFact` 的目标不是取代 `AuditStepSummary` / `AuditComponentSummary`，而是成为
它们背后的 richer factual base。Summary、counts、sample records、tables 和报告
应逐步被理解为基于 `AuditFact` 的 projection / materialized view。这样 view API
可以提供灵活查询，而不需要每个 step / pipeline 自行发明厚重、不可迁移的中层结构。

当前代码中的 `DropEvent` 不是 `AuditFact`。`DropEvent` 是由 `drop_reason_counts`
派生的 legacy aggregate projection；它适合表达某个 component 因某个 reason 丢弃了
多少条 record，不承诺保存每条 record 的完整证据，也不应作为未来事实层继续扩展。

## AuditView API / AuditViewRecipe / AuditProjection

`AuditView API` 指读取 `AuditLedger` / `AuditTrail`、artifacts 和必要 context metadata
的查询执行框架。它是能力层，负责让用户或默认脚本按 context、subject selector、
event selector、artifact reference 和聚合规则查看 audit facts。

`AuditViewRecipe` 指一份可保存、可复用、可覆盖的 view 查询定义，类似 SQL 脚本或
view definition。它描述“要怎么看”，而不是自己保存事实。Recipe 属于 facts 之外的
projection 层，不需要在 `AuditFact` / `AuditLedger` v0 中抢先实现。典型 recipe 可以声明：

```text
name,
context_selector,
subject_selector,
event_selector,
group_by,
metrics,
samples,
future artifact joins
```

`AuditProjection` 指 recipe 或 query helper 执行后的物化结果，类似查询结果表或
materialized view。它可以是 counts、table、sample records、chart-ready data 或
report block。旧的 `AuditStepSummary`、`AuditComponentSummary`、`DropEvent` 和
`drop_reason_counts` 都应逐步迁移为 projection 结果，或在 fact layer 足够后直接废除，
而不是作为底层事实层保留。

三者关系是：

```text
AuditView API executes AuditViewRecipe -> AuditProjection
```

因此，summary 这个词应逐步退出现代设计语义。新设计应优先使用 `AuditLedger`、
`AuditFact`、`AuditProjection` 和必要时的 `AuditViewRecipe` 这组名称。Artifact join
推迟到基本 facts 查询闭环稳定之后。

## DropReasonSpec / DropEvent

状态：已从当前实现主线删除。drop reason 应作为 `AuditFact.event_code`、
`condition_code` 或 `event.detail` 中的稳定字段表达；聚合展示由 projection 生成。

`drop_reason` 应使用稳定机器码，而不是自然语言，例如：

```text
invalid_uniprot_id
missing_required_field
disabled_by_relation_flag
unresolved_node
invalid_edge_ontology
```

长期建议用 `DropReasonSpec` 注册这些机器码，核心组件和用户自定义组件都可以声明自己可能产生的 drop reasons：

```text
code,
label,
description,
severity,
owner
```

`AuditCollector` 本身不应理解某个 reason 的业务含义。它只负责聚合 `drop_reason_counts`，并可对未注册 reason 给出 warning。具体 reason 的自然语言解释、严重程度和建议可以由 registry、模板或用户插件提供。

`DropEvent` 指聚合后的结构化丢弃/过滤 projection。它比纯字符串 `drop_reason` 更适合
当前 JSON/report 输出，但长期不应继续扩展为事实层；未来应逐步由 `AuditFact` +
projection 生成。

推荐字段包括：

```text
data_layer,
pipeline_step,
component,
reason_code,
message,
count,
metadata
```

例如：

```text
data_layer = relation_record
pipeline_step = validate_entities
component = bindingdb_affinity_filter
reason_code = affinity_out_of_range
metadata = {threshold: 0.8}
```

对用户展示时，`DropEvent` 可以渲染成自然语言、Markdown 表格或 JSON；内部统计时应优先使用稳定的 `reason_code` 和 `component`。

长期来看，audit 也应遵循 HelixPipe 一贯的 SSOT 与分层原则：`AuditFact` 是事实层，
`DropEvent`、counts / tables / summaries 是 materialized views，report 是展示层。

复杂业务语义应优先沉淀到 `AuditFact.event.detail` 层，而不是让 summary 传递契约
无限膨胀。`AuditFact.metadata` 用于记录尚未稳定成公共 event detail 的局部上下文，
例如临时调试字段、cache 状态或 component-local 过渡信息；`DropEvent` 用于记录聚合后
的 dropped-record projection，例如原因码、数量、责任 component 和可解释消息。

当前第一版中的 `drop_reason_counts`、`output_group_counts` 和 `dropped_group_counts` 可以理解为常用 audit views 的预计算结果，而不是最终的唯一事实来源。未来当 audit 明细足够丰富时，可以逐步演化为：

```text
AuditFact
  -> AuditView / query API
  -> counts, tables, renderer, exporter
```

短期不引入独立 `AuditView` 或声明式 query 系统，避免在真实 audit 数据不足时过早抽象。等 processor、validator、edge resolver、task split 和 baseline export 都能稳定产生 audit summary 后，再考虑把部分预聚合字段统一为 event-derived views。

## DiagnosticPack

`DiagnosticPack` 指面向某个 diagnostics target 的可复用 metric 集合。

短期建议保持简单：

```text
DiagnosticPack
  target: physical_graph | augmented_graph | task_graph
  level: basic | standard | debug
  include_audit_summary: bool
  metrics: list[metric_name]
```

`DiagnosticPack` 不负责定义复杂的 audit query 规则。audit 展示可以先由 diagnostics pipeline 根据 target 默认引用相关 `AuditTrail` summary。未来如果确实需要更细粒度控制，再引入 audit section / audit view 配置。

`RelationRecord` 不需要默认拥有独立 diagnostic pack。它的主要职责是通过 audit 解释数据编译过程；如果未来某个项目确实希望对 raw relation records 做 profiling，可以作为显式 opt-in metric，而不是框架默认对称阶段。

长期目标是让用户能在外部注册自己的 processor、validator、filter、normalizer 和
diagnostic pack，并让这些组件提供 component-scoped 的 `AuditEventSpec` 声明。这样用户
可以不改核心代码，也能掌控自己的数据清洗逻辑、事件描述和诊断解释。

## DiagnosticReport

`DiagnosticReport` 指一个 diagnostics target 的结构化报告对象。它负责汇总 metadata、metric results、warnings、plots、输出引用，以及可选的 audit summary 引用。

当前不急于引入正式的 report-level executive summary 抽象。原因是最终摘要很可能同时来自：

- metrics：图结构和数据分布画像。
- audit：数据编译过程中的 kept/dropped/change summary。
- warning metrics：带阈值判断的 metric，例如过高 drop rate、可疑 score 范围、split leakage。

因此，当前阶段可以在 renderer 中提供轻量 overview，例如节点数、关系记录数、最大连通分量比例和 warning 数量；但不要把它设计成稳定核心模型。等 `AuditTrail`、`DiagnosticPack` 和 warning metric 的职责更清楚后，再统一设计正式的 report summary / finding 结构。

## Diagnostic Metric

`Diagnostic Metric` 指可复用的图结构、任务质量或 warning rule 函数，例如节点/边规模、类型分布、关系分布、连通性、度分布、score 异常、泄漏检查。

长期目标是让新 metric 能像公式一样接入 diagnostics。Graph / task metric 只能通过
`GraphViewDefinition`、SubjectSelector、绑定 reference View 的图结构条件和显式计算参数
看见图；它不理解 pipeline stage、preset、FoldPlan、知名 View、底层 DataFrame 或存储后端。
这些外部坐标只负责生成或定位 metric 实际消费的 View。

Graph / task metric 从完成 biology -> graph 编译的 canonical node / edge 开始工作。Relation
records 的去重、冲突消解、聚合、路由和平行边 policy 必须在进入 metric 前完成，并由 Audit
保留 drop / duplicate 原因或 record-to-edge lineage。Metric 不把 relation fact、resolved
relation 和 topology edge 当作可以自行切换的查询层级；追溯 biological 来源属于 provenance
与 Audit 下钻。Metric 可以查询已注册到 graph facts 的领域属性，但不直接解析分子结构、蛋白质
序列、embedding 或其他领域载荷。

metric 可以分为两类，但共享同一个接口：

- profiling metric：计算画像，例如 degree、component、source contribution。
- warning metric：计算规则并设置 `warnings` / `severity`，例如 raw_score sentinel、drop rate 过高、cold-start 泄漏。

不建议短期引入独立 `CheckRegistry`。Metric 的输入 View、公式参数和依赖应显式进入不可变
计算计划；不要让自定义函数从不透明的 pipeline metadata 中重新解释实验范围。

## Metric Result / Metric 结果

`MetricResult` 的长期语义不是只有 summary、table、plot 和 warning 的报告片段，而是绑定
metric formula、实际输入 View、参数、identity space 和来源的只读计算产物。它可以包含或
引用 canonical node-level / edge-level 的主体计算值与不可变 member set，使结果能够下钻、被
View 引用，也能成为其他 metric 的输入。

同一个 finalized Physical Graph 及其派生 View 共享版本化 identity space。主体级结果使用
该空间中的 typed subject ID 建立索引；当前 `LogicID` 可以作为同一空间内的紧凑实体索引，
但不能脱离 identity space 单独解释。跨空间比较需要通过 canonical identity 显式映射。

Metric 之间的依赖应编译为不可变计算计划，由框架检查依赖环、执行顺序、缓存和 View / 身份
兼容性。跨 View metric 可以机械比较多个 View-bound result，但只对身份语义兼容的 canonical
node / edge 进行对齐；record resolution 与 aggregation 不是 metric 可选择的比较层级。

Metric result 中的分量、社区或自定义 group ID 只在本次 metric run 内稳定；组内成员仍引用
全局主体身份。这些结果属于 diagnostics 产物，不自动成为新的 biological subject、关系事实
或 graph state。

概念上可以压缩为：

```text
RelationRecord / Entity: 输入事实如何被编译，由 audit 解释
PhysicalGraph: finalized 物理图是什么样，由 diagnostics 诊断
AugmentedGraph: 建模增强图是否仍合理，可选 diagnostics
TaskGraph: 图被切成实验任务后是否可信，由 diagnostics 诊断
```
