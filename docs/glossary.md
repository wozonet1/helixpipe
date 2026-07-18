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

`Capability` / 基础能力指可复用的函数、算法、外部库适配或轻量服务。它提供底层能力，但不直接代表用户可理解的审计责任来源，因此默认不 author `AuditFact`。例：SMILES canonicalization、molecular property calculation、UniProt accession format check。

`Component` / 业务组件指面向一个审计责任来源、并可能改变 record 命运或后续数据世界的业务处理单元。它调用 capability，消费或产生 core object / DataFrame / 领域数据，并从这一层开始承担审计职责：需要时应返回 `data` 和 record-level `AuditFact`。当前 Component 都是这种 data-affecting action。只读 Metric 只是计算机械能力；以 QueryView 和 Metric 为主体并最终停在观察结果的组合才是 Diagnostics workflow。若 Component 消费 MetricComputation 并推进主干，该 Metric 是 Component 的 policy evidence，而不是最终 Diagnostics。不要再用“叶子 Computation”作为对象类别。例：`MoleculeEntityValidator`、`ProteinEntityValidator`，以及未来统一拥有 fold 角色与可见性分配的动作组件。

`Step` / 流程步骤指一个用户可理解的局部审计问题或编译关注点对应的组合编排器。Step 可以递归嵌套 Components 或其他 Steps；最内层同一 Step 直接拥有的 Components 是无相互依赖的组合关系。Step 不拥有稳定 ResultBundle 或独立复现身份，实现中的临时返回对象只服务本轮编排。例：`validate_entities`、`split_records`。

`Pipeline` / 流程是具有运行生命周期的根级组合 Computation。它组织 Step DAG，并产生一个语义自洽、可被下游独立消费且具有完整逻辑 checkpoint 的产物。下游 Pipeline 只引用上游 PipelineComputationID，不把其内部 Step / Component context 重新列为直接依赖；框架仍保存可查询的 ancestry。Pipeline 负责自身 artifact、fact append points / audit segment、产物落盘和可选 diagnostics 调度；共享 run-level `AuditLedger` 由 root run orchestrator 拥有，standalone Pipeline 可以创建 local ledger。

`Component` 的第一性质是 audit responsibility unit，而不是普通代码复用单元。判断一个对象是否是 component，优先看它是否处在 record / entity / graph / task compilation 的研究对象生命周期内，是否会读入、过滤、改写、归一化、采样、切分或解释一批研究对象，以及用户是否需要知道它保留了什么、丢弃了什么、为什么。

`Step` 和 `Pipeline` 都使用组合编排能力，但复现职责不同。Step 可以产生临时 overview metadata，
却不成为新的事实或 checkpoint 来源；Pipeline 管理 `AuditLedger` 和完整产物生命周期。事实来源
仍是 component-authored `AuditFact`，overview 则由 query / projection 生成。

Step 边界来自 local aspect / audit question，而不是函数长度、文件边界或实现方便性。Pipeline
边界则来自产物的语义闭合：当前组合是否产生了一个下游无需理解内部 context、可以独立恢复的
完整数据世界。Primary concern 的切换常常提示新的 Pipeline 可能成立，但只有完整产物与 checkpoint
契约才使它成为根级复现边界。

`physical_graph`、`augmented_graph`、`task_graph`、`feature` 等不再作为通用架构层级里的 `stage` 概念使用。它们应按语境理解为 data layer、artifact layer、diagnostics target 或 pipeline family，不等于单一固定流程。不同项目、输入来源或实验协议可以在同一 data layer / artifact layer 下定义不同 pipeline。

Step 是 pipeline 内可递归组合的编排单元，不应被当作无上下文的通用函数。一个 step 的边界应
来自它回答的 local aspect / audit question，例如实体完整性、实体准入严谨性、关系归一化、
fold view 可见性或 leakage policy，而不是来自连续代码片段是否刚好相邻。跨场景复用时，优先
复用 component / capability；需要组合一组 Steps 时可以再包一层 Step。只有这组编排产生新的
自洽 checkpoint 产物时，才应提升为 Pipeline。

`Exporter` 默认不是 data compilation component。进入 exporter 前，record、graph、task split、
负采样、fold identity 和 node mapping 应已经确定；exporter 只把既定训练/导出产物翻译成外部
格式。它可以产出 export manifest、schema version、file list 或 artifact metadata，但通常不应
追加 data-change `AuditFact`。若 source record 在编译或 data-affecting sampling 中被排除，应回到
owning filter / resolver / sampler 的 AuditFact；若只是当前 fold 不可见，应查询 per-fold manifest /
provenance / Metrics。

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

策略计算本身通常不改变数据命运，因此默认不是独立 component，也不单独 author
`AuditFact`。但它决定后续执行动作如何解释和处理数据，因此它的
artifact 或摘要应按需进入所属 component 的 `metadata`、sample evidence、未来
view material 或 `AuditFact` evidence。

`Policy computation` 和 `execution` 可以在代码文件上拆开，但不应被理解为两个可独立跨动作复用的语义对象。真正应复用的是二者组成的最小语义动作：

```text
policy computation + execution + audit responsibility = auditable action / component
```

这一动作边界同时服从统一的 computation-aware（计算依赖意识）拆解。它不是新的 pipeline
阶段，而是要求每个可重放计算在执行前回答四个问题：读取哪个数据世界，执行哪个完整语义动作，
此前哪些主干计算构成当前上下文，以及还有哪些 seed、规则版本或实现条件会改变结果。

```text
Computation
  = Data
  + Action / Policy
  + Context / Composition
  + behavior-affecting conditions
```

在编译阶段，`Data` 默认是完整 `SourceSnapshot`，`Action / Policy` 是 owning Component 的定义与
本次绑定策略，`Context` 是 thin sequential computation hub（时序计算汇合点；此前暂称
`CompilationComposition`）：它只记录此前已经成立、并决定当前
数据处理世界的直接语义依赖，不是 pipeline 展示位置，也不物化前一个物理结果。每个当前
Component 都可能影响数据，因此其 Computation 会扩展这个 Composition；`AuditFact` 和 audit
segment 是 Component 的输出证据，不是另一个 Component。

在 canonical graph 之后，同一拆解表现为 graph-producing Computation 提供 `Data`，
`GraphViewDefinition` 提供只读 `Action`，最新 sequential computation hub（此前暂称
`GraphComposition`）提供 thin `Context`。View 因而是
只读 Computation；Metric 提供可复用的只读计算机械能力。只有当 QueryView / Metric 组合最终
停在观察结果时，它才构成 Diagnostics workflow。这种同构统一了前后两层的
依赖与身份方法，但不抹平 Component 写数据与 View 只读之间的责任差异。

`CompilationComposition` / `GraphComposition` 只是此前的工作名称，不是已经固定的 class 或
API。SourceSnapshot
发生变化时，默认使相关 ComponentComputation 失效；单个 source asset 未变不足以自动证明局部
复用安全，因为新增或删除的输入可能改变 resolve、deduplicate、aggregate 等动作对既有记录的
结果。跨 snapshot 的精确局部复用属于未来 delta run；无法证明与完整重放等价时必须完整重算。

如果另一个调用方需要同一套 policy，优先复用完整 action/component；如果现有 action 不能覆盖新的调用场景，应扩展 action 的输入、输出或执行能力，而不是只把内部 policy builder 抽走给另一个 executor 使用。只有真正无语义的底层计算，例如 molecular property calculation、ID format check 或通用 criteria evaluator，才应作为 capability 独立复用。

Processor 是 source-facing orchestrator。当前 processor 内部直接执行的过滤、清洗或转换逻辑，可以被理解为尚未纳入统一 step-component 审计结构的 source-facing action。未来如果这些动作需要进入统一 audit/view 体系，应优先提取或复用完整 component/action，而不是让 processor 直接复用其他 component 内部的 policy builder。

最内层同一 Step 直接拥有的 Components 只能是互不依赖的并行组合。若后一个 Component 必须
消费前一个 Component 的 data、context 或 policy artifact，应把二者放入具有因果顺序的前后
Steps / SequentialComputationHub；如果二者共同拥有一个不可分割的策略责任，则合并为一个
Component。代码中的连续调用本身不能绕过这条规则。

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

## ComputationHub

`ComputationHub` / 计算依赖汇合点指不物化数据、只为下游压缩并传递 Computation 依赖的 thin
不可变对象。它不是执行动作，没有 ResultBundle。当前区分两个关系不同的变体，最终 class 名仍
待接口设计时确认：

- `ParallelComputationHub` 用稳定 keyed mapping 组合互不依赖的 children。成员顺序不进入身份；
  children 必须互不冲突、可交换，或具有显式确定的合并规则。FoldPlan 是它的领域化用途。
- `SequentialComputationHub` 记录有因果先后的主干推进。顺序进入身份，下游依赖最新 hub，再经
  Computation DAG 下钻 ancestry。此前的 `CompilationComposition` / `GraphComposition` 属于这一
  角色的工作名称。

PipelineDefinition 把任意 Step 嵌套规范化为 Component / Hub DAG。Step 名称、嵌套和展示顺序不
进入身份；Component 依赖 hub，Pipeline 依赖内部 DAG，hub 或 child 不反向依赖其外部组织者。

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
RelationRecord -> ResolvedEdge -> PhysicalGraph -> FrozenResearchGraph -> per-fold TaskGraph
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

`ResolvedEdge` 本身只表示已经成功进入图场域的 valid edge。无法路由或被过滤的 relation record
不应静默消失，但它们不应混入 valid ResolvedEdge 主表；`EdgeResolver` 应为其返回
`data_layer = relation_record` 的 record-level `AuditFact`，并可附加 rejected payload binding。
Counts、samples 和 overview 由 ledger projection 得到。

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

## Awareness Model / 认识模型

Awareness 是 HelixPipe 用来生成重要架构决定的认识层 / 显式关注维度，不是事后标签或固定
pipeline stage。完整模型见 `docs/architecture/awareness_model.md`。

`biology-aware` 保护具体 source record、entity、relation、identity 与 provenance 的
**事实成立性（factual validity）**：一项输入在当前证据、身份、领域语义和编译 policy 下，
是否有资格成为 canonical fact。它不声称判断终极生物学真理。

`experiment-aware` 以较窄含义保护 **实验有效性（experimental validity）**：实验目的是否明确，
split / leakage 是否严谨，对比是否公平，结果是否可比较、可复现，以及当前设计究竟能够支持
什么科研主张。它不负责重新判断 biological fact 是否成立。

Biology-aware 与 experiment-aware 不构成包含关系。Source -> canonical graph compilation 由
biology-aware 主导；biology-aware 随后继续提供事实与 provenance 基底，但不再主导研究范围、
fold 或 export contract。

`graph-aware` 在目标上服务于 experiment-aware，关注 canonical facts 形成的图是否支持当前实验，
例如连通覆盖、碎片化、degree、hub、augmentation 结构影响和跨 fold 稳定性。Canonical graph
成立后的 Graph/task Metric 都保持 graph-aware；Diagnostics 是这些 QueryView / Metric 的
graph-aware 调用编排。MetricResult 被 Component 消费为 policy evidence 时也不改变 Metric 的
awareness，由 owning Component 根据 experiment-aware policy 决定是否推进主干。
`AuditView` / audit summary 是 biology-aware facts 的 query / projection，不属于 Graph/task
MetricComputation。

Graph-aware 是 canonical graph 之后的持续检查线：sample、split / fold、启发式 negative
sampling、per-fold TaskGraph、model subgraph 和仍控制训练子图的 export result，都应暴露
graph-aware 检查入口。适用 Metric 按边界选择，不要求每次运行全部指标。Augmentation 不形成
独立检查阶段；base-visible 与 augmented-visible sibling graph worlds 进入同一套后续检查节奏。

横切的 `computation-aware` 表示“声明—Computation—Result”意识：Definition / Policy 保存用户
意图；绑定 Data、Action / Policy、thin Context / ComputationHub 和行为条件后形成逻辑
Computation；Result / materialization 只保存执行后的读取与物理绑定。它不是第四个业务阶段，
也不以性能优化为根目的；后端替换、lazy execution、缓存复用和精确失效是正确分层的结果。

当前主导 awareness 可以依赖其他 awareness 的事实，但只有科研问题需要对方的具体身份、命运
或证据时，才通过 Audit、provenance 或 drill-down 让这些细节显式浮现。

## Data World Derivation / 数据世界派生

`Data World Derivation` 指 owning data-affecting Component / Pipeline 根据输入数据世界和完整
Action 产生新输出数据世界的逻辑派生关系。它可以排除无法成为 canonical fact 的 records、
改变表示、增加 derived facts，或产生较窄的后续世界；因此它不预设增加或减少方向，也不表示
对输入对象原地修改。输出世界由新的 producer ComputationID 标识，物理上仍可共享 base
checkpoint、delta、索引或其他等价载荷。

Terminal Diagnostics 和普通 QueryView 不产生 Data World Derivation。QueryView / Metric 可以为
owning Component 提供 policy evidence，但只有该 Component / Pipeline 的完整 Computation 能产生
新的主干 producer 和 SequentialComputationHub。

## Scope Relation / 范围关系

`Scope Relation` 在 research / task graph 生命周期中，只比较同一 `FrozenResearchGraph` 的
frozen membership 有多少被后续 lineage 承诺继续使用。输出可以保持输入范围（`preserve`），
也可以成为其真子集（`narrow`），但不能扩大。若需要更宽的成员集合，必须从仍包含这些对象的
更早 producer 建立 sibling lineage，不能让当前 branch 重新引入此前排除的 base subjects /
facts。

Scope 不包含 augmentation layer 是否可见，也不等于当前 materialization 中 derived facts 的
数量。QueryView 临时过滤出较小结果不构成 Scope Narrowing；只有 owning Component / Pipeline
把较小的 frozen membership 子集固定为后续共同数据世界时，输出与输入之间才形成 `narrow`
关系。

## Sibling Fork / 同源分叉

`Sibling Fork` 指多个可比较 lineage 引用同一个共同 producer 的依赖关系。Fork 不是
Computation、Action 或 Result，不要求为保留 base branch 执行一次无效果复制。一个 sibling
可以继续引用原 producer，另一个 sibling 可以通过新的 Data World Derivation 增加 derived
layer / delta。

Augmentation 是典型 sibling fork：base lineage 复用共同 base world，augmented lineage 由 owning
augmentation Component 派生新增内容。若 task-independent augmentation layer 已随
FrozenResearchGraph 保存，后续 base-visible / augmented-visible QueryViews 只是选择
visibility，不再产生新数据世界，也不改变共同 frozen membership。

## Physical Graph

`Physical Graph` 指经过 Processor、IDMapper、RelationRecord 过滤、EdgeOntology 路由和基础 score 处理后得到的物理底图。

它是任务切分之前的可信图资产，用于后续 split、label generation、diagnostics 和 export。概念上，physical graph 最适合由 `ResolvedEdge` 视图表达，而不是直接由尚未路由的 `RelationRecord` 表达。

在物理图阶段需要区分 record processing 和 graph object 两个状态：

- 在 canonical graph compilation 完成之前，主要操作对象仍是 record / entity / relation record，
  由 biology-aware 主导；整体图尚未成为 graph-aware Metric 的原生对象。
- 当这些 record 被规范化并拼装为可信 canonical graph 时，形成 finalized physical graph。
  从这里开始，degree、hub、连通性、component 等 graph-aware 视角才有明确对象。
- 若后续 Component 根据图结构证据进行 research-scope conditioning、repair 或 pruning，它应显式
  消费只读 MetricComputation 作为 policy evidence，并产生下游 research / task graph producer；
  这不会倒过来重写 PhysicalGraph facts 的成立性，也不是最终 Diagnostics。

PhysicalGraph compilation 只排除在 biology-aware 事实成立性上无法成为 canonical fact 的对象，
例如非法 entity、无法路由的 relation、无效 score 或无法 canonicalize 的 identity。孤立、稀疏、
hub 异常或不适合某个模型等 graph-aware 条件不使事实失效；相应范围控制应发生在下游 research /
task graph。Full physical graph 的第一职责是作为所有 protocol / fold 共享的完整、可信、
record-grounded 底层事实图，而不是直接成为最适合训练的图。

如果某个 CV protocol、holdout policy 或 fold view 需要进一步保持图健康，应优先通过
protocol / fold-conditioned view 表达。也就是说，底层完整 physical graph 不被删除或改写；
只读 MetricComputation、修剪和修复计划作用在由 protocol / fold 投影出的可见图 view 上，并以 mask、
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

`FrozenResearchGraph` 是该冻结研究子图的自洽 checkpoint 产物。它的 `frozen membership`
（冻结成员集合）指本次研究选定的 canonical entities / nodes 与 canonical base relations /
edges。Augmentation layers、negative samples、fold role / mask 和 QueryView 临时结果都不属于
frozen membership。Frozen membership 只是 FrozenResearchGraph 内部的语义契约，不建立第二个
对象或身份。FrozenResearchGraph 还可以稳定保存或引用 task-independent augmentation layers、
选择依据和 provenance。

候选、统计、随机种子和选择依据是正常实验产物。View 负责只读展示和比较；采样 component
负责生成候选、重新采样、接收选择和冻结。完整语义由 ADR-018 记录。

## Augmented Graph

`Augmented Graph` 在当前主干设计中更准确地指 FrozenResearchGraph 内可选择显示的 augmentation
layer / augmented-visible branch，而不是必须独立 checkpoint 的通用 Pipeline 产物。研究子图候选
选择本身必须检查 task-independent augmentation 条件，因此这些派生边、相似性边、辅助边或
算法生成边应随冻结研究图的自洽产物保存；具体 `GraphViewDefinition` 决定它们是否可见。

当一个步骤改变的是“模型可看到哪些额外图事实或派生关系”时，应优先归入 augmented graph，而不是 task graph。它的主语是图事实 / 派生事实本身，例如新增 drug similarity edge、protein similarity edge、pathway membership edge、co-expression edge 或其他实体语义增强边。

它用于表达这类 sibling visibility（同源可见性分支）场景：

```text
FrozenResearchGraph
  |- base-visible branch
  `- augmented-visible branch
       + computed_from_tanimoto_similarity
       + computed_from_sequence_similarity
       + computed_from_coexpression
```

Augmented graph 不是“不真实的图”，而是“在物理事实图基础上为建模增强后的图”。它应明确保留 provenance，例如：

```text
source_dataset = computed_from_tanimoto_similarity
normalization_strategy = tanimoto_v1
derived_by = drug_similarity_builder
```

增强计算可能新增大量派生边，也可能过滤派生候选边。生成这些事实的 Component 仍应保留对应
Audit / provenance；增强对图结构造成的影响则由只读 diagnostics 检查。两者不能因为都输出报告
而合并为同一种责任。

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

Augmentation layer 不应表达 train / test role、fold、negative label、mask 或 evaluation scope。
这些属于 task graph。Fold-specific 或 leakage-constrained augmentation 留在对应 FoldTaskGraph
Pipeline 内作为 task-local delta，不提升为通用 augmentation pipeline。

## Task Graph

`Task Graph` 指面向某个具体实验任务或 split 产出的图，例如 fold 内训练图、cold-start 训练图、evaluation scope 对应的图。

它强调任务语义和泄漏控制，不应与 physical graph 或 augmented graph 混同。

当一个步骤改变的是“同一批 graph / relation facts 在某个实验任务中如何被使用”时，应优先归入 task graph，而不是 augmented graph。它的主语是实验视图，例如 train graph、test labels、negative samples、fold assignment、cold-start entity set、evaluation scope、pool scope、mask 和 usage role。

Task graph 不应改变 physical facts 的有效性。它应通过 per-fold Pipeline 内成立的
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

`GraphViewDefinition` / 条件图 View 定义指可跨兼容数据世界复用的全局、有条件、只读访问规则。
它描述可以按哪些主体、图结构、task 条件和返回类型读取数据，但不绑定某个具体研究子图、fold
或 backend payload，也不隐式产生新事实。

View 始终是主干之外的 QueryView（查询视图）。它可以被 Metric 读取，也可以作为 Component 的
策略证据，但不会自行推进 sequential mainline；只有消费它的完整 ComponentComputation 才能
产生新的 Data World Derivation。若输出把较小的 frozen membership 子集固定为后续共同数据
世界，对应 Scope Relation 才是 `narrow`。不建立另一种名称相近的“主干 View”。

`GraphViewDefinition` 保存 Registry / Ontology / expression semantics 版本、返回对象类型和对
查询全集的要求；具体 GraphViewComputation 同时绑定作为 Data 的 graph-producing producer
ComputationID 与作为 Context 的当前 SequentialComputationHubID。Selector 表达字段和主体条件；
View 再加入图上下文、实验上下文、集合组合和返回内容。View 可以引用其他 View，并在类型允许时
执行并集、交集和差集。取反必须绑定明确全集。

View 定义保存为不可变查询表达式，再由机械 capability 编译到 SQL、DataFrame 或其他后端。
执行后由 GraphViewComputationID 查询 `GraphViewResult`；需要持久化时，`GraphViewArtifact`
作为同一 ResultRecord 的 storage binding。二者不成为新的逻辑依赖身份。具体语法和 API 尚未
实现，长期契约由 ADR-019 记录。

## FoldPlan

`FoldPlan` 指以稳定 `fold_key -> FoldTaskGraph PipelineComputationID` 映射组织已经成立的 folds
的不可变 parallel computation hub（并行计算汇合点）。它不是 Pipeline 或 Computation，不执行
split，也没有 Result / checkpoint；fold children 不反向引用 FoldPlan。

所有 fold 共享同一个 FrozenResearchGraph，并由同一个 FoldTaskGraphPipelineDefinition 以不同
fold_key 实例化。FoldPlan 的 keyed mapping 顺序不影响身份；某个 child 改变会改变 FoldPlanID，
但其他 child 仍可复用。每个 per-fold PipelineResult 可以暴露 `train_inputs`、`train_targets`、
`validation_inputs`、`validation_targets`、`test_inputs` 和 `test_targets` 等命名 QueryViews。
跨 fold 汇总时，diagnostics binder 先把 FoldPlan 展开为明确的 per-fold QueryView ComputationIDs，
再建立独立 MetricComputation。Metric 本身不认识 FoldPlan；汇总也不是 FoldPlan 的结果。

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

Graph artifact 的 manifest 不应重复维护一套临时统计逻辑。它应主要记录执行后读取和 lineage：

```text
producing_computation_id,
artifact_role, schema_version,
payload_bindings,
upstream_ancestry,
audit_segment / ledger_reference
```

这些字段是 Result / manifest 的读取面，不为 artifact、DiagnosticsSnapshot 或 RepairPlan 再建立
一套下游逻辑依赖 ID。producer manifest 不反向保存后置 Diagnostics；diagnostics/report/run index
可以单向引用 producer。下游仍只引用 producer ComputationID 或 ComputationHubID。

具体的节点/边规模、degree、component、hub、source contribution、edge type 分布等计算值，
应以对应 `MetricResult` 为单一事实来源。最终只读观察工作流可以把这些结果组织为
`DiagnosticsSnapshot`。`DiagnosticsSnapshot`、report manifest 或 run index 单向引用 producer
ComputationID 和相关 MetricResults；producer graph artifact manifest 不引用这些后置对象，也不
另算一套统计。

`RepairPolicy` / `PrunePolicy` 应优先消费明确的 MetricComputation，而不是消费一个已被定义为
终止观察的 Diagnostics workflow，也不应各自临时扫描原始图。给定同一个 artifact、metric
computations 和 policy config，应能确定性地产生同一个
`RepairPlan`。典型 repair plan 内容包括：

```text
policy_id, policy_version,
node_visible_mask, edge_visible_mask,
repair_reason, affected_counts,
policy_evidence_metric_computation_ids
```

作为策略证据的 MetricComputation 是 Repair / Prune Component 的上游依赖，可以进入
`RepairPlan`。修复后的 QueryView 与后置 Diagnostics 是下游对象，应引用修复 producer，不能被
回写到 `RepairPlan` 或 producer manifest。

这样可以形成内聚闭环：

```text
GraphArtifact
  -> policy MetricComputation
  -> Repair / Prune Component (owns policy + execution)
  -> new mainline GraphArtifact + RepairPlan evidence
  -> QueryView
  -> terminal Diagnostics workflow / GraphViewDelta
```

这个原则的目的，是让 Metric 成为共享计算接口，让 terminal Diagnostics 成为观测工作流，让
repair/prune 成为可解释控制动作，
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

`Diagnostics` 指以只读 QueryView 和 Metric 为主体、最终停在观察结果上的工作流。它可以组织
MetricResults、warnings、tables、plots、summary 和下钻入口，但不推进 sequential mainline。
Metric 本身不是 Diagnostics；同一个 MetricDefinition 可以用于最终观察，也可以被 Component
作为 policy evidence 消费。

在当前 Graph/task diagnostics 设计中，Metric 与 Diagnostics 都保持 graph-aware。Fold、task、
visibility 和 evaluation scope 是 experiment-aware 查询坐标，不会把 Metric 重新分类为
experiment-aware。AuditView / audit projection 则继续属于 biology-aware 的事实查询面。

判断边界看终点：若工作流停在观察结果，它是 Diagnostics；若 Component 消费
MetricComputation 并据此改变主干，Metric 仍保持只读，但这段工作流属于 Component action，
不是最终 Diagnostics。

它和 `audit` 的边界是：

- `audit`：审计执行过程是否按配置正确发生，例如读入多少、过滤多少、为什么丢弃、由哪个 component 导致。
- `diagnostics`：诊断一个确定产物是否符合预期，例如 finalized physical graph 是否过稀、hub 是否异常、score 是否可疑、task split 是否泄漏。

因此，`RelationRecord` 层通常不作为独立 diagnostics target。它是输入事实层和编译过程，应主要由 `AuditLedger` / `AuditFact` 解释。真正的 diagnostics target 主要是：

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

删除前，`AuditStepSummary` 曾是 step-level 过渡结构。当前事实层已经由 `AuditLedger` /
`AuditFact` 取代，overview 由 View API projection 生成。

旧 summary 模型试图分离主数据流和审计流，但把被丢弃数据写入 audit summary 的方式已经废止。
当前主流程只传 kept/output data；owning Component 返回 record-level AuditFacts，并可附加 rejected
payload binding / full dump，counts 与 samples 由 projection 生成。

历史实现曾使用通用模板或 step-local builder 构造 summary；这不是当前实现指令。当前业务 Step
只编排 Components 与 fact append points，不构造 `AuditStepSummary`。

Pipeline Step 仍是局部编排器，但当前只接收 ComponentResult 和 component-authored AuditFacts；
它不生成自己的稳定 summary 或 ResultBundle。

历史 `AuditStepSummary.warnings` 只保留为迁移背景。当前 warnings 属于 Diagnostics / projection
evidence；稳定的数据处理命运由 owning Component author AuditFact。

旧模型还曾提出结构化 `AuditWarning`，典型字段包括：

```text
code,
message,
owner,
count,
affected_record_samples,
metadata
```

这不是当前独立对象契约。当前 warnings 属于 Diagnostics / projection evidence；完整记录若需要
保留，由 payload binding / dump manifest 表达，而不是塞入旧 step summary。

旧实现曾让 component 产生 rejected side table 并调用 collector 生成统计；该路径已经删除。
当前 Component 返回业务结果与自己创作的 AuditFacts，Pipeline 在 append point 写入 ledger，counts
和 samples 由只读 projection 计算。主流程临时表仍不应被迫携带全局 `status` 字段。

旧模型曾把多个 fold 放进一个 step summary 的 metadata：

```text
metadata.view_kind = fold
metadata.view_id = fold_1
metadata.fold_idx = 1
metadata.fold_count = 5
```

该结构只保留为历史背景。当前每个 fold 是独立的 FoldTaskGraph PipelineComputation，FoldPlan
以 keyed ParallelComputationHub 组织这些 children；fold 仍不是 Component。当前实现中的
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

删除前，`AuditComponentSummary` 曾是组件级过渡结构。当前 component 的职责是产出业务 data /
artifacts 和 record-level `AuditFact`；
component-level counts、samples 或 overview 应由后续 query / projection 得到。

历史实现曾采用两种 summary 生成方式，以下只用于解释已删除代码：

- collector-derived：简单组件在内部整理 input/output/rejected side table，并调用 `AuditComponentContext` / `AuditCollector` 根据 `drop_reason`、`group_by` 等统一计算 counts、samples 和 group summary。
- component-authored：复杂组件在内部通过统一模板 / 工厂函数生成 `AuditComponentSummary`，用于保留靠近该组件业务条件的 metadata，例如负采样候选池大小、碰撞次数、重试上限是否触发、外部 API cache hit 等。Metadata 不是私有黑盒；它是受控扩展面，step-level view API 和未来更高层用户接口可以基于它查询、聚合或展示。后续可以通过注册 schema、metadata spec 或 `AuditFact` 让这些字段更直接地暴露给顶层用户。

这些 summary 生成方式不再是当前实现契约。

当前 audit 扩展性来自 component-scoped event / condition / detail schema 与只读 projection，不来自
summary 顶层 schema 或 `DropEvent`。

旧 summary schema 没有把 `operation` 设为必需字段；该字段建议不再构成当前契约。

`pipeline_step` 切分审计问题，`component` 切分责任来源。旧 summary 模型曾允许同一 step 内的
components 存在先后依赖；该规则已经失效。当前最内层同一 Step 直接拥有的 Components 必须
互不依赖，因果关系应提升为相邻 Steps / SequentialComputationHub，或合并回同一个 Component。
`split_records` 的旧三段实现曾分别处理 evaluable /
background、train / test labels 和 background leakage；ADR-019 已将其未来语义改为一个统一
fold 角色与可见性动作，由 per-fold PipelineComputation 绑定 policy、fold_key 和内部多个只读
QueryViews，FoldPlan 只在 children 成立后组织它们。若多个动作分别回答不同审计问题，
仍应拆成多个 step。

`data_processing/services/` 是 component/service 的主要落点，但不是所有 service 都是 audit component。
基础结构如 `InteractionStore`、`IDMapper`、`SelectorExecutor` 是 component dependency；拥有完整
data-affecting action 并 author `AuditFact` 的对象才是 audit component。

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

## ComponentResultBundle / PipelineResultBundle

`ComponentResultBundle` 和 `PipelineResultBundle` 是 Computation 执行后的储存、恢复和读取契约，
由相应 `ComputationID` 单向索引。它们不是下游依赖节点，也不取得独立科研身份。Computation
在执行前已经成立；Result 可以尚不存在、被删除后重新物化，或迁移到等价后端，而不改变依赖图。

Component bundle 至少联合保存或解析出：

```text
data
audit_facts
provenance
necessary_statistics
```

`data` 保存业务产物，形状由当前 component 自己定义。例如 entity validator component 的 `data` 可以是 valid mask 或 valid indices。`audit_facts` 保存 component-authored record-level facts；data、Audit、provenance 和必要统计必须由同一 ComponentComputation 原子命中、失效和恢复。

Pipeline bundle 保存自洽主产物、必要语义 manifest、Audit / provenance roots 和 checkpoint
bindings。这里的完整 checkpoint 是逻辑完整，不要求物理复制全部载荷；base checkpoint、scope、
delta 与 manifest 可以共同恢复完整数据世界。Result 内部可以用 role / key 区分读取面，但这些
局部 key 不进入 Computation 依赖。

Step 不拥有对应的稳定 ResultBundle。代码可以返回临时 `StepExecutionResult` 或普通结构，帮助
父级 Step / Pipeline 传递业务值、facts、warnings 或 overview metadata，但该对象不建立 checkpoint、
缓存身份或复现承诺。若中间 ComponentResult 未通过预设断点或缓存保存，当前必须从最近 Pipeline
checkpoint 重放；未来 exact delta run 可以选择性执行变化部分。

结果层的目的不是提前抽象复杂泛型，而是稳定连接逻辑 Computation、物理载荷与用户可读投影；
实际 schema、class 和后端 binding 仍延后设计。

## AuditTrail

状态：已从当前实现主线删除，并被 `AuditLedger` 取代。以下内容仅保留为旧模型背景。

`AuditTrail` 曾指一次 pipeline run 的审计容器。

它不是新的 pipeline 阶段，而是多个 `AuditStepSummary` 的集合，用于统一传递和查询 audit 结果：

```text
AuditTrail
  -> AuditStepSummary(data_layer=relation_record, pipeline_step=load_records)
  -> AuditStepSummary(data_layer=relation_record, pipeline_step=validate_entities)
  -> AuditStepSummary(data_layer=relation_record, pipeline_step=resolve_edges)
  -> AuditStepSummary(data_layer=graph_augmentation, pipeline_step=build_derived_edges)
  -> AuditStepSummary(data_layer=task_graph, pipeline_step=split_records)
```

当前 Diagnostics 可以只读消费 `AuditLedger` facts / projections，而不是旧 Trail 或临时 DataFrame。

当前 shared run-level `AuditLedger` 由 root run orchestrator 拥有；standalone Pipeline 可以创建 local
ledger。Component 只返回 facts，不持有 ledger。

`AuditPipelineContext`、`AuditStepContext` 和 `AuditComponentContext` 是不可变的 audit 坐标模板，
只表达观测坐标，不持有 `AuditLedger`，不负责生命周期。

Diagnostics 不向 `AuditLedger` 追加 data-change facts；自身运行信息属于 report metadata。

`AuditTrail` 已被 `AuditLedger` 取代。`Trail` 容易暗示按流程路径组织的叙事轨迹，而当前底层是
append-only 的事实账本：

```text
AuditLedger
  facts: list[AuditFact]
  run_metadata
```

`AuditLedger` 的职责是保存一次运行产生的扁平 facts 和必要 run metadata，而不是保存
某个固定展示顺序的 summary tree。后续实现应直接迁移到 `AuditLedger` 语义，不需要把
`AuditTrail` 保留为长期兼容名。

## AuditFact

`AuditFact` 指当前 audit-view 的细颗粒度事实单元。它表示某个 component 对某个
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

`AuditFact` 已取代旧 `AuditStepSummary` / `AuditComponentSummary` 成为 factual base。Counts、
sample records、tables 和报告是基于 `AuditFact` 的 projection / materialized view。这样 view API
可以提供灵活查询，而不需要每个 step / pipeline 自行发明厚重、不可迁移的中层结构。

已删除的 `DropEvent` 不是 `AuditFact`。常见 drop counts 由 AuditFact projection 产生，不保留
`DropEvent` 兼容对象。

## AuditView API / AuditViewRecipe / AuditProjection

`AuditView API` 指读取 `AuditLedger`、artifacts 和必要 context metadata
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
report block。旧的 `AuditStepSummary`、`AuditComponentSummary` 和 `DropEvent` 已删除；
`drop_reason_counts` 等展示值由 projection 生成，不作为底层事实层保留。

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

Component 可以通过 component-scoped event / condition / detail schema 声明这些机器码。若未来真实
插件需求证明需要独立 registry，再评估是否恢复类似 `DropReasonSpec` 的薄声明对象；当前不建立
独立 DropEvent 系统。

历史 `DropReasonSpec` 曾设想包含：

```text
code,
label,
description,
severity,
owner
```

已删除的 `AuditCollector` 曾用于聚合 `drop_reason_counts`；当前统计由 AuditView projection 完成。

`DropEvent` 曾指聚合后的结构化丢弃/过滤 projection。当前 JSON/report 直接使用 AuditFact
projection，不恢复该兼容对象。

历史字段包括：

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

当前对用户展示的自然语言、Markdown 或 JSON 由 projection renderer 生成。

Audit 遵循 SSOT 与分层原则：`AuditFact` 是事实层，counts / tables / summaries 是 materialized
views，report 是展示层。

复杂业务语义应优先沉淀到 `AuditFact.event.detail` 层，而不是让 summary 传递契约
无限膨胀。`AuditFact.metadata` 用于记录尚未稳定成公共 event detail 的局部上下文，
例如临时调试字段、cache 状态或 component-local 过渡信息；聚合后的 dropped-record 统计由
projection 计算。

`drop_reason_counts`、`output_group_counts` 和 `dropped_group_counts` 是常用 AuditView projection，
不是独立事实来源：

```text
AuditFact
  -> AuditView / query API
  -> counts, tables, renderer, exporter
```

第一版可以先使用少量 query helpers，不必立即实现完整声明式 recipe DSL；但 helpers 仍读取
AuditLedger / AuditFact，不恢复旧 summary 或 DropEvent 对象。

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

`DiagnosticPack` 不负责定义复杂的 audit query 规则。audit 展示可以由 diagnostics pipeline 根据
target 默认引用相关 `AuditLedger` projection；更细粒度控制属于 AuditView recipe。

`RelationRecord` 不需要默认拥有独立 diagnostic pack。它的主要职责是通过 audit 解释数据编译过程；如果未来某个项目确实希望对 raw relation records 做 profiling，可以作为显式 opt-in metric，而不是框架默认对称阶段。

长期目标是让用户能在外部注册自己的 processor、validator、filter、normalizer 和
diagnostic pack，并让这些组件提供 component-scoped 的 `AuditEventSpec` 声明。这样用户
可以不改核心代码，也能掌控自己的数据清洗逻辑、事件描述和诊断解释。

## DiagnosticReport

`DiagnosticReport` 指一个 diagnostics target 的结构化报告对象。它负责汇总 metadata、metric
results、warnings、plots、输出引用，以及可选的 `AuditLedger` projection 引用。

当前不急于引入正式的 report-level executive summary 抽象。原因是最终摘要很可能同时来自：

- metrics：图结构和数据分布画像。
- audit：数据编译过程中的 component-authored kept/dropped/change facts 及其只读 projection。
- warning metrics：带阈值判断的 metric，例如过高 drop rate、可疑 score 范围、split leakage。

因此，当前阶段可以在 renderer 中提供轻量 overview，例如节点数、关系记录数、最大连通分量比例
和 warning 数量；但不要把它设计成稳定核心模型。等 `AuditLedger` projection、DiagnosticPack 和
warning metric 的职责更清楚后，再统一设计正式的 report summary / finding 结构。

## Metric / Diagnostic Metric

`Metric` 指可复用的只读计算机械能力，例如节点/边规模、类型分布、关系分布、连通性、度分布、
score 异常或泄漏计算。它通过 QueryView 读取已经确定的数据世界，产生 MetricResult，但不自行
决定结果只用于观察还是进入后续 policy。

当 Metric 位于最终停在观察结果的 Diagnostics workflow 中时，可以称为 diagnostic metric；
当 Component 消费其 MetricComputationID 并据此改变主干时，它是 policy-evidence metric。
两者共享同一个 Metric 接口，不建立两套计算系统。

长期目标是让新 metric 能像公式一样接入 diagnostics。`MetricDefinition` 可以声明所需的
GraphViewDefinition / SubjectSelector / reference-View-bound 图结构规则和显式计算参数；
MetricBinding 先把这些规则绑定成具有明确 Data producer 与 Context Hub 的 QueryView
Computations。真正进入依赖 DAG 的 `MetricComputation` 只引用这些 QueryView ComputationIDs
以及显式参数和上游 MetricComputationIDs，不直接把未绑定 Definition 当作数据输入。Metric
不理解 pipeline stage、preset、FoldPlan、知名 View、底层 DataFrame 或存储后端。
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
引用 canonical node-level / edge-level 的主体计算值与不可变 member set，使结果能够查询和
下钻。若后续 View 或 metric 需要消费这些值，其不可变计算计划依赖 producer
MetricComputationID，执行时再由 resolver 读取 MetricResult；Result 本身不成为依赖节点。

同一个 finalized Physical Graph 及其派生 View 共享版本化 identity space。主体级结果使用
该空间中的 typed subject ID 建立索引；当前 `LogicID` 可以作为同一空间内的紧凑实体索引，
但不能脱离 identity space 单独解释。跨空间比较需要通过 canonical identity 显式映射。

Metric 之间的依赖应以 MetricComputationID 编译为不可变计算计划，由框架检查依赖环、执行顺序、
缓存和 View / 身份兼容性。跨 View metric 可以机械读取并比较多个 View-bound result，但只对
身份语义兼容的 canonical node / edge 进行对齐；record resolution 与 aggregation 不是 metric
可选择的比较层级。

Metric result 中的分量、社区或自定义 group ID 只在本次 metric run 内稳定；组内成员仍引用
全局主体身份。MetricResult 始终是只读计算产物：若工作流在此终止，它成为 Diagnostics evidence；
若被 Component 消费，它成为 policy evidence。两种情况下都不会自动成为新的 biological subject、
关系事实或 graph state。

概念上可以压缩为：

```text
RelationRecord / Entity: 输入事实如何被编译，由 audit 解释
PhysicalGraph: finalized 物理图是什么样，由 diagnostics 诊断
FrozenResearchGraph base / augmented branch: 共同 frozen membership 及增强可见性是否合理，由 diagnostics 诊断
per-fold TaskGraph: 图被切成实验任务后是否可信，由 diagnostics 诊断
```
