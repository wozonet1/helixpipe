# HelixPipe 术语表

> 本文档目前固定概念边界，不承诺所有未来字段已经实现；具体字段和枚举会在对应模块落地时细化。

---

## Entity

`Entity` 指进入 HelixPipe 的外部科研对象身份，例如 PubChem CID、UniProt ID、疾病 ID、通路 ID 等。

它强调的是“外部世界中的对象”和“原始数据中的身份”。一个 entity 只有在通过验证、过滤和图编译后，才会成为最终图中的 node。

## Node

`Node` 指最终进入图结构的节点。

它强调的是图计算语义：具有 LogicID、node type、节点特征、节点元数据，并能参与 graph edges、split 和下游导出。

约定：

- 对外部原始身份、同义名、来源记录，可以使用 `entity`。
- 对图内产物、LogicID、node type、node feature，应使用 `node`。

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
RelationRecord -> ResolvedEdge -> TaskEdge
```

典型字段包括：

```text
record_id,
source_node_id, target_node_id,
edge_type,
source_dataset,
raw_score, score,
normalization_strategy,
resolution_status, drop_reason
```

`ResolvedEdge` 的职责是回答：

- 这条 relation record 能否成为合法 graph edge？
- 如果可以，它的 `EdgeType` 是什么？
- 方向是否需要 canonicalize？
- score 使用了什么归一化策略？
- 如果不能进入图，原因是什么？

无法路由或被过滤的记录不应静默消失。它们应先进入 drop summary / diagnostics sidecar，随后从主图构建数据流中移除；只有 valid ResolvedEdges 继续进入 physical graph、split 和 export。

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

## Physical Graph

`Physical Graph` 指经过 Processor、IDMapper、RelationRecord 过滤、EdgeOntology 路由和基础 score 处理后得到的物理底图。

它是任务切分之前的可信图资产，用于后续 split、label generation、diagnostics 和 export。概念上，physical graph 最适合由 `ResolvedEdge` 视图表达，而不是直接由尚未路由的 `RelationRecord` 表达。

## Task Graph

`Task Graph` 指面向某个具体实验任务或 split 产出的图，例如 fold 内训练图、cold-start 训练图、evaluation scope 对应的图。

它强调任务语义和泄漏控制，不应与 physical graph 混同。

## Processor

`Processor` 是外部数据源接入器，负责把原始数据翻译成 HelixPipe 的 canonical schema。

Processor 应尽量只处理数据源特定逻辑，不应侵入 IDMapper、InteractionStore、split 或 diagnostics 的核心职责。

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

`diagnostics` 是 HelixPipe 对数据编译过程和图结构质量的总称。它不只表示“发现错误”，而是覆盖三个层级：

- `audit`：记录每个 pipeline 阶段输入多少、保留多少、丢弃多少、由哪个组件和规则导致。
- `profiling / metrics`：对当前数据或图做统计画像，例如节点类型分布、边类型分布、degree、score 分布和连通性。
- `checks`：基于 audit 和 metrics 给出潜在问题提示，例如某个数据源贡献异常低、过滤后图过稀、split 泄漏风险。

当前 MVP 主要先实现 audit/profiling；完整 checks 可以在后续逐步补充。

## DiagnosticAudit

`DiagnosticAudit` 指一个 pipeline 阶段的审计记录。它回答的是：“这一阶段对数据做了什么？”

典型内容包括：

```text
stage,
component,
input_count,
kept_count,
dropped_count,
drop_reason_counts,
sample_records,
optional rejected_dump_path
```

主数据流和审计流应该分离：主流程只把 kept data 传给下一阶段；被丢弃的数据进入 audit summary、可选 samples 或可选 full dump，不应长期污染主图对象。

## DropEvent

`DropEvent` 指一次结构化的丢弃/过滤事件。它比纯字符串 `drop_reason` 更适合长期扩展。

推荐字段包括：

```text
stage,
component,
reason_code,
message,
count,
metadata
```

例如：

```text
stage = validation
component = bindingdb_affinity_filter
reason_code = affinity_out_of_range
metadata = {threshold: 0.8}
```

对用户展示时，`DropEvent` 可以渲染成自然语言、Markdown 表格或 JSON；内部统计时应优先使用稳定的 `reason_code` 和 `component`。

## DiagnosticPack

`DiagnosticPack` 指一组可复用的 diagnostics 指标或检查集合。

每个阶段都可以至少运行一个 basic pack，例如输入/输出数量、kept/dropped 数量、drop reason 分布；也可以根据领域或数据源注册更具体的 pack，例如 BRENDA 解析质量、BindingDB affinity 分布、STRING score 分布。

长期目标是让用户能在外部注册自己的 processor、validator、filter、normalizer 和 diagnostic pack，并让这些组件提供结构化的 `drop_reason` / `DropEvent` 模板。这样用户可以不改核心代码，也能掌控自己的数据清洗逻辑和诊断解释。

## DiagnosticReport

`DiagnosticReport` 指一个 diagnostics stage 的结构化报告对象。它负责汇总 metadata、metric results、warnings、plots 和输出引用。

当前不急于引入正式的 report-level executive summary 抽象。原因是最终摘要很可能同时来自：

- metrics：图结构和数据分布画像。
- audit：数据编译过程中的 kept/dropped/change summary。
- checks：基于 metrics 和 audit 得出的 warning / error / recommendation。

因此，当前阶段可以在 renderer 中提供轻量 overview，例如节点数、关系记录数、最大连通分量比例和 warning 数量；但不要把它设计成稳定核心模型。等 `DiagnosticAudit`、`DiagnosticPack` 和 `checks` 的职责更清楚后，再统一设计正式的 report summary / finding 结构。

## Diagnostic Metric

`Diagnostic Metric` 指可复用的图结构或数据质量指标函数，例如节点/边规模、类型分布、关系分布、连通性、度分布、泄漏检查。

长期目标是让新 metric 能像公式一样接入 diagnostics，而不需要理解整个 pipeline 的内部细节。

diagnostics 应按边数据阶段分层：

- `RelationRecord diagnostics`：轻量检查输入关系记录质量，例如 source_dataset 分布、BaseRelation 分布、ID 缺失、raw_score 缺失、drop_reason 汇总。
- `ResolvedEdge diagnostics`：详细分析 physical graph，例如 edge_type 分布、节点/边规模、连通性、度分布、score 分布、source_dataset 到 edge_type 的贡献。
- `TaskEdge diagnostics`：分析 split 和任务正确性，例如 train/test 泄漏、cold-start 是否成立、正负样本比例、fold 分布稳定性。

通常不需要在 `RelationRecord` 层做完整拓扑分析；完整图结构分析应主要发生在 `ResolvedEdge` 层。
