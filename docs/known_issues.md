# 当前已知问题

> 本文件记录仍然值得继续处理的问题。历史审计细节保留在 `archive/bug_audit.md`，但当前优先级以本文为准。

---

## P1：需要尽快处理

### `DataSplitter` 不应原地修改配置对象

当前风险：部分 split 逻辑会修改传入的配置对象。短期内这通常不会立刻造成错误，但它破坏了配置对象的只读预期，也会让多次运行、测试复用、未来并行实验变得不稳定。

期望方向：

- split 过程读取配置，但不修改原始配置。
- 如果确实需要派生配置，使用局部副本或结构化的 runtime state。
- 增加测试，确保同一个 config 被 splitter 使用前后内容一致。

### `slice_embeddings()` 不能假设 protein LogicID 的连续偏移

当前风险：部分图构建逻辑仍然假设 protein 的 LogicID 从 molecule 数量之后连续开始。这个假设在当前 DTI 双节点类型配置下基本安全，但一旦加入 disease、pathway、side effect 等节点类型，就可能导致嵌入与节点错位。

期望方向：

- 通过 `IDMapper` 查询节点到特征行的显式映射。
- 避免使用 `gid - num_molecules` 这类隐含偏移。
- 为多节点类型场景补一个小型测试。

### `prepare_physical_graph()` 的返回契约需要统一

当前风险：部分路径可能提前返回 `None`，但调用方可能按照 tuple 或 graph artifact 解包。这属于容易在边界输入下触发的控制流问题。

期望方向：

- 明确 `prepare_physical_graph()` 的返回类型。
- 空图、无有效 relation record / edge、配置禁用等情况用结构化结果表达，而不是混用 `None` 和 tuple。
- 调用方根据显式状态处理失败或跳过。

### `InteractionStore.dump_to_parquet()` 对混合 ID 类型不稳定

当前风险：异构图里同一列可能同时出现 molecule 的整数 ID 和 protein 的字符串 ID。pandas 写 Parquet 时会尝试推断单一列类型，可能在 PPI + DTI 混合图中报错。

期望方向：

- 明确 checkpoint 文件中的 ID 序列化契约。
- 短期可以考虑在 dump 层把 ID 列稳定序列化为字符串。
- 如果需要无损恢复 Python ID 类型，则需要额外保存 ID 类型信息或统一 canonical ID 类型。

---

## P2：影响泛化能力的问题

### Edge routing 逻辑需要从 `GraphBuilder` 中抽出

当前风险：`RelationRecord -> ResolvedEdge` 的路由、合法性判断、方向处理和部分 score 处理逻辑仍然主要服务于 GraphBuilder。这样会让 diagnostics 如果想分析 finalized physical graph，就必须重复路由逻辑，或者只能停留在 BaseRelation 层，缺少最终 `EdgeType` 视角。

期望方向：

- 抽出共享的 `EdgeResolver` 或 `EdgeMaterializer`。
- 统一产出 `ResolvedEdge` 视图，包含 `edge_type`、canonical direction、`normalization_strategy`、`score` 和 provenance。
- diagnostics、GraphBuilder 和 exporter 都消费同一套 resolved edge 语义。
- 无法路由或被过滤的 relation record 不应静默丢弃，而应进入 `data_stage = relation_record` 的 edge resolution audit summary。
- 进入 finalized physical graph 的事实边不应再被后续 step 判定 invalid 或 drop。

### RelationRecord 缺少稳定 `record_id`

当前风险：当前关系记录主要依赖 `source_id + target_id + relation_type + source_dataset + raw_score` 等复合字段追踪身份。对于多来源、多证据、多 score、重复记录或去重后的记录，这种追踪方式不够稳定。

期望方向：

- 为 canonical relation records 增加稳定的 `record_id`。
- 后续 `ResolvedEdge`、TaskEdge、label、exported edge 保留 `record_id` 或可追溯映射。
- audit 能按 `record_id` 汇总 relation record 的命运，例如 resolved、dropped_by_invalid_node、dropped_by_edge_ontology、disabled_by_relation_flag。

### 缺少统一的 `AuditTrail` / `DropEvent` 机制

当前风险：processor、validator、selector/filter、edge routing 等阶段会丢弃或过滤数据，但这些损耗目前还没有统一的审计 sidecar。短期内用户只能从最终图规模倒推问题，难以解释“数据是在哪一步、由哪个规则、因为什么原因消失的”。

期望方向：

- 会导致 drop、改变研究对象集合、影响可追溯性或影响复现的 pipeline step 应产出 basic audit summary，包括 input_count、output_count、dropped_count、drop_reason_counts。
- 主数据流只传递 kept/output data；失败数据不长期混入主 `InteractionStore` / graph builder 路径。
- 可选保留少量 sample records；只有在 debug/full audit 模式下才 dump 全量 rejected records。
- `drop_reason` 应使用稳定机器码，并逐步注册为 `DropReasonSpec` / 聚合为结构化 `DropEvent`，包含 data_stage、pipeline_step、component、reason_code、message 和 metadata。
- 用户注册的 processor、validator、filter、normalizer 和 diagnostic pack 应能提供自己的 reason_code / 模板，避免改核心代码才能获得可解释诊断。

### `InteractionStore._from_dataframe()` 与 `concat()` 的规范化契约需要明确

当前风险：历史审计中提到过 `_from_dataframe()` 可能跳过 canonicalize，`concat()` 合并多个 store 后也可能引入重复行或方向不一致的边。当前主流程大多在已规范化子集上操作，因此短期不一定触发；但随着 relation 类型增多、processor 增多，这会变成更难定位的数据质量问题。

期望方向：

- 明确 `_from_dataframe()` 是内部低层构造器，默认是否应 canonicalize 需要写进代码契约。
- `concat()` 应明确是否去重，以及去重键是否包括 `source_dataset`、`raw_score` 等元数据。
- 对 DTI + PPI + similarity 的混合 store 增加一个小型测试，验证无重复边、方向稳定、metadata 不丢失。

### Validator 仍有 DTI/source-specific 逻辑

当前风险：验证层仍然存在部分针对特定数据源或 DTI 场景的逻辑。对于当前任务可以工作，但会削弱未来 BYOD 数据接入能力。

期望方向：

- 把数据源特定规则移动到配置或插件式 validator。
- 保留通用 validator 核心，只依赖 canonical schema 和节点/关系 ontology。
- DTI 规则作为 reference recipe，而不是框架默认假设。

### `StructureProvider` 仍是 DTI-specific enrichment 组件

当前风险：`StructureProvider` 目前主要服务 DTI 场景，负责给 molecule 补 SMILES、给 protein 补 sequence。这个命名和职责对于 disease、pathway、gene、cell line 等更一般的异构图节点不够泛化，也不利于用户接入自己的外部 API 或本地属性库。

期望方向：

- 保留当前 `StructureProvider` 作为 DTI reference workflow 的兼容实现。
- 抽象出 Entity Enrichment Provider / Attribute Provider 协议，声明支持的 node type、输入字段、输出字段、cache 策略和失败原因。
- 允许用户通过配置注册自己的 enrichment provider。
- enrichment 阶段产出 diagnostics audit summary，例如 input_count、cache_hit、fetched_count、failed_count 和 failure reason。

### ID 类型规范化还没有完全中心化

当前风险：`BaseProcessor`、`IDMapper`、`InteractionStore`、validator 都可能接触外部 ID。虽然当前已经有若干清洗逻辑，但“外部 ID 何时变成 canonical string”这个边界还需要更明确。

期望方向：

- 明确外部 ID 进入 canonical schema 前必须完成类型规范化。
- `IDMapper` 和 `InteractionStore` 对 canonical ID 的要求写入 glossary 和测试。
- 对常见漂移形式增加测试，例如 `2244`、`2244.0`、空值、带空格字符串。

### 蛋白质序列验证过于宽松

当前风险：序列清洗/验证逻辑目前偏实用，可能允许部分不应进入特征抽取的数据通过。

期望方向：

- 明确允许的 amino acid alphabet。
- 对未知字符、空序列、异常长度分别给出策略。
- 将严格程度做成 validator 配置。

### PPI 数据规模需要入口级控制

当前风险：STRING/PPI 数据源很容易让图边数暴涨。如果默认配置过宽，pipeline 可能在真实数据上因为内存、时间或图过密而失控。

期望方向：

- `StringProcessor` 保持 `combined_score` 阈值过滤能力。
- DTI reference recipe 给出保守默认阈值。
- diagnostics 报告按 source、`BaseRelation` 和 `EdgeType` 展示边数贡献，帮助用户判断是否需要收紧过滤。

### Normalizer 应成为可注册扩展点

当前风险：`knowledge_graph.py` 已经有 `normalization_strategy` 字段，但它目前更像字符串约定，而不是明确的可注册 normalizer。未来如果用户接入自己的相似度函数、置信度转换或领域特定 score 变换，需要稳定的注册和追踪方式。

期望方向：

- 在配置中注册 normalizer 名称、目标函数和参数。
- `EdgeDefinition.normalization_strategy` 引用注册名，而不是临时字符串。
- 输出或 sidecar metadata 中保留 `normalization_strategy` / `normalization_params`。
- `source_dataset` 只表示数据或派生来源，例如 `computed_from_tanimoto_similarity`；归一化来源单独记录，不混入 `score` 列名或 `source_dataset`。

### `canonicalize_smiles()` 的类型标注需要修正

当前风险：函数实际返回值与类型标注不完全一致，容易误导调用方和静态检查。

期望方向：

- 让类型标注与实际返回值一致。
- 如果返回值需要表达失败原因，使用明确的结构或 tuple。

---

## P3：工程质量与性能问题

### `InteractionStore.difference()` 仍有性能优化空间

当前状态：正确性问题已经修过，差集不再因为 `source_dataset` 泄漏。但在大规模交互表上，当前 pandas 实现未来可能成为瓶颈。

期望方向：

- 短期保持正确和可测试。
- 中期评估基于索引、多列 merge、Arrow/Polars 的实现。
- 不在当前 alpha 阶段过早重写底层引擎。

### `InteractionStore` 的不可变语义还可以更彻底

当前状态：API 风格已经接近 immutable transformation，但底层仍然是 pandas DataFrame，复制和视图边界需要谨慎。

期望方向：

- 明确哪些方法返回新 store，哪些方法只读。
- 减少外部直接拿到可变 DataFrame 后破坏 store 状态的可能。
- 在文档中把 `InteractionStore` 定义为“逻辑不可变”，而不是承诺物理零拷贝。
