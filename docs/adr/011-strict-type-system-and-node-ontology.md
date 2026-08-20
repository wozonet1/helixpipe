### **ADR-011: 确立 canonical entity identity 与图资产语言的强类型边界**

**状态：** 已接受 (Accepted)

**实现状态：** 已实施；当前代码仍使用 `NodeProfile`、`NodeType`、`NodeCategory`、`BaseRelation`、
`LogicID` 与 `LocalID` 等强类型边界。2026-07-01 的语义修正见本文“后续修正”。

**日期：** 2026-05-20

#### **背景 (Context)**

在完善 `IDMapper` 和 `SelectorExecutor` 的过程中，我们发现底层的数据流转存在严重的**“坏味道（Bad Smells）”**：

1. **基础类型偏执 (Primitive Obsession)**：节点类型（如 `"drug"`）和基础关系（如 `"interacts_with"`）被大量表示为原生的 `str`。这导致函数签名缺乏语义，且无法利用静态检查器（MyPy）防呆。
2. **语义重载与模糊 (Semantic Overloading)**：`meta` 这个词被滥用。它在配置中代表分类（Taxonomy），在选择器中代表筛选条件，在 `IDMapper` 中又代表一个字典 `{"type": "drug", "sources": ...}`。
3. **认知摩擦 (Cognitive Friction)**：我们在原始数据、结构补全、实体校验和最终图构建阶段混用 `Entity` 与 `Node`，但没有定义清晰边界。这使得同一列名有时表示领域实体身份，有时又表示图节点身份。

为了让系统达到真正的准工业级安全标准，我们需要一套严谨的类型系统和统一的领域语言。

#### **决策 (Decision)**

我们将全面实施基于 **领域驱动设计（DDD）** 的类型重构，确立“canonical entity identity 与 graph asset 角色”的分层统一语言：

1. **建立 Entity 与 Node 的语义边界**：
   - `Entity` 表示领域实体阶段，关注 PubChem CID、UniProt ID、SMILES、蛋白序列、来源数据集和领域校验。结构补全、身份规范化、分子/蛋白校验等阶段继续使用 `entity_id` / `entity_type`。
   - `IDMapper.finalize_with_valid_entities()` 表示实体身份从候选/收集状态进入 finalized canonical identity 状态。它会确定 canonical profile、分配 `LogicID`、建立 `AuthID <-> LogicID` 映射，并成为后续 selector、diagnostics、task split、graph build 和 exporter 共同消费的实体身份 SSOT。
   - `Node` 表示 finalized entity 在图资产或图计算视角中的角色，关注图本体、局部子图 ID、节点特征、边路由和模型输入。`Node` 不应被理解为取代 `Entity` 或 relation record 主事实轴。
   - 废弃 `EntityMetaConfig` 和旧式 `entity_types` 配置命名，重命名为 `NodeTypeDefinition` 和 `node_ontology`，因为它们描述的是 finalized entity 在 graph ontology 下的类型角色。
2. **建立严格的分类学类型别名 (Taxonomy Aliases)**：
   - 在 `typing.py` 中定义 `NodeCategory` (如 `"molecule"`), `NodeType` (如 `"drug"`), `BaseRelation`, `EdgeTypeName`。所有函数的入参必须使用别名而非 `str`。
   - 引入 `LocalID` 和 `LogicID` 来严格区分局部张量索引和 HelixPipe 编译层的 canonical identity。
3. **引入 `NodeProfile` 结构体**：
   - 废弃松散的 `meta` 字典。`IDMapper` 将返回强类型的 `@dataclass class NodeProfile`，明确包含 `node_type` 和 `sources` 属性，供 `SelectorExecutor` 安全调用。
4. **解决循环依赖**：
   - 确立 `typing.py` 为绝对的单一事实来源（SSOT）。利用 Python 的 `if TYPE_CHECKING:` 块包裹重量级导入，彻底消除与配置类的交叉死锁。

#### **命名边界 (Naming Boundary)**

| 名称 | 使用阶段 | 含义 |
| --- | --- | --- |
| `entity_id` | enrich / validate / pre-finalize | 权威领域 ID，例如 PubChem CID 或 UniProt accession。 |
| `entity_type` | enrich / validate / pre-finalize | 候选实体类型，用于选择结构补全和校验策略。 |
| `node_type` | post-finalize / graph asset role | `node_ontology` 中确定后的 graph ontology 类型角色。 |
| `logic_id` | post-finalize / compilation identity | HelixPipe 内部 canonical entity identity，不只服务图构建，也服务 split、diagnostics、label 和 export。 |
| `local_id` | fold graph / tensor | 当前 fold 子图内的局部张量索引。 |

#### **后续修正 (2026-07-01)**

本 ADR 原始标题和部分表述偏向“图中心化”。后续 audit / task graph 设计明确了更准确的原则：record / entity / biological semantics 是主事实轴，graph 是受控派生的检查、建模和导出视角。因此，`IDMapper` 不应被理解为纯粹的图节点转换器，而应理解为 canonical entity identity manager。

`finalize_with_valid_entities()` 是身份编译边界，不是业务语义被图论视角吞掉的边界。finalize 后，entity 仍然可以通过 `AuthID`、`LogicID`、source provenance、`node_type` / category 被 selector、diagnostics、task split、label generation 和 exporter 使用。

当前代码仍使用 `NodeProfile`、`node_type`、`nodes_by_type` 等命名。这些名称反映了 graph asset 视角，但也可能误导读者以为 IDMapper 只服务图构建。

TODO: 未来可以在一次独立命名清理中引入 `EntityProfile` / `canonical_type` 等更准确的命名，并保留 `node_type` 作为 graph-facing alias；不要在 audit / task graph 接入期间做大规模重命名。

#### **后果 (Consequences)**

**正面影响：**

- **极致的静态安全**：通过 IDE 和 MyPy，类型错误（如拼错字典键名、混淆全局ID和局部ID）将在编写时被秒杀。
- **低认知负担**：领域数据阶段保留 `Entity` 的表达力；进入图资产、PyTorch Geometric (PyG) 或 baseline artifact 时使用 `Node` 语言（如 `node_types`, `edge_types`），但不把 graph 视角提升为主事实层。
- **清晰的代码契约**：调用方不再需要“猜”返回的字典里有什么键。

**负面影响/权衡：**

- 需要对现有代码库进行一次全局的正则表达式替换和测试修复。但这笔一次性的“技术债务偿还”为未来的 K-Core 和多维图拓扑诊断铺平了道路。
