### **ADR-011: 确立图中心化的领域统一语言与强类型系统**

**状态：** 已实施 (Implemented)

**日期：** 2026-05-20

#### **背景 (Context)**

在完善 `IDMapper` 和 `SelectorExecutor` 的过程中，我们发现底层的数据流转存在严重的**“坏味道（Bad Smells）”**：

1. **基础类型偏执 (Primitive Obsession)**：节点类型（如 `"drug"`）和基础关系（如 `"interacts_with"`）被大量表示为原生的 `str`。这导致函数签名缺乏语义，且无法利用静态检查器（MyPy）防呆。
2. **语义重载与模糊 (Semantic Overloading)**：`meta` 这个词被滥用。它在配置中代表分类（Taxonomy），在选择器中代表筛选条件，在 `IDMapper` 中又代表一个字典 `{"type": "drug", "sources": ...}`。
3. **认知摩擦 (Cognitive Friction)**：我们在业务处理阶段称对象为 `Entity`，但在最终送入 GNN 模型时它变成了 `Node`。这种命名上的不一致在跨模块调用时造成了大脑语境的割裂。

为了让系统达到真正的准工业级安全标准，我们需要一套严谨的类型系统和统一的领域语言。

#### **决策 (Decision)**

我们将全面实施基于 **领域驱动设计（DDD）** 的类型重构，确立“图中心化（Graph-Centric）”的统一语言：

1. **废弃 Entity 语义，全面拥抱 Node 语义**：
   - 明确 `HelixPipe` 作为“异构图编译器”的定位。进入该管道的任何生化分子或蛋白质，统称为 `Node`。
   - 废弃 `EntityMetaConfig` 和 `entity_types`，重命名为 `NodeTypeDefinition` 和 `node_ontology`。
2. **建立严格的分类学类型别名 (Taxonomy Aliases)**：
   - 在 `typing.py` 中定义 `NodeCategory` (如 `"molecule"`), `NodeType` (如 `"drug"`), `BaseRelation`, `EdgeTypeName`。所有函数的入参必须使用别名而非 `str`。
   - 引入 `LocalID` 和 `LogicID` 来严格区分局部张量索引和全局逻辑身份。
3. **引入 `NodeProfile` 结构体**：
   - 废弃松散的 `meta` 字典。`IDMapper` 将返回强类型的 `@dataclass class NodeProfile`，明确包含 `node_type` 和 `sources` 属性，供 `SelectorExecutor` 安全调用。
4. **解决循环依赖**：
   - 确立 `typing.py` 为绝对的单一事实来源（SSOT）。利用 Python 的 `if TYPE_CHECKING:` 块包裹重量级导入，彻底消除与配置类的交叉死锁。

#### **后果 (Consequences)**

**正面影响：**

- **极致的静态安全**：通过 IDE 和 MyPy，类型错误（如拼错字典键名、混淆全局ID和局部ID）将在编写时被秒杀。
- **零认知负担**：代码语言与 PyTorch Geometric (PyG) 的 API 达成了像素级的一致（如 `node_types`, `edge_types`）。
- **清晰的代码契约**：调用方不再需要“猜”返回的字典里有什么键。

**负面影响/权衡：**

- 需要对现有代码库进行一次全局的正则表达式替换和测试修复。但这笔一次性的“技术债务偿还”为未来的 K-Core 和多维图拓扑诊断铺平了道路。
