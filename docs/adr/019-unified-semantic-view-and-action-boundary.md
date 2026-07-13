### **ADR-019: 确立统一语义 View、后端查询编译与动作写入边界**

**状态：** 已接受 (Accepted)

**日期：** 2026-07-13

#### **背景 (Context)**

HelixPipe 当前同时出现了两类只读查询需求：

1. 用户通过审计摘要或 `AuditView`（审计视图）查询 `AuditFact`（审计事实），追问某个
   component（组件）对某个实体或关系
   做了什么、为什么这样做。
2. 采样、划分、增强和修复等图算法需要从物理图、研究子图、fold View 或其他图状态中
   选择本轮输入，再由组件执行计算并产生新的图状态或实验产物。

本文沿用少量项目专有名词：`View` 指只读的“视图查询”；`Selector` 指选择实体或关系的
“主体选择器”；`Component` 指拥有一个完整动作责任的“组件”；`policy` 指组件持有的
“策略规则”；`backend` 指真正保存和查询数据的“后端”。后文保留这些英文名，是为了与
现有代码和其他 ADR 对应，不表示它们是另一套概念。

早期讨论容易把这两类视图理解成两套独立系统：审计视图面向解释，算法视图面向算法。
进一步分析后，我们确认它们的底层本质相同：二者都是对后端数据的只读语义
查询。它们的主要差异是查询对象、上下文字段和结果用途，而不是查询机制本身。

HelixPipe 长期可能把审计事实、实体、关系、图状态、fold 归属、可见性和增强来源保存到
真实数据库或表式后端。用户和组件不应直接依赖具体 DataFrame（内存数据表）、表名、
列名或手写 SQL（数据库查询语句）。系统需要一层稳定的领域查询语言，把主体选择器、
图上下文、实验上下文和只读操作编译为 SQL 或其他后端查询。

这与 ADR-017 的定位一致：HelixPipe 的生态位不是替代 SQL、数据库或图计算框架，而是
连接科研关系数据、图实验语义与底层执行后端。

#### **决策 (Decision)**

HelixPipe 将建立统一的 **语义 View 查询层**。

`View` 表示一份只读、可组合、可重放的领域查询定义。它描述“从哪个图状态或事实集合中，
按什么主体、上下文和只读操作取得什么结果”，但不直接新增、删除或修改底层数据。

View 的目标执行路径是：

```text
用户 / Component
  -> Selector + View 定义
  -> View 编译器
  -> SQL / 后端查询计划
  -> 后端存储
  -> 只读结果集
```

SQL 是重要的目标执行语言，但不是上层语义本身。当前实现可以先使用 DataFrame、内存索引
或其他后端；上层 View 不应依赖某个具体数据库产品。

##### **1. AuditView 与 AlgorithmView 共享同一个 View 核心**

`AuditView` 和面向算法的 View 不建立两套平行查询体系。

- `AuditView` 主要查询 AuditFact、AuditEvent、component context、run context 和相关
  artifact identity，用于解释、汇总、下钻和追溯。
- 面向算法的 View 主要查询 entity、relation、edge、graph state、研究子图成员、fold
  membership、role、visibility 和 augmentation provenance，用于向 sample、split、
  augmentation、repair 或 diagnostics 提供只读输入。

二者共享：

- Selector 主体语言；
- View 组合与查询执行框架；
- 后端 schema 编译边界；
- 图状态、运行和实验上下文坐标；
- 只读不变性。

二者可以提供不同的便捷入口、默认投影和允许字段，但这些差异建立在同一个 View 查询核心
之上。

##### **2. Selector 是共享的主体语义，不承担完整查询职责**

`EntitySelector` / `RelationSelector` 继续作为跨 audit、graph、task、export 和 backend
使用的主体选择语言。

Selector 回答“查询的实体或关系是谁”，其稳定字段应描述主体身份和关系语义，例如：

```text
EntitySelector:
  auth_ids, node_types, node_categories, sources

RelationSelector:
  source, target, relation_types, sources, directed
```

同一个 EntitySelector 可以用于：

- 查询作用于某个实体的 AuditFact；
- 查询某个图状态中的实体与关系；
- 作为邻域查询的起点；
- 选择 exporter 输出对象。

Selector 不承担 fold、train/eval role、visibility、graph version、hop count、degree 或
augmentation run 等上下文和图操作语义。这些条件属于 View 的图上下文、实验上下文或
只读操作。

因此，View 查询可以理解为：

```text
View Query
  = Subject Selector
  + Graph Context
  + Task / Experiment Context
  + Read-only Operation
  + Projection
```

具体 Context 和邻域子图 API 的字段形状留待后续设计，不在本 ADR 中提前固定。

##### **3. 条件图 View 是对固定全集的全局有条件读**

HelixPipe 将把“在某种实验条件下可以读取研究子图中的什么”表达为不可变的条件图
View。框架内保存这一定义的核心对象命名为 `GraphViewDefinition`。它不是一份实际节点表
或边表，而是一份可组合、可解释、可编译的只读查询定义。

`GraphViewDefinition` 执行后得到只读 `GraphViewResult`；需要把结果保存为可恢复产物时，
形成 `GraphViewArtifact`。定义、一次查询结果和持久化产物不能混用同一个对象身份。

每个 `GraphViewDefinition` 必须绑定明确的查询全集。这个全集至少由以下身份共同确定：

- 输入研究子图或其他基础产物的固定版本；
- Registry（注册表）的版本，用于确定已登记的主体、字段和值；
- Ontology（本体系统）的版本，用于确定类型、关系词汇、层级和别名；
- 当前 View 查询的对象类型，例如实体、关系、特征或完整图输入。

因此，取反不能表示没有范围的全局 `NOT`。它必须解释为“在这个已绑定的全集中，排除
满足某个条件的对象”。例如：

```text
research_graph_entities - test_entities
allowed_test_background - test_targets
```

Registry 和 Ontology 使字段逻辑可以机械执行，但它们提供的“字段取值全集”和“已登记
主体全集”不自动等同于当前实验的“研究子图全集”。View 必须显式保留这个范围差异。

长期 View 查询语言采用两层组合：

```text
Selector 表达式：
  对已登记字段和主体条件执行与、或、非

View 表达式：
  在明确的基础 View 上执行并集、交集、差集和引用组合
```

Selector 是 View 的叶子条件，不承担完整 View 的上下文和集合组合。View 的集合运算必须
带有类型；实体集合不能直接与关系集合做差，完整图 View 应通过领域方法组合实体、关系、
特征和派生资产，并检查可见关系的端点是否完整。

这些表达式保存为不可变的查询表达式树，再由机械 capability 编译为 SQL、DataFrame
查询或其他后端操作。该 capability 只负责字段验证、Registry / Ontology 展开、类型检查、
表达式规范化和后端编译，不拥有实验策略或数据写入责任。

完整 DSL（声明式查询语言）的具体语法现在不实现，但上述有类型、绑定全集、可以解释和
可以跨后端编译的方向是长期契约，不只是保留的一种候选方案。

##### **4. FoldPlan 是具有明确字段语义的 GraphViewDefinition 组合**

外部实验协议、YAML 配置和 CV preset 是帮助用户声明实验的便利接口。它们应先展开默认值、
模板和布尔开关，并通过 dry-run（只预览、不提交）向用户展示最终语义；解析完成后，框架
内部以不可变的 `FoldPlan` 作为核心计划对象，不要求后续 component 继续理解原始 preset。

`FoldPlan` 不内嵌实际节点表或关系表。它保存输入研究子图身份、fold 身份、生成来源、约束
和若干具有明确字段含义的 `GraphViewDefinition`，例如：

```text
FoldPlan
  train_inputs
  train_targets
  validation_inputs
  validation_targets
  test_inputs
  test_targets
```

`*_inputs` 对应的 `GraphViewDefinition` 表示相应使用阶段模型可以读取的完整数据世界，
包括允许的实体、关系、特征和增强资产；`*_targets` 表示相应阶段用于训练或评估的答案
集合。二者在语义上不同，但不要求建立两套平行的 View 类型或逐行角色状态表。

实体或关系的角色可以由它属于哪些命名 `GraphViewDefinition` 推导。例如，一条关系同时属于
`train_targets` 和 `train_inputs`，表示它既是训练答案，也允许作为训练输入；一条关系属于
`test_targets` 但不属于任何 `*_inputs`，表示它是被隐藏的测试答案。

不同命名 View 可以合法重叠，`FoldPlan` 通过显式约束检查不允许的重叠，例如测试答案不能
进入模型可见输入。随机分配若能从固定输入身份和随机种子稳定重建，可以保存查询定义；
否则 `FoldPlan` 应引用已保存的成员索引或计划产物，而不是依赖会漂移的实时查询结果。

普通打印应说明 View 的静态规则，不隐式访问后端；需要实际数量、重叠、样例和约束检查时，
应显式通过只读执行器生成报告。FoldPlan 的报告是其命名 View 报告和跨 View 约束结果的组合。

##### **5. View 可以执行只读计算，但不能产生新的领域事实**

View 的只读不变性不意味着只能做简单字段过滤。View 可以执行为了确定结果集合所必需的
只读计算，例如：

- 关系过滤；
- 并集 / 交集 / 差集；
- 表连接；
- fold / role / visibility 过滤；
- 邻域展开；
- 只读投影、分组和聚合。

判断边界如下：

```text
计算结果只回答“本次选中了什么”
  -> 属于 View

计算结果产生新的边、角色、分数、修复计划或图状态
  -> 属于 Component / Algorithm / Action
```

例如，两跳邻域应由 View 的邻域操作表达，并以 EntitySelector 作为起点；它不是新的
EntitySelector 类型。相似度计算并生成新边则属于 augmentation component，而不是 View。

##### **6. Component 拥有策略、执行、迭代和写入责任**

算法执行路径保持：

```text
用户声明
  -> Policy
  -> Component
  -> 构造 / 执行只读 View
  -> Algorithm
  -> 产生新 graph state / membership / role / plan / artifact
  -> Storage Backend 提交
```

Component 理解并持有 policy，负责：

- 构造算法需要的 View；
- 调用 sample、split、augmentation、repair 或其他算法；
- 检查结果是否满足策略与 diagnostics 条件；
- 必要时重复或渐进式执行；
- 产出可追踪的新数据、图状态或实验产物；
- 生成必要的 audit evidence。

View 不隐式触发写入。即使后端未来可以使用 `INSERT ... SELECT ...` 一类 SQL 优化，语义上
仍由 component / action 拥有写入，View 只定义其读取部分。

##### **7. 图状态的逻辑身份与物理存储方式解耦**

Physical Graph、Augmented Graph、研究子图和 Fold View 首先是逻辑上可区分、可重建的
图状态，不要求分别对应固定的 Python class、DataFrame 或数据库表。

底层可以选择：

- 统一边表，并通过边来源、派生来源和图状态条件查询；
- 物理边与增强边分表；
- 基础图加新增 / 隐藏索引；
- 完整 checkpoint；
- 基础 checkpoint 加差异记录；
- 其他能保持语义等价的存储方式。

完整物理图文件可以按需落盘，但逻辑 checkpoint 身份不能缺失。系统必须能够回答：

- 某次 View 基于哪个输入图状态；
- 某条边是物理事实还是派生事实；
- 某条派生边由什么 component、policy 和输入 View 生成；
- 如何重建增强前的物理事实集合；
- 如何重建某个 fold 或实验阶段的模型可见图。

`source_dataset = computed` 只能说明边来自计算，不能独自承担完整来源链路。具体字段布局
留给后端 schema 设计，但语义上必须保留输入图身份、生成责任和 policy 身份。

##### **8. 算法执行与 Audit 观察保持分离**

算法主线不依赖 AuditFact 承载正常数据或控制流程：

```text
执行路径：
用户策略 -> Component -> View -> Algorithm -> 新产物

观察路径：
Component / Algorithm / Diagnostics -> AuditFact -> AuditView -> 用户
```

进入图实验阶段后，许多动作表达的是 sampled、assigned、visible、blocked、ignored、
materialized、retried 或 accepted，而不是 physical fact 被判定为 invalid。Audit 可以逐步
扩展到解释这些正常实验决策和迭代过程，但不应复制全部正常图数据，也不应成为算法的数据
入口。

AuditFact 的具体 event 扩展由 ADR-013 的后续修订负责。本 ADR 只固定：Audit 是统一
View 体系下的观察对象，不是算法执行控制面。

##### **9. HelixPipe 是 SQL 与图实验语义之间的桥梁**

底层 SQL / 表式后端擅长过滤、表连接、分组、聚合、索引和持久化，但不理解：

- CV / cold-start / fold 语义；
- physical、augmented 与 task graph 的事实边界；
- background / augmentation visibility；
- Selector 的 biological subject 语义；
- component ownership、policy provenance 和 audit explanation。

HelixPipe 负责把这些领域概念编译成后端可执行的查询与动作。它不替代 SQL，也不把 SQL
泄漏为用户必须手写的实验接口。

#### **非目标 (Non-Goals)**

本 ADR 不立即规定：

- View Context、Neighborhood View、Graph Context 或 Task Context 的最终类名和字段；
- 声明式 View DSL 的具体语法、Python 运算符和 YAML 字段；
- Registry / Ontology 的最终 API、扩展注册方式和版本存储格式；
- 未知字段值的取反语义、Ontology 子类型的默认展开规则；
- Relation 集合默认按原始关系事实还是规范关系判断身份；
- SQL 方言、数据库产品或表式后端；
- 两跳邻域的具体执行算法；
- sample / split / augmentation / repair 的具体 policy；
- GraphViewDefinition、GraphViewResult、GraphViewArtifact、FoldPlan 或 checkpoint 的最终 API；
- AuditFact 的新增 event code 和 detail schema；
- 现有 DataFrame 实现的迁移计划。

这些结构应在真实 View 查询需求和 backend 原型中逐步确定，不能反向改变本 ADR 的只读
View、动作写入、Selector 共享与存储解耦边界。

#### **后果 (Consequences)**

**正面影响：**

- AuditView 与算法查询不再重复设计 Selector、过滤、上下文和后端执行机制。
- Selector 保持小而稳定，同时能跨 audit、graph、task、export 和 backend 复用。
- GraphViewDefinition 和 FoldPlan 可以用少量不可变查询定义表达模型在各阶段可读的完整数据世界，
  不要求给全部实体和关系复制逐行角色状态。
- Registry / Ontology 驱动的有类型 View DSL 可以把用户领域语言稳定编译到不同后端，并在
  dry-run 中解释 preset 展开、取反范围和最终查询结构。
- Sample、split、augmentation 和 repair 可以共享只读数据入口，但仍由各自 component
  拥有业务策略、迭代和写入责任。
- Physical / augmented / fold 语义不再绑定具体 DataFrame 或表布局，未来可迁移到
  DuckDB、Parquet、SQLite 或其他后端。
- HelixPipe 的生态位更清楚：向上提供图实验领域语言，向下编译为 SQL 与后端执行。

**负面影响/权衡：**

- View 核心需要同时服务审计表与 graph / task 表，对 schema 编译边界要求较高。
- 邻域、递归关系和图结构查询可能无法只靠简单 SQL filter，需要递归查询、索引或图计算
  backend 配合。
- 统一 View 核心如果过早扩展为完整脚本语言，会引入语法、类型检查、优化和兼容负担；
  因此近期应从小型 Python 查询对象和真实用例开始。
- View DSL 的跨后端一致性依赖固定 Registry / Ontology 版本、明确的查询全集和稳定的对象
  身份；这些语义不能交给各后端自行猜测。
- 逻辑 graph state 与物理存储解耦后，checkpoint 身份、来源链路和写入一致性必须成为
  明确契约，不能依赖临时 DataFrame 状态。

#### **关联文档**

- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md`
- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- `docs/adr/017-programmable-graph-experiment-compiler.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/decision_map.md`
