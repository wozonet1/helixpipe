### **ADR-028: 确立 MetricFormula 抽象计算、RegisteredFormula 与运行时绑定边界**

**状态：** 部分由 ADR-032 与 ADR-033 取代；由 ADR-029 补充；Factory 局部由 ADR-031 取代
（Partially superseded by ADR-032 and ADR-033; amended by ADR-029; Factory boundary
partially superseded by ADR-031）

**后续补充：** [ADR-029](029-metric-pack-and-domain-scoped-computation-composition.md) 为既有
author-aware 说明命名 `FormulaDescription`，确认不新增 FormulaComputation，并补全
DiagnosticPack 的公共执行、引用与 checkpoint 边界。Formula 对不感知具体 ontology 的形式图
结构进行计算，并保留有序返回；FormulaDescription 当前继续有效。`universe` 可选性、显式
Result inputs 与 binding 范围已由下面的 ADR-032 进一步修订。

**后续局部取代：** [ADR-031](031-positive-graph-view-factory-expansion-and-pack-boundary.md) 保留
本文 Formula、RegisteredFormula、`universe`、显式变量与纯 binding 边界；取代“Factory 只形成
一次已明确 producer binding”的偏窄回答。当前 Factory 是展开后消失的 Pack authoring 语法糖，
规范 MetricComputation 仍只直接依赖 bound GraphView 与其他显式 producers。

**后续局部取代：**
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 保留 Formula
对形式图结构的计算、有序返回、FormulaDescription 与 RegisteredFormula；取代 Formula 可以脱离
形式图 receiver、把上游 Mapping / Partition / MetricResult 作为普通形式输入，以及用另一
Formula 承担结果聚合的回答。当前 MetricFormula 声明一个形式 GraphView receiver，自身不绑定
具体 Data 或 GraphViewComputation；实际输入 GraphView 由 MetricComputation application 绑定，
标准 value 运算由 Result Algebra 承担。

**后续局部取代：**
[ADR-033](033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md) 保留唯一形式图
receiver、Formula 不感知具体 ontology 角色、RegisteredFormula 与 application binding；取代所有
type / category / source 选择都必须先产生外部 View 或集合 producer 的过宽回答。当前只允许固定
graph-formal attribute axis 的不透明值在 Formula 内推导评价主体，图算法可读 universe 的收窄仍
必须由上游 GraphView 表达。

**决策形成日期：** 2026-07-22

**正式记录日期：** 2026-07-22

**Awareness basis：**

- Semantic authority:
  - graph-aware 主导 MetricFormula 不感知具体 ontology 的形式图计算语义；
  - author-aware 主导 RegisteredFormula 的公共注册、说明与呈现契约；
  - computation-aware 主导 MetricComputation binding、identity 与重放。
- Supporting: experiment-aware 只提供本次绑定和解释坐标，不进入通用 Formula。
- Recorded as: decision-time reasoning；本 ADR 是一个显式 cross-awareness 边界，各 awareness
  只保留自己的原生主导权。

**修订：**

- 部分取代 ADR-024 中“MetricFormula 隐式读取 bound GraphView 完整总体”以及暂留
  `MetricDefinition` 的回答；
- 保留 ADR-024 的 GraphView 端点闭合、Formula identity-neutral、Selector 位于 Formula 外、
  factory 不执行 Data、MetricResult 保存丰富证据以及 AuditQuery 独立领域边界；
- 补充 ADR-020 的 Definition / Action -> bound Computation -> Result 模型：MetricFormula 是
  抽象 Action，具体 GraphView 和其他 producers 只在 MetricComputation 中绑定。

#### **背景 (Context)**

ADR-024 已经把 GraphView 统计总体、MetricFormula、GraphOperator、factory 和 MetricResult 的
责任分开，但仍以“Formula 隐式读取当前 bound GraphView”描述公式与数据的关系。这种表述容易把
Formula 误解为带有一个特定 GraphView 形状输入的 Metric 配置对象，并进一步让公式预先声明它
应用于哪一种 HelixPipe entity、relation 或 graph world。

当前真实需要的是更接近抽象数学函数的 Formula：它只认识 graph-aware 的形式结构和运算，不
认识 ontology 类型、具体 identity、GraphViewDefinition、LayerMode、scope、fold 或 backend。
同一个 Formula 应能在绑定不同 GraphViewComputation、匿名集合或上游 MetricComputation 时保持
不变；具体数据世界只决定 bound MetricComputation identity。

同时，纯计算表达式不足以直接服务研究者。Formula 作者需要说明显式输入变量、参数和有序结果
变量在某种使用语境下如何阅读，并允许框架把实际绑定的 GraphViewDefinition 或 producer 名称
渲染进人类可读文字。若把这些说明直接写进 MetricFormula，修改措辞也会看起来像计算语义改变；
若由框架根据表达式自动猜测“参照总体”或科学含义，又会越过 author-aware 和 experiment-aware
边界。

因此，需要同时固定：纯 Formula、author-aware 注册包装、运行时 binding、有序返回契约和计算
identity 之间的关系。

#### **决策 (Decision)**

##### **1. MetricFormula 是匿名结构上的抽象表达式函数**

`MetricFormula` 只声明：

- 可选且唯一的 `universe` receiver 关键词和显式形式输入；
- 参数；
- 由选择 / 过滤表达式、集合运算、标量运算与 GraphOperators 组成的纯计算表达式；
- 有序返回签名与各返回项的基础结构类型；
- empty、zero、undefined 与 not-applicable 的计算语义；
- 会改变可观察结果的 Formula / operator 行为版本。

第一版只需要能区分 graph-aware 的基础结构类别，例如 `Graph`、`EntitySet`、`RelationSet`、
`Scalar`、`Mapping` 与 `Partition`。这里的 entity 和 relation 是匿名形式角色，不携带 drug、
protein、ligand、PPI、DTI、source 或其他 ontology 含义。Formula 可以使用同类集合约束或简单的
结构类型变量，但当前不建立完整通用类型系统。

Formula 内部可以使用 selection / filter 等匿名计算符号和 GraphOperator；现有 ontology-aware
`SubjectSelector` 不进入 Formula。按 type、source、task role 或具体 identity 产生局部集合的
动作必须先由 Formula 外部的 GraphViewDefinition、query 或其他 producer 完成。

##### **2. `universe` 是可选且唯一的完整图 receiver**

Formula 可以使用保留名词关键词 `universe` 取得当前绑定图的三个完整根对象：

```text
universe.graph
universe.entities
universe.relations
```

三者分别表示完整、端点闭合的 Graph，完整 EntitySet 和完整 RelationSet，并且必须满足：

```text
entities(universe.graph) == universe.entities
relations(universe.graph) == universe.relations
endpoints(universe.relations) subset-of universe.entities
```

`universe` 逻辑上表示由 bound GraphViewComputation 产生的完整图值；
GraphViewComputationID 只是 binding、依赖与复现身份。MetricFormula 本身不绑定 GraphView。只有
具体 MetricComputation 把一个 GraphViewComputationID 绑定为当前 receiver：

```text
same MetricFormula
  + universe -> GraphViewComputation A
  -> MetricComputation A

same MetricFormula
  + universe -> GraphViewComputation B
  -> MetricComputation B
```

`universe` 不允许被普通变量遮蔽，也不开放 type、source、LayerMode、scope、fold、endpoint、
neighborhood、component、mapping、partition 或其他派生属性。Formula 若需要这些结构，必须通过
匿名表达式 / GraphOperator 构造，或通过显式形式变量接受独立 producer 输入。

每个 Formula 至多有一个 `universe` receiver。Formula 使用它时，MetricComputation 必须绑定恰好
一个 GraphViewComputationID；Formula 完全不使用它时，例如只比较两个已经对齐的 Mapping，可以
不要求 graph receiver。多个图必须声明为显式 Graph 变量，不能引入多个 `universe` receivers。
属性、方法或其他表面访问语法仍可延后，但规范表达式只能保留上述三个完整根对象。

##### **3. Formula 预声明输入、参数与有序返回签名**

Formula 的显式输入变量、参数变量和有序返回变量必须在执行前声明基础结构类型。局部变量只在
表达式内部成立，不接受外部 binding。执行器必须按声明顺序取得 Formula 的最终返回值，并检查：

- 返回项数量与声明一致；
- 每一项的基础结构类型与相应返回声明一致；
- Mapping、Partition 等结果满足 Formula 已声明的结构约束。

一个 Formula 仍然只有一个主要输出：完整的有序返回值共同进入同一个 MetricResult，不形成多个
Result identities 或 DAG dependency nodes。第一版允许扁平的有序返回项，不支持 Mapping / Set /
Partition 的递归嵌套；典型 Formula 应优先保持一个返回项，只有同一次机械计算产生的不可分原子
证据才使用多个返回项。

`Mapping` 的 value 不限于 Number。第一版至少允许 Scalar、其他匿名 Subject 或明确 disposition；
`Partition` 虽可机械表示为主体到 run-local group 的映射，但仍保留完整覆盖、互斥分组和每个主体
恰好属于一个组的独立语义。

##### **4. RegisteredFormula 是开放的 author-aware 注册包装**

`RegisteredFormula` 包装一个 MetricFormula，并为公共 authoring、registry 发现、factory binding、
文档和呈现提供人类可读 metadata。它至少可以为 Formula 整体、每个显式输入变量、每个参数和
每个有序返回变量提供一一对应的名称、说明或文字模板，并为当前 bound graph 保留概念上的
`{universe}` 替换位置。

框架不规定 `reference_graph`、`evaluated_relations`、`uncovered_subjects` 等固定科研角色词表。
Formula 作者根据自己的抽象计算自由命名变量和结果，并负责说明局部参照总体和结果含义。呈现层
只把实际 binding 的 GraphViewDefinition / producer 易读名称替换进模板，不根据表达式自动猜测
科学解释。

同一个 MetricFormula 可以有多个 RegisteredFormula，例如同一个集合差公式可以分别注册为增强
覆盖缺口、fold leakage overlap 或候选关系差异。标题、说明和模板属于 authoring / presentation
metadata；它们的修改不改变数学计算 identity，也不要求重算。公共变量或结果名称的变化可能是
authoring compatibility change，但若规范表达式、类型和顺序未变，不构成计算语义变化。

##### **5. Binding 只连接、检查和规范化，不隐藏数据变换**

Metric binding 把：

- `universe` receiver 绑定到至多一个 GraphViewComputationID；
- 显式 Graph / EntitySet / RelationSet 变量绑定到相应 producer ComputationIDs；
- Mapping / Partition 变量绑定到相应上游 MetricComputationIDs 的主要输出；
- 参数绑定到规范化值；
- 必要 thin Context / ComputationHub 与行为条件绑定进同一 MetricComputation。

Binding 在执行前检查必需变量、基础结构类型、producer 声明、匿名 identity-space 兼容约束和
GraphOperator capability；不读取实际 payload、枚举成员或根据空集改写 Formula。实际成员是否
属于声明总体、relation endpoints 是否闭合、Mapping 是否覆盖定义域、Partition 是否完整等只能
在解析 producer 后作为 runtime data-contract validation 检查。

Binding 不得过滤 relation type、缩小 entity universe、自动取 endpoints、改变方向、合并多重
关系、自动对齐 identity spaces 或根据数据选择另一 Formula。这些行为必须分别由上游 producer、
Formula / GraphOperator 或显式 comparison / alignment computation 拥有。

不再需要单独的 `MetricDefinition`。Factory 是 authoring convenience：选择 RegisteredFormula、
展开默认参数、接收明确 producers、完成 binding 和基础检查、生成可读默认名称，并直接形成
MetricComputation；它不是新的领域 identity 或 Result owner。

##### **6. 规范化计算语义与呈现 metadata 分离**

Formula 规范化至少固定：

- `universe.graph`、`universe.entities` 与 `universe.relations` 三种根访问的规范表达式；
- 显式输入和有序返回的结构签名；
- 参数默认值与行为条件；
- 表达式和 GraphOperator 的规范身份 / 语义版本；
- 不影响表达式关系的内部局部变量改名。

MetricComputation identity 继续遵守：

```text
MetricComputation
  = Data producer bindings
  + normalized MetricFormula Action
  + thin Context / ComputationHub
  + normalized parameters
  + behavior-affecting conditions
```

具体 `universe` binding、局部集合或上游 Metric producer 改变会改变 MetricComputation identity。
人类可读标题、文字模板、用户命名、factory 命名规则和等价 backend 的物理实现不改变计算
identity。

##### **7. Formula 解释计算；呈现结合 Formula 说明与实际 binding**

GraphViewDefinition / GraphViewComputation binding 确定当前 `universe` 可以读取的最外层完整总体；
Selector、query 或其他 producer 则把局部 EntitySet、RelationSet、Graph、Mapping 或 Partition
绑定为显式形式输入。Formula 可以从完整根对象、显式局部输入和内部匿名运算继续构造局部参照
总体。这样从逻辑上同时覆盖“默认全集”与“显式部分”，但不允许 receiver 和局部 producer 相互
替代。

框架不能从最终 Set / Mapping / Partition 自动推断局部总体的科学含义。Formula 作者必须在
RegisteredFormula 说明中解释对应变量、结果和参照关系，呈现层再显示实际绑定坐标。

Formula 决定抽象结果、定义域和 disposition 的计算含义；MetricResult 保存绑定后的实际 identities、
有序结果项、完整 member evidence 和复现坐标。Summary、table、plot 和 report 继续只是薄
projection，不能重新解释 Formula 或成为第二套事实来源。

#### **不变量 (Invariants)**

1. MetricFormula 不绑定或认识具体 GraphView、LayerMode、scope、fold、ontology、identity 或
   backend；具体 Data 只在 MetricComputation binding 中进入。
2. `universe` 是 Formula 可选且唯一的 bound receiver；它只提供完整 Graph、EntitySet 与
   RelationSet，不是 executor 隐藏全局状态。
3. Formula 在执行前声明显式输入、参数和有序返回的基础结构类型；执行结果必须按相同顺序和
   类型返回。
4. 一个 Formula 的有序返回共同形成一个主要输出和一个 MetricResult，不产生 named Result DAG
   nodes。
5. RegisteredFormula 的角色名称、说明和模板开放给 Formula 作者，不建立固定科研角色词表。
6. RegisteredFormula metadata 不改变数学计算 identity；Formula 结构语义、producer bindings、
   参数和行为条件决定 MetricComputation identity。
7. Binding 不读取 payload、不猜测科研意图，也不隐藏选择、转换、对齐或计算。
8. Formula 的局部参照总体由表达式与作者说明拥有；框架只呈现实际 binding，不自动推断科学
   含义。

#### **拒绝的路径 (Rejected Alternatives)**

- **让 MetricFormula 自身拥有一个 primary GraphView：** 把抽象公式绑定到 HelixPipe 数据对象，
  使 Formula 无法自然复用到不同结构变量或上游 Metric outputs。
- **采用 `self` 作为正式关键词：** 它会过早暗示 Python / 面向对象的实例与属性模型，不能直接
  表达“默认完整总体”的设计意图。
- **把 `universe` 展开为作者必须重复声明的固定 `reference_graph` 输入角色：** 把常见完整总体查询
  变成样板配置，并错误固定公共科研角色词表。
- **由框架从 Set / Mapping 结果自动推断参照总体与科学含义：** 局部总体可能由任意 Formula
  表达式形成，机械追踪不能替代 Formula 作者的解释。
- **允许执行后才发现动态返回形状：** 破坏基础类型检查、结果读取和执行前 identity 契约。
- **让 binding 为适配 Formula 暗中筛选、投影或对齐数据：** 相同 Formula binding 将隐藏不同
  计算语义，无法重放和比较。
- **让人类可读模板进入 Computation identity：** 纯措辞修改会无谓使缓存失效并制造新科研计算。
- **保留 MetricDefinition 作为 Formula 与 binding 之间的中层身份：** 它与 Formula 声明和 fully
  bound MetricComputation 重叠，没有保护新的语义不变量。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 合法 Formula 无法用一个可选 `universe` receiver、显式结构变量、参数和有序扁平返回表达；
- 必要指标必须在 Formula 内理解 ontology、具体 identity 或 pipeline stage，且无法由上游匿名
  producer 与 author-aware 说明表达；
- 同一个纯 Formula 无法安全拥有多个 RegisteredFormula，说明 metadata 实际改变计算含义；
- Binding 必须根据实际 payload 选择或重写 Formula 才能保持确定性，且无法把该行为提升为显式
  producer、operator 或 policy；
- 真实第一版指标要求嵌套返回结构，扁平有序返回会丢失不可分的原子证据或造成重复计算。

#### **明确延后 (Deferred)**

- `universe` 三种根访问采用属性、方法还是其他形式，以及变量、返回和模板的最终 class、field、
  decorator、Python API 与 DSL 表面语法；
- 完整泛型 / 递归类型系统、嵌套 Mapping / Set / Partition 和复杂 path / pair / community 结果；
- RegisteredFormula registry、发现、版本、国际化和模板渲染协议；
- MetricResult storage schema、evidence reference、分页、缓存和 materialization；
- Comparison / Delta alignment API 与跨 identity-space 物理实现；
- GraphOperator catalog、backend capability protocol 和 SQL / hybrid / pure-function routing；
- factory、preset、Metric pack、Notebook、CLI、Web、MCP 与可视化的具体接口。

#### **关联文档**

- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/adr/026-author-aware-public-language-and-extension-boundary.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/design_principles.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
- `docs/notes/design/graph_diagnostics.md`
- `docs/notes/design/metric_execution.md`
