### **ADR-024: 确立 GraphView 统计总体、MetricFormula 与 AuditQuery 边界**

**状态：** 部分由 ADR-028、ADR-029、ADR-032 与 ADR-033 取代；由 ADR-027 与 ADR-031 补充
（Partially superseded by ADR-028, ADR-029, ADR-032, and ADR-033; amended by ADR-027 and
ADR-031）

**仍然有效：** GraphView 端点闭合、Formula 不绑定具体 subject identity、factory 不执行 Data、
MetricResult 保存丰富证据，以及 AuditQuery 与 GraphView 的领域边界。

**已不再有效：** “MetricFormula 隐式读取 bound GraphView 完整总体”以及暂留
`MetricDefinition` 的回答。

**当前规则：** Formula / binding 的历史决定见
[ADR-028](028-metric-formula-registration-and-runtime-binding.md)，当前 graph-rooted Formula、
GraphScopeDefinition、Graph Anchor 与 Result Algebra 见
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)。Metric /
Pack 公共引用边界见 [ADR-029](029-metric-pack-and-domain-scoped-computation-composition.md)：
MetricComputationID 保持为 Pack 内计算与复用节点，Pack 外部依赖指向
DiagnosticPackComputationID。

**后续补充：** [ADR-031](031-positive-graph-view-factory-expansion-and-pack-boundary.md) 将
GraphWorldEnvelope 固定为具体 View 的最大可读图世界，将 GraphViewDefinition 明确为 Envelope
内的正向可见图描述，并把 Factory 提升为展开后消失的枚举语法糖；本文“Factory 只做固定输入
类型连接”的正文保留为历史表述。

**后续局部取代：**
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 将当前术语改为
GraphScopeDefinition；保留 Formula 不绑定具体 subject identity、Selector 位于 Formula 外与丰富
MetricResult，取代可选 `universe`、独立集合 / MetricResult inputs 及纯 Metric / Hub ancestry 的
回答。

**后续局部取代：**
[ADR-033](033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md) 保留 Formula 不绑定
具体 subject identity、图范围先形成 input GraphView 与丰富 MetricResult；取代“任何 attribute
selection 都必须在 Formula 外”的过宽回答。当前 Formula 可以用固定 graph-formal attribute axis
的不透明绑定值推导评价主体，但不得借此缩小 graph operator 可读的 receiver universe。

**决策形成日期：** 2026-07-19

**正式记录日期：** 2026-07-19

**Awareness basis：**

- Governing: computation-aware
- Supporting: graph-aware、experiment-aware、biology-aware
- Recorded as: decision-time reasoning

**修订：**

- 部分取代 ADR-019 中 Audit 与图算法查询共享同一个领域 `View` 对象、MetricDefinition 可以在
  公式内部继续选择主体的回答；共享的仍是 query compiler、Selector 编译和 backend mechanics；
- 部分取代 ADR-023 中只返回 target relations 或普通对象集合的命名结果也属于
  `GraphView` / `QueryView` 的回答；`GraphView` 当前只表示端点闭合的完整图统计总体，
  target、negative sample 和其他局部主体集合保持为命名集合或查询结果；
- 补充 ADR-019 / ADR-020 / ADR-022 中 Data World Derivation 的应用，以及 ADR-023 中 Scope
  Transition 的推导：前者形成、改变或派生具体数据内容，后者只在已经有效的 canonical members
  中表达实验总体的保持或收紧；
- 保留 ADR-019 / ADR-020 的 Definition -> bound Computation -> Result、producer
  ComputationID 依赖与只读 query 边界，也保留 ADR-023 的 LayerMode、Query / Committed Scope
  Transition 和持续 diagnostics 义务。

**后续补充：** [ADR-027](027-ligand-context-committed-scope-and-paired-graph-worlds.md) 保留本文的
GraphView、MetricFormula、Data World Derivation 与 Scope Transition 分层；进一步确认同一
PhysicalGraph 上的 bound GraphViews 可以形成配对 experiment scopes，再由 owning Pipeline
commit 为后续 candidate / freeze / augmentation 的 sibling branches。

**后续取代：** [ADR-028](028-metric-formula-registration-and-runtime-binding.md) 保留本文的
GraphView 端点闭合、Formula identity-neutral、Selector 位于 Formula 外、factory 不执行 Data、
MetricResult 保存丰富证据与 AuditQuery 独立边界；取代本文“MetricFormula 隐式读取 bound
GraphView”及暂留 `MetricDefinition` 的回答。当前 MetricFormula 是抽象表达式函数，具体
GraphViewComputation 只在 MetricComputation 中绑定为唯一 `universe` receiver；author-aware 说明由
RegisteredFormula 独立包装。

#### **背景 (Context)**

ADR-019 已经确定 Graph / task Metric 只通过 bound graph queries 读取 canonical nodes / edges，
MetricResult 可以保存主体级值和 member set；ADR-020 又确定每个 Computation 都由 Data、完整
Action / Policy、thin Context 与行为条件共同决定。进入“连通覆盖与碎片化”的科研指标设计后，
仍有三个问题没有被这些边界完整回答：

1. 一个图 Metric 的统计语义究竟由输入 View、公式还是机械图算法拥有；
2. 公式怎样保证自己声明观察的总体没有主体被无声遗漏；
3. 查询 AuditFact 的 `AuditView` 与提供完整图统计总体的 graph View 是否仍应共享同一个领域名词。

若把 View 中的类型、来源、具体身份选择继续写进公式，同一连通公式会被错误拆成 PPI、drug、
protein 或具体实体专用版本；公式也会同时承担总体选择和数学计算。反过来，若 factory 在执行前
检查实际成员、空集或具体 identity，再据此决定是否生成公式，Computation identity 就会依赖
尚未执行的 Result。

这也会破坏 MetricResult 的证据完整性。连通性若只保存最大连通分量、孤立比例或少量 summary，
其余实体没有完整结果，用户无法重新投影每个分量、实体类型或实验对象的覆盖情况。当前需要先
固定公式、数据总体、机械计算与结果证据的责任，再继续讨论具体连通算法。

#### **决策 (Decision)**

##### **1. GraphView 是端点闭合的完整图统计总体**

当前 graph-facing `GraphView` 专指一个只读、端点闭合的图总体。它至少具有：

```text
entity universe
+ relation universe
+ endpoint closure
+ resolved LayerMode
+ input / output ScopeState
```

`GraphViewDefinition` 保存怎样从兼容 graph world 得到这个完整总体的可复用查询规则；
`GraphViewComputation` 绑定具体 Data producer、Context、LayerMode 与行为条件后产生 bound
GraphView。该结果相对于上游 ScopeState 建立 `preserving` 或 `narrowing` Query Scope
Transition，但仍然只读，不推进 sequential mainline。

只返回 target relations、negative samples、局部 EntitySet / RelationSet、标量或 Audit facts 的
查询结果不再统称 GraphView。它们可以是命名集合、只读 query result 或其他 result reading
surface；最终对象名和 API 延后。

相对于 MetricComputation，bound GraphView 是纯 Data：它决定本次统计的完整 entity、relation
和 graph universe，但不决定公式怎样计算或结果意味着什么。

##### **2. MetricFormula 是只读 MetricComputation 的语义 Action**

`MetricFormula` 是当前对抽象统计公式的工作名称。它定义：

- 怎样使用完整 GraphView 总体进行计算；
- 需要哪些额外的匿名局部集合变量；
- 可以调用哪些已声明的机械 GraphOperators；
- 每个评价主体必须得到什么结果、分组或处置；
- 空集、零值、数学未定义与不适用怎样解释；
- 会改变可观察结果的公式版本、方向、权重、多重关系或其他行为条件。

公式天然可以读取当前 GraphView 的完整 entity / relation / graph universe。仅仅计算整个图的
规模、连通分量或全体实体度数时，不需要再声明一个代表全集的变量，也不需要知道 entity type、
category、source 或其他不影响公式的具体属性。

因此，同一连通公式可以绑定全关系、PPI-only、base LayerMode 或 augmented LayerMode 的不同
GraphViews。公式身份保持不变；MetricComputation 因 Data producer、LayerMode 或 scope 不同而
具有不同身份。

##### **3. 公式只声明相对于全集的匿名局部统计集合**

只有当科研问题需要观察局部集合相对于完整 GraphView 的性质时，公式才声明额外变量，例如：

```text
A: EntitySet
B: EntitySet
R: RelationSet
G_local: Subgraph
```

这些变量表示匿名统计集合，而不是某个具体 canonical / record / backend identity。公式可以
对抽象主体逐个求值，但不能读取、解释或针对具体 identity 编写分支。执行与 storage 层负责把
主体级结果绑定回 canonical identity space，并在 projection / drill-down 时恢复用户可读身份。

公式内部不使用 Selector。主体类型、来源、类别、任务角色或其他局部总体由公式外部的
GraphViewDefinition、统计查询或上游 producer 决定。公式只能：

- 使用完整 GraphView 总体；
- 使用已经绑定的匿名局部集合；
- 从这些输入通过邻域、端点、连通分量、路径、集合运算等 GraphOperators 推导新的局部集合。

GraphOperator 不能把 identity、type、source 或其他 Selector 逻辑隐藏在机械函数内部。

##### **4. 局部集合是独立 Data dependency，factory 只做类型连接**

匿名 EntitySet / RelationSet / local subgraph 由独立 query 或 producer 产生。它们以 producer
ComputationID 进入 MetricComputation 的 Data dependencies；改变局部集合会改变 Data 依赖和
MetricComputationID，但不会改变 MetricFormula identity。

Metric factory 只负责：

- 检查公式变量与输入集合的抽象类型和兼容关系；
- 把 GraphView 与局部集合 producer IDs 连接到公式的有类型槽位；
- 规范化显式参数与行为条件；
- 形成可在执行前取得 identity 的不可变 Metric plan。

Factory 不执行 View，不枚举实际成员，不检查某个类型是否为空，也不根据实际 payload 取消或
改写公式。执行器解析实际集合后，按公式已经声明的行为处理空集和未定义结果。

必需变量未绑定属于 Definition / type error；已经合法绑定但实际成员为空属于正常 Data condition；
数据存在但数学公式不成立则属于公式声明的 undefined / not-applicable result。三者不能用一个
模糊 `null` 合并。

##### **5. MetricResult 保存比默认 summary 更丰富的完整证据**

MetricFormula 必须明确自己的评价主体总体，并对其中每个主体给出：

- 数值；
- 分类或 partition membership；
- 明确的零值；
- 或带原因的 undefined / not-applicable disposition。

评价主体不能无声消失。结构参照 GraphView 中不属于评价主体的成员不必逐个获得同类输出，但
必须通过总体、分母、合法搜索空间或图结构计算承担明确角色。

MetricResult 可以保存或引用主体级值、完整 member sets、partitions 与必要统计坐标。
Summary、table、plot、sample 和 report 都是 MetricResult 的薄 projection，不能成为第二套事实
来源，也不能为了默认展示而裁剪基底结果。

连通分量是当前直接例子：bound GraphView 中每个 entity 必须属于且只属于一个分量，孤立 entity
形成单成员分量。每个分量的 entity count、占完整 entity universe 的比例、最大分量覆盖和孤立
比例都由同一完整 partition 投影得到；MetricResult 不能只保存最大的几个分量。

##### **6. MetricFormula 与 Component Policy 共享 Action / mechanics 分层**

Data-changing 一侧：

```text
Component
  = Action / Policy
  + 对 mechanical evidence 的解释责任
  + 对 Capability / executor 的调用
  -> 解释具体 record / entity / relation 的命运
  -> data result + AuditFacts
```

Read-only graph statistics 一侧：

```text
MetricFormula
  = computation policy + result explanation
  -> 调用 mechanical GraphOperator / backend / executor
  -> 决定怎样计算完整图总体与匿名局部集合
  -> MetricResult
```

两侧都由不可变语义 Action 决定“如何计算”，机械后端不拥有领域解释，但解释责任的组织方式
不同。Component 的 mechanical Capability / executor 只返回执行结果或证据；owning Component
还必须结合 Action / Policy 解释具体对象的命运，才能产生 Data World Derivation 与 AuditFact。
这里的 policy、解释责任和 execution orchestration 共同构成 Component 的完整语义，不要求它们
分别成为三个独立 class。

MetricFormula 则已经通过评价主体、输入总体、数学运算以及 empty / zero / undefined /
not-applicable 规则内在决定 MetricResult 的含义。就这一意义而言，Formula 自身同时承担
computation policy 与 result explanation，不需要再由另一个 Component 或独立 explainer 解释一次。
GraphOperator、backend 和 executor 只机械实现公式；后续 summary / projection 只能读取并重组
既有证据，不能重新定义公式语义。

因此，MetricFormula 只读，不改变数据世界，也不 author data-change facts。若 Component 消费
MetricResult 并据此改变主干，Component 只负责解释该结果对自身 data-changing policy 意味着
什么；MetricFormula 对其统计结果的原生解释并不因此转移给 Component。

##### **7. Audit 使用 AuditQuery，不再与 GraphView 共享领域对象名**

`AuditQuery` 是当前查询 AuditLedger、AuditFact、run metadata 与 provenance 的只读领域入口。
它可以围绕具体 record / entity / relation identity 追问命运，因此可以使用 identity-aware
SubjectSelector。Audit facts 不要求形成端点闭合图，也不产生 Query Scope Transition。

Metric-facing GraphView、局部集合 query 和 factory 则保持 identity-neutral：不能根据任何
具体主体身份定义统计总体。若科研问题从指定身份集合开始，必须先在 Metric 系统
之外解析并产生匿名集合 producer；Metric 只依赖该 producer。

AuditQuery 与 GraphView 可以共享 Selector 编译、布尔表达式、query compiler、backend filter /
join、分页和 projection mechanics。共享机械能力不表示它们属于同一个领域 `View` 对象。

##### **8. Data World Derivation 与 Scope Transition 保持具体事实和抽象总体分层**

Data World Derivation 由 owning Component / Pipeline 根据具体科研对象、证据、属性和完整 Action
形成、改变或派生数据内容，例如 record eligibility、canonical relation resolution 或
augmentation facts。

Scope Transition 不重新裁决这些 facts 是否成立。它在已经成立的 canonical members 上，根据
来源、类型、统计结构、实验角色或其他抽象研究规则，描述一个完整图总体怎样保持或收紧。其
结果仍需由精确 member set、selector、mask、delta 或等价证据支持，不能只比较数量；但其语义
属于 experiment population selection，而不是 biology-aware record fate。

判断边界看 terminal effect：当前动作是在形成 / 改变具体数据内容，还是只在选择哪些既有有效
facts 进入当前实验总体。不能仅凭它读取了 source、type、sequence、structure 或 graph metric
中的哪一种字段判断。

#### **不变量 (Invariants)**

1. GraphView 是端点闭合的完整图统计总体；普通主体集合、target set、标量和 Audit facts 不冒充
   GraphView。
2. MetricFormula 是只读统计 Computation 的语义 Action；GraphOperator、backend 和 executor 只
   拥有机械计算。
3. Formula 与 factory 都不能根据具体 canonical / record / backend identity 选择或特化主体。
4. Formula 隐式读取完整 GraphView universe；额外变量只表示由独立 producer 提供的匿名局部
   统计集合。
5. Selector 不进入 MetricFormula；factory 不执行 Data 或根据 Result 改写 plan。
6. 每个评价主体必须获得值、分类、membership、零值或带原因的未定义 / 不适用结果。
7. MetricResult 是丰富证据层；summary、table、plot 和 report 是薄 projection。
8. AuditQuery 与 GraphView 共享 query mechanics，但不共享领域对象、合法问题或 identity policy。

#### **拒绝的路径 (Rejected Alternatives)**

- **让公式通过 Selector 选择 type、source 或具体 identity：** 把统计总体选择和数学计算混在
  同一个 Action 中，使公式失去抽象性，也允许具体主体特例污染 Metric identity。
- **让 factory 查看实际成员或空集后决定是否生成公式：** identity 将依赖执行后的 Result，
  破坏 lazy computation、确定性和执行前寻址。
- **为全图计算重复声明 EntitySet / RelationSet / Subgraph 变量：** 把公式天然拥有的完整 View
  universe 错误建模为可选局部输入，也会让 PPI、base / augmented 等 Data 差异反向复制公式。
- **只保存默认 summary 或最大分量：** 未呈现主体会从证据层消失，用户无法重新投影或下钻。
- **继续把 AuditFact query 与闭合 GraphView 统一命名为 View：** 掩盖 biology-aware record
  identity query 与 graph-aware statistical population 的对象和合法问题差异。

#### **后果 (Consequences)**

**正面影响：**

- 同一抽象公式可以在不同 graph worlds、LayerModes、scopes 和后端上重放；
- MetricComputation identity 只依赖已声明 Data、公式 Action、参数和行为条件，不依赖实际
  payload 或 Result；
- 每个 MetricResult 都能支持完整主体覆盖、灵活 summary 与身份下钻；
- AuditQuery 与 GraphView 的 awareness 边界清楚，同时继续复用查询机械能力。

**负面影响/权衡：**

- 现有把 target sets、普通集合和 Audit 查询统称 View 的文档与未来 API 需要迁移；
- metric-facing query 必须限制 identity selection，指定实体问题需要先产生匿名集合 producer；
- 公式、局部集合 producer、factory wiring 与机械 GraphOperator 的最终 API 仍需单独设计。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 合法、可复现的 graph / task statistical Metric 必须在公式或 factory 内识别具体主体 identity
  才能表达，而无法通过上游匿名集合 producer 表达；
- 某类 Metric 的完整统计总体无法用端点闭合 GraphView 加匿名局部集合表示；
- 独立局部集合 producer 无法在不把 Result 或实际成员引入 identity 的情况下支持必要公式绑定；
- AuditFact 查询稳定需要 graph closure、LayerMode 与 Scope Transition，`AuditQuery` 边界因而
  无法继续成立。

#### **明确延后 (Deferred)**

- `MetricFormula`、MetricDefinition、factory、匿名集合 query 和 GraphOperator 的最终 class、
  field、DSL 与 Python API；
- canonical / record / backend identity 的最终术语与命名；
- EntitySet、RelationSet、Subgraph、partition、subject-value 等类型的最终类型系统；
- MetricResult、evidence reference、分页、缓存、下钻和 storage schema；
- GraphOperator catalog、SQL / hybrid / pure-function execution routing 与 backend protocol；
- train / validation / test target sets、negative samples 和其他命名集合的最终对象名；
- 连通分量的有向性、具体公式、阈值、preset 与展示方式。

#### **关联文档**

- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
- `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/design_principles.md`
- `docs/glossary.md`
- `docs/notes/design/graph_diagnostics.md`
- `docs/notes/design/metric_execution.md`
