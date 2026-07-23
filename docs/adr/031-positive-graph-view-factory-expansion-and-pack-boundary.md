### **ADR-031: 确立 GraphWorldEnvelope、正向 GraphView 与 Factory 规范展开边界**

**状态：** 部分由 ADR-032 取代（Partially superseded by ADR-032）

**后续局部取代：**
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 保留
GraphWorldEnvelope、正向范围选择、allowed / present content、Factory 展开后消失以及 Pack 唯一
root View；将 GraphViewDefinition 当前术语取代为 GraphScopeDefinition，并明确 Factory 根据
冻结 allowed-content hierarchy 在运行前静态展开。GraphViewComputation 也可以由需要正式依赖或
恢复的其他 graph-valued expression 提升形成。

**决策形成日期：** 2026-07-23

**正式记录日期：** 2026-07-23

**Awareness basis：**

- Semantic authority:
  - graph-aware 主导 GraphViewDefinition 怎样描述可见图总体，以及 allowed / present content 的
    形式含义；
  - author-aware 主导 Factory / preset 作为便利编写入口以及 FormulaDescription 与自定义呈现；
  - computation-aware 主导规范展开、GraphView / Metric / Pack identity、Hub dependency 与重放。
- Supporting: experiment-aware 决定为什么枚举这些图条件、哪些警告或结果对当前实验有意义，
  以及 Comparison 中哪些 Metrics 应被并列；它不反向进入通用 Factory 或 Formula。
- Recorded as: decision-time reasoning；本 ADR 收敛 GraphView、Factory、Pack、Metric 与 Hub 的
  cross-awareness 边界，各 awareness 只保留自己的原生主导权。

**修订关系：**

- 部分取代 ADR-027 中“先建立 ligand-context / DTI-only committed scopes，再在各 branch 内嵌套
  LayerModes”的不对称架构解释；2×2 正交实验轴、唯一 PhysicalGraph、共同核心 DTI population、
  augmentation 上游计算与配对 Policy 继续有效。
- 补充 ADR-023：LayerMode 的 relation-layer permission 语义继续有效，但它现在是
  GraphWorldEnvelope 的 relation-layer axis；View Scope Transition 只在相同 Envelope 条件内成立。
- 补充 ADR-024：GraphViewDefinition 当前以正向选择规则描述完整可见图总体；Factory 不再只被
  理解为固定输入的类型连接器，但仍不能根据执行后 payload 改写 Formula 或让 present content
  隐式改变 Pack 拓扑。
- 部分取代 ADR-028 中“Factory 直接选择 Formula、接收明确 producers 并形成一次 binding”的
  偏窄回答；Formula、RegisteredFormula、`universe`、显式变量与纯 binding 边界继续有效。
- 补充 ADR-029：Pack 编写层可以使用多个 Factories，具体 DiagnosticPackComputation 先绑定唯一
  root GraphViewComputation，规范 Pack 保存该 root View 与展开后的 Metric / Hub DAG；
  MetricComputation 只直接依赖 bound GraphViewComputation。
- 补充 ADR-030：Pack 内 evidence 由 MetricComputationID 与 Formula 有序返回位置定位；Factory
  来源、枚举路径和呈现位置都不是 Pack metric coordinate 或自动 Comparison pairing 依据。
- 应用 ADR-026 的 preset 原则：Factory 是参数化宏展开器，必须展开为框架规范语义后才能记录、
  执行、复用与比较，不建立第二套身份或依赖系统。

#### **背景 (Context)**

ADR-023 与 ADR-027 已经建立 LayerMode、ligand-context / DTI-only、base / augmented 与 2×2 sibling
graph worlds。ADR-027 当时已经固定两个正交实验轴，却没有命名它们共同拥有的“最大可见图”层，
仍以 ligand-context committed scope 在先、LayerMode 嵌套其后的不对称方式表达。结果是同一个
View 的上界条件被拆成 scope 与 layer 两种架构位置，View-to-View Scope Transition 也容易跨越
不同实验条件误用。

ADR-024、ADR-028 与 ADR-029 已经分开 GraphView 总体、MetricFormula、bound MetricComputation
和 DiagnosticPack，但 Factory 仍只被描述为连接已经明确 producers 的 binding convenience。
进入 PPI-only、DTI-only、ligand-context、LayerMode 与同一 Formula 的批量复用后，真实需求更接近：
先由具体 root GraphView 固定本次 diagnostics 的 Envelope 与最大 View scope，再从该 root View
允许出现的实体 / 关系种类出发，按作者声明的枚举策略形成多个 bound Metrics。

若把这项能力放进 Hub，dependency ancestry 会被错误当成当前内容语义。Hub 能说明一个计算依赖
谁，却不能证明某种 relation 在当前 View 中仍然存在；历史上出现过 PPI producer，也不保证后续
scope、LayerMode 或 View 仍然保留 PPI。若 Factory 反而读取实际 payload 决定 Pack children，Pack
拓扑和 identity 又会依赖执行后结果，并让“允许但实际为空”与“根本没有声明检查”无法区分。

GraphViewDefinition 若只被理解为从隐式全集不断删除对象，也无法自然表达用户真正编写的图世界：
DTI View 正向声明 drug、protein 与 DTI；ligand-context View 在共同根图上增加 ligand 与相应关系；
augmented 条件先由上游形成 augmentation facts，再由 LayerMode 允许、由 View 选择。未被 View
选择的有效 facts 仍存在于底层数据世界，只是不属于当前可见总体。

讨论中还出现了三个不必要的扩张。第一，把 Factory 枚举路径提升为 Pack 内稳定 Metric 位置，
导致不同 Factories 产生同一 Metric 时需要处理“位置冲突”，并让呈现结构污染计算身份。第二，
把 root View 的上游 graph producer 直接摊进 MetricComputation，使 Metric 越过自己的 immediate
Data producer。第三，让 Pack 或 Factory 从 graph producer 枚举 sibling Envelopes，使一次 Pack
计算跨越多个最大图世界。当前需要把 graph-world binding、便利编写、规范计算、依赖记录和呈现
解释重新分层。

#### **决策 (Decision)**

##### **1. GraphWorldEnvelope 统一表示具体 View 的最大可读图世界**

`GraphWorldEnvelope`（图世界包络）表示一个 graph-world branch 在既定实验条件下允许具体 Views
读取的最大 entity / relation universe。它位于已经成立的 graph artifacts 与具体
GraphViewDefinition 之间：

```text
underlying graph artifacts
  -> GraphWorldEnvelope
       = population condition
       + relation-layer condition
  -> GraphViewDefinition
  -> bound GraphView
```

当前 ligand-context 实验中，Envelope 至少联合两个正交轴：

```text
population axis
  = DTI-only | ligand-context

relation-layer axis
  = base | base + selected augmentation layers
```

由此得到 DTI-only/base、DTI-only/augmented、ligand-context/base 与
ligand-context/augmented 四个 sibling Envelopes。Population axis 决定最大可读 canonical entities
与 base relations；relation-layer axis 决定在相同 frozen membership 上最大允许读取哪些已经由
上游计算的 augmentation relation layers。二者机制不同、科研解释正交，但处于同一个 View 上界
层级。

Envelope 不重新裁决 fact 是否成立，也不计算 augmentation。Ligand / DTI membership 必须有共同
PhysicalGraph、精确成员与端点闭合 evidence；augmentation relations 必须由上游 Data World
Derivation 计算并稳定保存，且不能引入相应 FrozenResearchGraph membership 之外的新端点。Envelope
只把这些已经成立的内容按声明条件组织为 sibling 最大视野范围。

底层可以把 Envelope 规范化为作用于上游 graph artifacts 的正向 selector contract / selector set，
但 selector 是实现这项上界契约的机制，不是 Envelope 的根语义。它只回答哪些 facts 最多允许被
后续 Views 读取，并必须对 preserving / narrowing 保持封闭：一个已经符合 Envelope 的 View 进一步
收紧成员后，仍然位于同一 Envelope 内。端点闭合等 GraphView 不变量仍需保持，但不需要因为每次
收紧而重新建立 population 或 relation-layer 条件。

因此，Envelope contract 不能混入“结果中必须实际存在某种 relation”“必须覆盖某类 entity”或
其他不随收紧保持成立的要求。第一次 View 满足这类要求，不代表后续 narrowing View 仍然满足；
它们属于具体 GraphView / Metric 的适用性、warning 或 diagnostics，而不是最大可读上界。Envelope
也不是由第一个 View 验证后才成立；它先作为 bound graph-world condition 存在，第一个 View 只是
在其中选择并提供可观察结果。

Scope Transition 只比较共享同一规范 GraphWorldEnvelope 的 Views。第一个 bound View 可以相对于
Envelope baseline 判断 preserving / narrowing；后续 View 只有在真正消费同 Envelope 的前序 View
时，才形成 View-to-View Scope Transition，并自然继承相同 Envelope binding。此时只需确认
Envelope identity 未改变、transition 没有扩大成员且 View 不变量继续成立；不必把整个 Envelope
selector contract 当成新的 View 选择重新执行。切换 population axis 或 relation-layer axis 会
建立 sibling Envelope，不是同一 lineage 上的 widening / narrowing；跨 Envelope 差异通过明确
实验坐标与 Pack Comparison 解释。

GraphWorldEnvelope 是当前根语义术语，不预先固定它是否拥有独立 Definition、Computation、Result
或 ID。其 authoring、binding 与 storage 形式延后；当前只要求所有会改变最大可读 universe 的轴
进入 bound GraphView / Pack 的规范计算条件，并可由 ancestry 与 evidence 恢复。

##### **2. GraphViewDefinition 在 Envelope 内正向描述实际图总体**

GraphViewDefinition 是 mode-independent、identity-neutral 的正向图描述语言。它声明哪些实体和
关系满足当前可见总体，而不是以“从一个默认全集删除什么”为根语义：

```text
GraphViewDefinition
  = positive entity selection clauses
  + positive relation selection clauses
  + endpoint closure
```

每条 clause 可以组合类型、端点角色、来源、分数阈值和其他允许的结构条件；多条正向 clauses
可以形成 union。没有被任何 clause 纳入的有效主体仍保留在上游数据世界，但不进入当前 View。
便利语法可以表达交、并或在封闭 ontology 上展开“除 X 外”的写法，规范结果仍必须回到确定的
正向可见总体。第一版只保证结构规范化，不证明任意布尔公式的数学等价。

选中的 relation 自动把两个端点纳入最终 entity universe，以保证 endpoint closure；显式 entity
clauses 还负责纳入没有任何选中 relation 的孤立实体。若 relation clause 隐式带入作者没有显式
列出的端点种类，框架可以产生 graph-aware 说明或警告，但不能静默丢弃已经被正向选中的关系。
若作者希望关系只连接某些实体种类，应把端点条件写进 relation clause。

Definition 只在 bound GraphWorldEnvelope 中选择已经成立且本次允许读取的 facts。它不能创造
不存在的 augmentation edge，也不能越过 Envelope 重新引入其他 population 或 relation layers。
同一个 mode-independent Definition 可以绑定不同 Envelopes：例如它正向选择相关 relation kinds，
在 base Envelope 中只能读到 base facts，在 augmented Envelope 中则可以读到 base 与已经允许的
augmentation facts。Envelope 提供最大权限，不保证 Definition 一定使用其中全部内容。

作者可以通过“基础 Definition + 新 clauses”复用声明，但 Definition 继承本身不建立 Computation
dependency。若两个 Definitions 绑定同一个 Envelope baseline，它们可以形成 sibling
GraphViewComputations；只有后一个 View 真正消费前一个 View Result 时才建立 dependency，并且
结果只能 preserving 或 narrowing。需要 ligand-context 或 augmentation 等更大最大视野时，应
切换到对应 sibling Envelope，而不是沿已经 narrowing 的 View lineage 增加 clauses 重新扩大。

##### **3. Envelope、View 与 present content 分别承担三层内容解释**

框架区分：

```text
Envelope allowed universe
  = normalized graph-world axes
  + underlying graph contract
  + ontology / registry contract

View allowed content
  = Envelope allowed universe
  + normalized GraphViewDefinition

present content
  = GraphViewComputation 执行后实际存在的实体 / 关系种类与成员证据
```

Envelope allowed universe 回答“在这组 population / layer 条件下最多可以看见什么”；View allowed
content 回答“Definition 在该上界内声明可能选择什么”。具体 Pack 绑定 root GraphView 后，Factory
只读取该 root View 的 allowed-content contract，用于同 Envelope 派生 View 的确定性枚举、静态
兼容检查和 Pack 计划规范化。Present content 回答“这次实际看见了什么”，属于 GraphViewResult
的内在读取能力，可以支持 warning、empty / zero / undefined / not-applicable 处置和后续
projection；它不建立新的 Computation 或 Hub identity。

Allowed 但实际为空不自动表示 Metric 不适用。PPI-only View 有 protein entities 而没有 PPI edges
时，连通 Metric 仍可能产生“全部孤立”的重要证据。是否执行、返回零 / 空 / 未定义，继续由合法
View、Formula 的 empty semantics 与显式适用性规则共同决定。若某个 Metric 明确声明必须使用
当前 Envelope 不提供的 population / layer，则属于 binding incompatibility 或明确不适用，不能
伪装成正常的零关系结果。普通 mode-independent relation selector 只读取当前 Envelope 允许的
facts，不因 base Envelope 中没有 augmentation layer 而自动产生警告。

第一版 Factory 不以 present kinds 改变 Pack children。只有未来出现无法由封闭 ontology /
registry 预先表达的开放动态类别，且真实需求必须逐个 observed category 生成 Metric，才重新讨论
result-aware staged expansion。

##### **4. Factory 是展开后消失的 authoring 语法糖**

Factory 的可复用核心表示一种枚举策略，而不是某个 Formula、View、Computation 或 Result：

```text
Pack authoring
  = explicit Metric declarations
  + zero or more Factory conveniences

Factory expansion
  -> zero or more normalized MetricComputations

canonical DiagnosticPack
  = root GraphViewComputationID
  + normalized Metric / ComputationHub DAG
```

具体 Pack 在调用 Factory 时提供已经绑定的 root GraphView allowed-content contract、本次希望应用
的 RegisteredFormulas、变量准备规则、枚举参数与其他已经声明的 authoring 条件。Factory 可以在
该 root View 内形成 relation-specific 或其他 preserving / narrowing 的派生 View bindings，并生成
相应 MetricComputations；同一个枚举策略可以被不同 Packs 用于不同 Formula 集合。Factory 不得
切换 population 或 relation-layer condition，不得回到 root View 的上游 graph producer 重新绑定
sibling Envelope。若科研条件需要另一个 Envelope，应把同一 Pack 声明重新绑定到对应 sibling root
GraphView，形成另一个 DiagnosticPackComputation，再由 ComparisonProjection 并列。

Factory 的规范输出单元只有 MetricComputations；它们需要的同 Envelope
GraphViewComputations 由 Pack expansion environment 生成或复用，并作为 Metric Data dependencies
进入 ancestry，不成为另一类 Factory 输出。若某个名称同时被用于实验 population 与普通关系
投影，以 root Envelope 是否改变为判定边界：改变最大读取上界时必须使用 sibling root View；仅在
既有上界内选择实际成员时才是 Pack 内 derived View。

Factory 不执行 Formula，不把实际 members 当作隐藏控制流，不读取其他 Factory 已经生成的结果，
也不拥有 Metric 间因果顺序。多个 Factories 与显式 Metric 声明的输出统一按
MetricComputationID 合并；相同计算只保留一个规范 Metric node，不同计算正常并存。真实 Metric
dependencies 由展开后的 ComputationIDs 显式表达，再由 Pack normalizer 建立 Hub；Factory 的调用
顺序不取得因果语义。

Factory 名称、调用顺序、枚举路径和便利参数表面形式不进入 Pack 或 Metric identity。必须保存
展开后的规范 GraphView / Metric / Hub 语义，不能只保存 Factory 调用并在未来用可能已经变化的
实现重新展开。Factory 名称、版本或来源可以作为非行为性的 authoring provenance 保留；两个
不同 Factories 若展开为同一规范结构，具有相同计算语义。

因此，“Pack 拥有零个、一个或多个 Factory”只描述编写阶段。规范 Pack 不再拥有 Factory，只
拥有展开后的 MetricComputations 与真实依赖。

##### **5. Pack 绑定唯一 root View，MetricComputation 只直接依赖 bound View**

可复用 DiagnosticPack 声明描述 Metrics、Factories 与内部依赖；每个具体
DiagnosticPackComputation 必须先绑定唯一 root GraphViewComputation。该 root View 已经固定本次
diagnostics 的 GraphWorldEnvelope、最大实际 View scope 与 allowed-content contract。Pack 内显式
Metrics、Factories 和派生 GraphViewComputations 都只能消费 root View 或沿其依赖 lineage 做
preserving / narrowing，不能重新绑定 sibling Envelope。

Pack 的规范 Hub children 仍然只包含 MetricComputations 或同域 nested Hubs；root / derived
GraphViewComputations 作为 Pack 或 Metric 的 Data dependencies，不混入 Pack Hub children。具体
Pack identity 必须包含 root GraphViewComputationID，因此 Envelope 与上游 graph ancestry 可恢复，
但不把传递的 graph producer 摊平成 Pack 的另一个直接根输入。同一 Pack 声明绑定不同 sibling
root Views 会形成不同 DiagnosticPackComputations，而不是一个 Pack 内的多个 Envelope branches。

MetricComputation 的直接语义条件是：

```text
MetricComputation
  = universe -> GraphViewComputationID
  + explicit variables -> producer ComputationIDs / upstream MetricComputationIDs
  + normalized MetricFormula Action
  + normalized parameters
  + thin Metric Context / dependencies
  + behavior-affecting conditions
```

MetricComputation 不直接知道 Pack root View 的上游 graph producer、Factory 来源、兄弟 Views 或
Pack 中其他无关 Metrics。
完整 ancestry 仍可通过 `MetricComputation -> GraphViewComputation -> upstream graph producer`
恢复，但不能把传递依赖摊平为 Metric 的直接知识。相同 GraphViewComputation 可以被多个 Metrics
或 Packs 自动复用。

##### **6. Hub 记录真实依赖，不推导图内容或保存 Factory 历史**

Sequential / Parallel ComputationHub 的 ADR-020 / ADR-029 根语义保持不变。Hub 只记录规范 Pack
内部 Metrics 的因果顺序或独立 keyed grouping，用于 identity、复用、失效与 ancestry 压缩。

Hub 不根据 producer 历史推导 allowed / present kinds，不保存 GraphViewDefinition 的 authoring
继承，不把 Factory 调用顺序升级为 Metric dependency，也不负责产生 graph-aware warning。
Root View allowed content 由它已经绑定的 Envelope、Definition 与 ontology contract 推导；present
content 由 GraphViewResult 报告；Factory 只在该 contract 内展开声明；Pack normalizer 最后根据
真实 Metric dependencies 建立 Hub。

##### **7. Factory 不产生 Pack Metric 位置，呈现与 Comparison 只面对规范 Metrics**

Pack 内 evidence 最低限度由 `MetricComputationID + Formula ordered return position` 唯一定位。
这里的 return position 属于 Formula 的有序返回签名，不是 Factory 生成的展示坐标。

Factory 不安排章节、显示顺序、应用别名或跨 Pack 对应关系。Projection 结合 FormulaDescription、
实际 GraphView / producer bindings、实验说明与用户注入的 presentation metadata 渲染同一
MetricResult；同一个 Metric 可以被不同 projections 多次呈现，而不复制 Pack membership 或建立
第二个 Metric identity。

ComparisonProjection 也不读取 Factory 来源。只有当两侧同 Formula、同参数的候选关系唯一时，
才能自动并列；同一 Formula 在任一 Pack 中多次绑定不同 Views 造成歧义时，不按 Factory 路径、
生成顺序或显示名称猜测。需要时由 experiment-aware Comparison / presentation 声明具体左右
MetricComputation 对应；当前仍不产生 Delta 或联合主体 evidence。

##### **8. Graph-aware warnings 不改变责任边界**

Envelope binding、正向 View 与 Factory expansion 可以产生可定位的 graph-aware diagnostics，例如
relation clause 隐式带入端点种类、Metric 明确要求当前 Envelope 不提供的 population / layer、
allowed kind 实际为空、底层存在但本 View 未选择的内容，或 Factory 声明无法满足 Formula 的结构
输入要求。

这些不是 biology-aware record fate，不写成 AuditFact；也不由 Hub 解释。普通 warning evidence
不进入 Computation identity。若作者声明“某类 warning 导致失败”等 strictness policy，并因此
改变是否执行或可观察结果，该 policy 属于行为条件并进入相应 Computation identity。具体 warning
对象、严重度、保存和呈现 API 延后。

#### **不变量 (Invariants)**

1. GraphWorldEnvelope 联合 population 与 relation-layer 条件，表示具体 View 的最大可读
   entity / relation universe；不同 Envelope 条件是 sibling graph worlds，不是同一 View lineage
   上的 Scope Transition。
2. GraphViewDefinition 在 bound Envelope 内正向描述完整可见 entity / relation universe，并保持
   endpoint closure；它不创造 data facts，也不能越过 Envelope。未选择的有效 facts 不因此变成
   无效事实。
3. Scope Transition 只在共享同一规范 Envelope 的实际 View dependency 中表达 preserving 或
   narrowing；切换 population 或 relation-layer 条件必须回到相应 sibling Envelope。
4. Envelope contract 只包含对 preserving / narrowing 封闭的最大读取上界；实际内容存在、覆盖
   或数量要求属于 View / Metric applicability 与 diagnostics，不从第一个 View 隐式继承。
5. 具体 Pack 先绑定唯一 root GraphView；该 View 的 Envelope identity 与 allowed-content contract
   决定第一版 Factory 的稳定候选空间，present content 不默认改变 Pack topology。
6. Factory 是展开后消失的 authoring 语法糖，不是 Computation、Hub child、Result owner、Pack
   Metric coordinate、Envelope selector 或 Comparison pairing identity。
7. 规范 Pack 保存 root GraphViewComputationID 与展开后的 Metric / Hub DAG；Factory 名称、顺序和
   路径不进入计算 identity。
8. Pack 内 derived Views 只能沿 root View 的同 Envelope lineage preserving / narrowing；跨
   Envelope 必须形成另一个 root View binding 与 DiagnosticPackComputation。
9. MetricComputation 只直接依赖 bound GraphViewComputation 与其他显式 producers，不认识其上游
   graph producer 或 Factory。
10. Hub 只记录真实 Metric dependencies，不从 ancestry 推导当前图内容。
11. Projection 与 Comparison 只读取规范 Metric evidence；呈现组织不反向进入 Factory、Metric 或
   Pack 计算身份。

#### **拒绝的路径 (Rejected Alternatives)**

- **把 population scope 放在外层、再在每个 branch 内嵌套 LayerMode：** 两个共同决定最大可读
  graph world 的正交轴被放到不同架构层级，容易把 mode 切换误解为同一 scope lineage 内变化。
- **把跨 GraphWorldEnvelope 的差异解释为 Scope Transition：** population 或 relation-layer
  条件变化会改变 View 的最大读取上界，不是同一上界内实际成员的 preserving / narrowing。
- **把“必须实际存在或覆盖什么”写进 Envelope contract：** 这类条件可能在后续 narrowing 后失效，
  无法让同 Envelope Scope lineage 自然继承上界契约。
- **把 GraphViewDefinition 根语义建模为从隐式全集不断删除：** 无法自然解释 union、孤立实体、
  ligand-context sibling View 与“底层存在但当前不可见”的有效 facts。
- **选中 relation 后静默删除未被 entity clause 显式列出的端点：** 会让正向 relation 声明失真，
  并把 endpoint closure 变成隐藏的数据丢弃。
- **通过 Hub ancestry 推导当前内容种类：** provenance 只能说明来源，不能证明后续 scope、layer
  和 View 之后仍然存在什么。
- **按 present kinds 动态增删第一版 Pack children：** 让 identity 依赖执行后结果，并掩盖
  allowed-but-absent 与未声明检查的区别。
- **让 Pack 或 Factory 从 graph producer 枚举多个 Envelope conditions：** 会使一次 Pack 计算跨越
  多个最大图世界，并让 Factory 越过已经绑定的 root View 重做 experiment graph-world 编排。
- **把 Factory 保存为运行时 DAG composer 或独立 Computation：** 会建立第二套依赖、身份和执行
  语言，违背 preset 必须展开到规范语义的原则。
- **只保存 Factory 调用，不保存规范展开结果：** Factory 实现变化会使同一历史声明无法可靠
  重放，也无法检查当时真实执行了哪些 Metrics。
- **让 Factory 产生 Pack 内语义位置或 Comparison 对应：** 把呈现与实验配对责任塞进枚举器，
  并使不同 authoring 路径无谓改变 Pack identity。
- **让 MetricComputation 直接引用 root View 的上游 graph producer：** 越过 immediate GraphView
  producer 的封装，重复记录传递依赖，并让 Metric 了解 Pack orchestration。
- **让普通 warning 进入 Hub 或 AuditFact：** 混淆 computation dependency、graph-aware contract
  evidence 与 biology-aware record fate。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- population、relation-layer 或其他最大可见条件无法作为一个 GraphWorldEnvelope 的正交轴表达，
  或实验需要在同一 Envelope lineage 中合法恢复先前不可见的 facts；
- 合法 GraphView 无法由正向 entity / relation clauses、endpoint closure 与显式 layer permission
  表达，必须把数据依赖顺序或任意否定作为 View 的根语义；
- 真实 Factory 必须根据无法预先声明的开放运行时类别改变 Pack topology，并且稳定
  allowed-content contract 无法表达同一需求；
- Factory 来源或枚举路径本身持续构成不可由展开后 Metrics 与 presentation metadata 表达的科研
  比较语义；
- 一个不可拆分的 diagnostics checkpoint 必须让内部 Metrics 同时消费多个 sibling Envelopes，且
  无法表达为同一 Pack 声明的多个 root View bindings 加 ComparisonProjection；
- Metric 必须直接理解 Pack root View 的上游 graph producer 或 sibling Envelopes 才能定义有效
  统计，而无法通过 bound GraphViewComputation 与显式 producers 表达；
- Hub 无法仅凭规范 Metric dependencies 支持 Pack identity、复用、失效或下钻，必须读取图内容
  才能成立。

#### **明确延后 (Deferred)**

- GraphWorldEnvelope 的最终 Definition / Computation / ID 归属、authoring、binding、schema、存储与
  API；
- GraphViewDefinition 正向 selector clauses、bool 组合、阈值与 endpoint warning 的最终 DSL、
  class、field 和 API；
- allowed / present content inventory 的最终 schema、存储、缓存与 backend 查询协议；
- Factory / preset 的具体注册、调用、展开错误和 authoring provenance API；
- Pack、GraphView、Metric、Hub 规范计划的具体 class、field、serialization 与执行 facade；
- warning 对象、严重度、strictness、Result binding 与 projection 形式；
- presentation metadata 注入、自动名称、报告布局和显式 Comparison pairing API；
- observed-only 动态 Factory、完整布尔等价证明与 Formula composition。

#### **关联文档**

- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/adr/026-author-aware-public-language-and-extension-boundary.md`
- `docs/adr/028-metric-formula-registration-and-runtime-binding.md`
- `docs/adr/029-metric-pack-and-domain-scoped-computation-composition.md`
- `docs/adr/030-pack-projection-and-comparison-boundary.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
- `docs/current_focus.md`
- `docs/notes/design/metric_execution.md`
