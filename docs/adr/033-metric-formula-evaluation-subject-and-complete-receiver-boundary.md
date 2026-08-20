### **ADR-033: 确立 MetricFormula 评价主体选择与完整 receiver 边界**

**状态：** 已接受；由 ADR-034 补充（Accepted; amended by ADR-034）

**后续补充：**
[ADR-034](034-result-rooted-replay-and-partition-mapped-formula-application.md) 保留完整 receiver、
Formula-local 评价主体选择、Factory 静态展开和 author-visible promotion 不必要；新增
result-rooted nearest-graph replay，以及不使用 wrapper Formula 或动态 Factory 的
`Partition -> for each group -> Formula` application-level 组合。

**决策形成日期：** 2026-08-04

**正式记录日期：** 2026-08-04

**Awareness basis：**

- Semantic authority:
  - graph-aware 主导完整 GraphView receiver、评价主体、关系统计口径、连通划分与度数 evidence 的
    数学含义；
  - author-aware 主导 Formula 作者最少声明什么、application 可以绑定什么，以及 Factory 怎样提供
    不增加 Formula 层级的批量便利；
  - computation-aware 主导 Formula application identity、内部表达式、Computation 提升、Graph Anchor
    与 exact replay。
- Supporting: experiment-aware 决定为什么选择某个具体关系类别、GraphView 与比较坐标，但不把具体
  PPI、DTI、protein、drug、LayerMode、fold 或 Pack 位置写进通用 Formula。
- Recorded as: decision-time reasoning；本 ADR 精确修订 graph-aware 数学表达、author-aware 绑定和
  computation-aware 重放的交界，各 awareness 仍对自己的原生问题保留主导权。

**修订关系：**

- 部分取代 ADR-024 与 ADR-028 中“任何 type / category / source 选择都必须在 Formula 外部完成”
  的回答；仍保留 Formula 不绑定具体 Data、GraphView identity、ontology 角色或具体主体 identity，
  不接受外部 EntitySet / RelationSet producer 作为自由输入。
- 部分修订 ADR-032 第 6 节：仍保留唯一形式 GraphView receiver、图根植表达式、Formula 不调用
  Formula、不消费上游 MetricResult、GraphScopeDefinition 先准备图范围，以及 Result Algebra / Graph
  Anchor 边界；新增受限的 Formula-local 评价主体选择，并区分它与缩小图算法可读总体。
- 应用 ADR-031 的 Factory 边界：Factory 只静态枚举多个合法 application，展开后消失；它不是包裹
  `for each` 的外层 Formula、Metric 或 Computation。

#### **背景 (Context)**

ADR-032 已经确定 MetricFormula 声明唯一形式 GraphView receiver，MetricComputation application
绑定实际 input GraphView；类别、来源、关系层、端点角色和阈值等范围选择先由
GraphScopeDefinition 或其他 graph-valued preparation expression 形成输入 View。该边界成功阻止
Formula 隐藏图范围变化，但把“选择图算法可以读取什么”与“在完整图中选择哪些主体获得结果”写成
了同一种外部选择。

度数切片暴露了两种不同的科研问题：

1. 只使用 PPI 关系计算蛋白质的 PPI 度数；
2. 先找出参与 PPI 的实体，再对这些实体计算完整输入图上的总度数，其中可以包括 DTI 等其他合法
   关系。

第一项缩小了图算法的 relation universe，必须先形成 PPI-only input GraphView。第二项没有缩小
图算法的可读总体；PPI 只定义哪些实体是评价主体，度数仍读取完整 receiver。若强迫第二项也在
Formula 外部产生 EntitySet，调用者需要重复一段本应由 Metric 的数学定义拥有的 selector
mechanics，并且 Formula 的主体语义会被拆到外部 binding。反过来，若允许 Formula 任意解释
ontology、按任意属性过滤边或重写 receiver，又会重新隐藏 scope、LayerMode 和 graph-world 差异。

连通切片同时表明，第一版 Formula 语言不应因为可能存在局部选择就要求每个 Formula 声明额外
统计域。完整连通划分的评价域由 operator 契约唯一决定；分组数量、最大组、比例与排序都只是对
完整 Partition evidence 的标准读取。

因此需要精确回答：Formula 能否接受外部 attribute value，哪些选择可以留在 Formula 内部，何时
必须先形成新的 GraphView，如何形成稳定 Formula / MetricComputation identity，以及 Result 如何
在不预存额外图值分支的情况下精确下钻。

#### **决策 (Decision)**

##### **1. “使用完整图”指 receiver 是完整计算 universe**

MetricFormula 继续声明且仅声明一个形式 GraphView receiver。实际 application 将它绑定到一个
已经准备好的 GraphViewComputation。该 GraphView 的完整 entity universe、relation universe、
方向、endpoint closure、Envelope 与 scope 共同定义 Formula 本次可以读取的计算 universe。

“Formula 必须使用完整图”不表示每个 operator 都必须机械访问每个 entity 和 relation；它表示
Formula 不能在内部把 receiver 偷换为一个更窄、却没有图值身份和范围谱系的图总体。某个 operator
可以只评价部分主体，也可以只使用与其数学定义相关的结构，但它不能把原本应由上游 View 表达的
relation exclusion 隐藏成局部过滤。

判断边界只问一个问题：

```text
这项条件是否改变后续图结构 operator 合法读取的 entity / relation universe？

是  -> 先由 GraphScopeDefinition 或其他 graph-valued preparation expression 形成 input GraphView
否  -> 它可以是 Formula 内部对评价主体或其他数学局部的推导
```

因此，“只计算 PPI 边的度数”必须绑定 PPI-only immediate input View；Formula 不能先从完整 receiver
取 PPI relations，再把它们包装或猜成一个局部图。若一个显式 application 只需要这一个 View，
并不要求语义上经过 Factory。

##### **2. Formula 可以受限地声明 graph-formal attribute axis**

Formula 可以预先声明一个固定的 `graph-formal attribute axis`（图形式属性轴），并让 application
绑定该轴允许的一个有类型、不透明值。Formula 只知道该值属于声明的图形式属性域，不知道它在
某次实验中叫 PPI、DTI 或其他 ontology 名称，也不解释其生物学意义。

该能力只允许用于从完整 receiver 推导：

- 评价主体集合；
- Formula 数学定义需要的其他非图值局部；
- operator 契约能够唯一检查和传播的 typed value。

它不允许：

- 动态选择要读取的 GraphView、Envelope、LayerMode、fold 或 Pack root；
- 缩小后续 graph operator 的 relation universe；
- 接受外部 EntitySet、RelationSet、Mapping、Partition 或 MetricResult producer 作为自由输入；
- 读取具体 canonical identity，或按具体 identity 编写分支；
- 把 ontology-aware SubjectSelector、任意 query language 或 backend predicate 直接嵌入 Formula；
- 让 Formula 调用另一个 Formula。

第一版只固定这项语义边界，不固定 axis 的声明语法、名称、registry、ontology resolution 或
Selector 编译接口。未来可以在 RegisteredFormula 注册或编译时，根据 ontology 与受支持的
Selector 语言把作者声明解析为规范 graph-formal axis；该机制不得改变本 ADR 的不透明值和完整
receiver 约束。

##### **3. Formula-local selection 选择评价主体，不产生隐式局部 GraphView**

Formula-local selection 的结果是 EntitySet、RelationSet 或其他 typed value，只说明后续哪一组
主体获得结果或参与局部数学推导。它不自动成为 GraphView，也不授权作者从 set payload 反向构造
图值。

Graph-rooted operator 始终保留原 receiver 的图语境。若底层图算法只接受 node / edge arrays，
adapter 可以机械提取、调用后端并把结果对齐回 canonical identity space；这种实现细节不要求在
作者语言中拆掉图语境，也不产生新的 GraphViewExpression。

若一个正式后续计算确实需要更窄图值，该 graph-valued expression 必须在运行前显式存在于冻结
表达树，并在需要独立依赖、复用、恢复或反复读取时提升为 GraphViewComputation。不得用
`EntitySet + RelationSet -> GraphView` 的作者可见反向重构补救 Formula 设计。

##### **4. 连通切片只证明 operator-derived 评价域**

用语言无关的概念记号，最小连通 Formula 可以表达为：

```text
connectivity partition of (GraphView, traversal)
  -> ConnectivityPartition over Entities(GraphView)
```

本切片只固定三项根边界：评价域由 operator 契约唯一推导为 input GraphView 的完整 entity
universe；Formula 不需要额外 selector、局部 GraphView 或独立 domain 声明；完整
ConnectivityPartition 是主要 evidence，计数、比例和排序属于 Result Algebra / Projection 读取。

`ConnectivityPartition` / `ConnectivityGroup` 的公共术语与完整连通科研契约分别由
[glossary](../glossary.md) 和
[`graph_diagnostics.md`](../notes/design/graph_diagnostics.md) 维护。具体 operator 名称、表面
DSL / API 与执行 lowering 不由本节决定；Computation 提升继续遵守 ADR-032 与 ADR-034。

##### **5. 度数切片证明评价主体选择不等于收窄 receiver**

设 `G` 为完整形式 receiver，`r` 为 application 绑定到 Formula 固定 relation-category axis 的不透明
合法值。Formula 的数学语义是：

```text
S_r(G) = { v in V(G)
         | exists e in E(G): category(e) = r and v is an endpoint of e }

D_r(G) = { v -> degree_G(v) | v in S_r(G) }
```

这里 `r` 只选择评价主体 `S_r(G)`；`degree_G` 仍在完整 `G` 上计算，计入 `G` 中与主体相连的所有
合法 relations。它与以下计算不是同一个 Formula expression：

```text
先形成 G_r = 只含 relation category r 的 GraphView
再对 G_r 运行通用 degree Formula
```

即使两个结果在某次数据上偶然相同，它们的规范表达式、统计含义和 Formula identity 也不同。
前者回答“参与 r 的对象在完整研究图中总共连接多少”，后者回答“对象通过 r 连接多少”。

本切片只固定上述统计语义差异，以及这项差异必须进入规范 Formula expression 与 identity。完整
receiver 度数的科研口径由
[`graph_diagnostics.md`](../notes/design/graph_diagnostics.md) 维护；in-degree、out-degree、权重、
multi-edge、self-loop、表面 operator 分解、lowering 与 source mapping 继续留到 Formula catalog
和接口设计。

##### **6. 评价主体总体由返回契约明确，不要求通用独立 domain 语言**

每个 Formula 必须使自己的评价主体总体可唯一确定，并满足总体性，但不要求所有 Formula 额外
声明一个通用 statistical-domain expression：

- ConnectivityPartition 的评价域由 operator 契约唯一推导为 `Entities(G)`；
- participant-conditioned degree 的评价域由 `S_r(G)` 明确推导；
- Mapping 只覆盖 `S_r(G)`，未进入该集合的实体在评价域外，不是零值、missing 或未处置主体；
- `S_r(G)` 中每个 entity 必须恰好获得一个 degree value。

若 `r` 属于冻结 allowed-content contract，但本次 `G` 中没有该类 relation，结果是合法空 Mapping；
若 `r` 不属于该 application 允许的冻结 contract，则是编译或 binding error，而不是运行后空结果。

对于“参与 r 的主体自然属于某种 endpoint type”的推断，Formula 不从值名或 payload 猜测。该约束
来自注册 / ontology 对 graph-formal axis 的合法 endpoint contract。若一种 relation 可以连接多种
端点，“全部 participants”与“其中某 endpoint kind 的 participants”是不同 Formula 语义或不同
上游 scope，不能由呈现层补猜。

##### **7. 一个 application 仍只形成一个 MetricComputation**

Connectivity 与 participant-conditioned degree 的 Formula-local EntitySet、Mapping 和 operator
调用都保留在节点内部规范表达式中，没有独立 ComputationID。每个正式 Formula application 形成
一个 MetricComputation，并直接依赖其 immediate input GraphViewComputation。

只有足够大且确实需要独立依赖、复用、恢复、重放起点或反复读取的 graph-valued expression 才
提升为 GraphViewComputation。Formula-local subject selection 不因可查询、可缓存或需要下钻而
自动提升，也不成为 Pack evidence Hub child。

MetricComputation identity 至少区分：

- input GraphViewComputation；
- normalized Formula expression；
- traversal、`r` 与其他会改变行为的规范参数；
- thin Context、dependencies 与其他行为条件。

FormulaDescription 必须说明 `r` 选择的是评价主体，而不是 degree 的关系计数范围。说明文字不进入
计算 identity，但不能与规范 Formula 语义矛盾。

##### **8. MetricResult、Result Algebra 与 exact replay 保留完整证据**

Connectivity MetricResult 保存或引用完整 ConnectivityPartition；participant-conditioned degree
MetricResult 保存或引用完整 Mapping，并保留评价主体证据、bound `r`、有序返回位置、input
GraphView ancestry 与 Graph Anchor。具体字段与物化方式延后。

Result Algebra 可以对既有 Mapping 做 count、排序、min、max、mean、median、quantile 与 top-k 等
已经注册的标准读取；是否把 Gini、HHI 或其他连接集中计算归入标准代数还是独立 Metric，需要随
真实科研语义另行判断，本 ADR 不预判。

从 ConnectivityGroup 下钻时，引擎沿 Graph Anchor 定位 Formula application、完整 input
GraphView、traversal 和 partition expression，从最近 checkpoint 前向重放，重新得到该 group 的
members 与当时图语境。作者不预存每个 group 的额外 GraphView branch，也不从 Partition payload
猜 induced subgraph。

从 participant-conditioned degree 的某个 entity 下钻时，引擎重放 `S_r(G)` 与 `degree_G`，并展示
该 entity 在完整 `G` 中被计数的 incident relations；其中可以同时包含 category `r` 与非 `r`
relations。这是该 Formula 统计意义的直接证据，不是范围泄漏。

##### **9. 多值重复应用属于 Factory，不建立 thin wrapper Formula**

若作者希望同一 participant-conditioned Formula 对冻结 contract 中多个合法 `r` 值分别运行，
Factory 可以在运行前静态展开为多个独立 applications：

```text
Factory foreach legal r
  -> Formula application at r1
  -> Formula application at r2
  -> ...
```

展开后只保留各规范 application、Typed Expression Tree 与相应 MetricComputations；不存在一个只做
`for each`、收集和转发的外层 MetricFormula、MetricResult 或 Computation。若跨多个 `r` 的关系本身
是一项不可拆分、具有独立科研含义的数学运算，则作者应直接声明那项 Formula，而不是让 Formula
调用 Formula。

#### **明确拒绝的方案 (Rejected Alternatives)**

##### **1. 所有 attribute selection 都强制在 Formula 外产生集合 producer**

这会把 Metric 自己定义的评价主体语义拆到调用者，并让每次 application 重复显式 select。只有
改变 graph operator 可读 universe 的选择必须在 Formula 外形成 GraphView；评价主体选择可以在
上述受限边界内由 Formula 拥有。

##### **2. Formula 内任意使用 ontology-aware Selector 或关系过滤**

这会让 Formula 知道具体 ontology，并允许它隐藏 scope、relation-layer 或 denominator 变化。
Formula 只接受固定 graph-formal axis 的 typed opaque value，且不得用它缩小 receiver relation
universe。

##### **3. 作者从 EntitySet / RelationSet 反向构造 GraphView**

集合 payload 不携带足够的方向、关系层、endpoint closure、Envelope 与表达谱系语义。图值必须由
冻结 graph-valued expression 和 producer ancestry 产生或重放。

##### **4. 为每个局部值引入通用 `EntitySet@G` 坐标类型或独立统计域声明**

Graph-rooted expression 与 Graph Anchor 已经保存图语境；operator / return contract 可以唯一推导
评价域时，再引入一套作者可见 domain type system 只会重复表达。未来若真实指标出现无法唯一
确定评价域的情况，再针对该缺口设计最小能力。

##### **5. 用外层 Formula 包装多个同 Formula applications**

仅做调用、循环、收集或转发的 Formula 是 thin 中间层，既不增加独立数学含义，也会制造无必要的
Metric identity。静态枚举属于 Factory；标准结果读取属于 Result Algebra / Projection。

#### **后果 (Consequences)**

- Formula 与 GraphScopeDefinition 的边界由“是否改变图算法可读 universe”决定，不再由“是否出现
  attribute value”粗略决定。
- Formula 作者可以把真正属于公式的评价主体定义留在公式内，application 只绑定具有明确数学
  意义、已经类型化和规范化的不透明值。
- PPI-only degree 与 PPI-participant full-graph degree 被架构强制区分为不同统计语义，避免同名
  指标悄悄改变关系口径。
- 连通 Formula 验证了 `GraphView -> Partition` 的最小语言；关系参与主体度数验证了
  `GraphView + opaque axis value -> local EntitySet -> Mapping`，两者都不需要额外 Computation。
- Factory / preset 仍然延后具体语言，但它们的 foreach 责任不再需要用 wrapper Formula 补洞。
- Result 下钻继续依赖冻结表达式与 Graph Anchor，不要求为每个 group 或 subject 预存图值分支。

#### **仍然延后 (Deferred)**

- Python 受限表达式、独立声明文档或其他具体 Formula surface；
- graph-formal axis、参数、局部变量、operator、ordered return 与 source mapping 的具体语法；
- ontology / registry 怎样验证 allowed values、endpoint contract 并编译 selector；
- `participants`、relation selection、endpoint extraction、degree 与 connectivity operator 的最终
  catalog、签名和 lowering；
- Formula IR、类型系统、错误对象、capability discovery 与 backend protocol；
- MetricResult、Graph Anchor、evidence reference、缓存、物化和 replay schema；
- Gini、HHI、weighted / directed / multi-edge / self-loop degree 等后续指标的归属；
- GraphScopeDefinition、Factory、preset、去重、命名与展开的具体 authoring API；
- DerivedGraph 与产生新 entity / relation identity 的图变换。

#### **重新审视条件 (Revisit Triggers)**

出现以下任一真实需求时，重新审视本边界：

- 一个不可拆分 Metric 必须同时读取两个独立 GraphView receivers；
- 评价主体无法由 receiver、固定 graph-formal axis 与规范参数唯一推导；
- 真实科研公式必须让 attribute condition 改变图算法可读 relation universe，却无法自然表达为
  上游 GraphView；
- 开放动态 ontology 无法在运行前冻结 allowed values，因而必须根据 present payload 改写计划；
- 一个 Formula-local value 确实需要成为跨 Metric 的独立 Data dependency，而现有
  GraphViewComputation / MetricComputation 提升规则无法表达；
- Result Algebra 无法承载常用读取，但把它提升为独立 Metric 又会丢失必要科研语义。
