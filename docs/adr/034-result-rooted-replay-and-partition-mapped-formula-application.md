### **ADR-034: 确立 Result-rooted replay、Partition-mapped Formula application 与动态 Result axis 边界**

**状态：** 已接受（Accepted）

**决策形成日期：** 2026-08-04

**正式记录日期：** 2026-08-04

**Awareness basis：**

- Semantic authority:
  - computation-aware 主导 Result coordinate 怎样沿冻结表达树与 Computation ancestry 恢复最近图
    上下文，以及 mapped application 怎样取得静态 identity、dependency 和 replay 边界；
  - author-aware 主导怎样复用一个已有 Formula 处理运行后才出现的 Partition groups，而不要求作者
    编写 wrapper Formula、显式 promotion 或动态 Pack children；
  - graph-aware 主导 evidence subject、GraphView context 与进一步 graph narrowing 怎样保持不同
    语义，以及局部图怎样保留原 graph world、canonical identities 和 endpoint closure。
- Supporting: experiment-aware 决定为什么逐 group 观察、怎样解释这些结果，以及跨 Pack 是否存在
  合法对齐坐标；它不把动态 group identity 或具体研究判断写进通用 Formula。
- Recorded as: decision-time reasoning；本 ADR 精确扩展 application、replay 与 lowering 的
  cross-awareness 边界，各 awareness 仍对自己的原生问题保留主导权。

**修订关系：**

- 补充 ADR-029 的 Metric / Pack / Hub 边界：Pack 内可以有一个静态声明的 partition-mapped
  Metric application；它整体形成一个 Metric computation 和一个动态 keyed MetricResult，实际
  groups 不形成动态 MetricComputations 或 Hub children。
- 补充 ADR-032 的 Result Algebra、Graph Anchor 与 Computation lowering：Formula 仍不调用 Formula
  或把上游 MetricResult 当作普通 receiver；application 层可以把上游 MetricComputation 的有类型
  Partition return coordinate 作为动态评价轴。ResultID 仍不进入 dependency DAG。
- 补充 ADR-033 的 Factory 与 Formula-local selection 边界：Factory 仍只做运行前静态枚举；运行后
  `Partition -> for each group -> Formula` 由 mapped application 承担，不新增只包装循环的 Formula。
- 保留 ADR-031 的冻结 allowed-content contract、Factory 展开后消失、Pack 唯一 root View 和运行后
  present content 不改变 Pack topology。

#### **背景 (Context)**

ADR-032 已经确定所有 MetricResults 都具有 Graph Anchor，可以沿冻结表达树回到准确输入图和内部
表达式；graph-valued expression 只有在成为正式依赖、复用或恢复边界时才提升为
GraphViewComputation。ADR-033 又确定 Formula-local selection 可以选择评价主体，但不能隐式缩小
图算法可读取的 receiver universe。

连通纵向切片随后出现两个相关问题。

第一，用户从 ConnectivityPartition 的一个 group、Mapping 的一个主体或 Scalar 的一个 return
position 下钻时，框架怎样统一恢复其图上下文。若允许每种 Result payload 自行构造 induced graph，
Partition、Set 和 Mapping 会各自发明 relation retention、方向、scope 与 endpoint closure；若把
每次交互下钻都预先提升为 GraphViewComputation，又会让尚未发生的查询污染计算身份。

第二，运行前不知道一个 ConnectivityPartition 会产生多少 groups，但研究者可能希望对每个实际
group 应用同一个已注册 Formula。Factory 不能读取执行后 payload 决定 Pack children；新增一个只
负责 `for each -> call Formula -> collect` 的外层 Formula 又没有独立数学意义，并违反 Formula 不
调用 Formula 与 thin intermediate 原则。反过来，为每个运行后 group 动态建立 MetricComputation、
GraphViewComputation 或 Hub child，会让 Pack topology、Computation identity 和 checkpoint 边界
依赖尚未执行的 Result。

这里需要同时固定：已知 evidence 的图上下文怎样规范读取、动态 group fan-out 怎样保持静态
Computation topology、per-group 图值何时保持局部，以及 graph-valued expression 何时仍应自动
promotion。

#### **决策 (Decision)**

##### **1. 已知 Result evidence 的规范读取是 nearest-graph replay 加有类型 select**

任意 MetricResult leaf 都通过完整 result coordinate，而不是裸 payload，进入同一条图上下文恢复
路径：

```text
Result leaf coordinate
  -> 沿 Graph Anchor 和冻结表达谱系反向定位
  -> 找到该叶子唯一最近的 graph-valued ancestor
  -> 回到最近可恢复 checkpoint
  -> 沿 Computation DAG 与局部表达式前向重放
  -> 恢复准确 GraphView
  -> 按 leaf evidence condition 选择直接 subjects
  -> 按显式 context condition 选择更多图上下文
```

该规则对 Scalar、EntitySet、RelationSet、Mapping、Partition、Partition group 与其他有类型叶子
一致。叶子类型不负责解释 GraphView；Graph Anchor、producer ancestry 与 expression coordinate
共同决定恢复路径。

这里的 `select` 是已知 evidence 的规范只读查询形式。Formula / GraphOperator 先产生 partition
membership、distance、path、score 或其他 evidence；result-rooted query 再把已经成立的 evidence
coordinate 编译为主体条件。该查询形式不表示原始图算法在数学上退化为普通属性过滤，也不允许
把任意算法隐藏进一个没有类型与行为身份的万能 predicate。

##### **2. Nearest graph replay 只恢复已有图，不自动发明局部 GraphView**

Nearest graph replay 返回表达谱系中已经存在的准确 GraphView。它不根据 leaf payload 推断一个新
图值：

```text
ConnectivityPartition P
  -> nearest graph = 产生 P 的 input GraphView G

P 中的 group g
  -> nearest graph 仍为 G
  -> g 只是 G 上的 evidence coordinate
```

若用户需要 group-local、incident、induced、N-hop、path-witness 或其他上下文，必须在恢复的 G 上
声明相应 context condition。该条件明确哪些 entities 和 relations 被保留，以及怎样保持 endpoint
closure；框架不能从 `members(g)` 自动猜测关系语义。

第一版只在唯一最近 graph-valued ancestor 存在时返回 GraphView。没有 graph ancestor 或存在多个
同样近且无法由 source mapping 唯一判定的 graph ancestors 时，必须给出明确错误或歧义处置，不按
表达顺序、显示名称或 backend 位置猜测。作者也不能任意越过最近节点读取更早、更宽的图；未来若
开放这种能力，必须重新检查 scope widening、Envelope、dependency 与 identity。

Nearest graph replay 和只用于交互的 context query 都不自动建立 ComputationID。它们按既有 Graph
Anchor 临时执行；materialization 和 cache 不改变该语义。

##### **3. Partition-mapped Formula application 是 application 层的固定组合节点**

运行前可以声明一个 `Partition-mapped Formula application`（按 Partition 映射的 Formula 应用）：

```text
source = producer MetricComputationID + typed Partition return coordinate
axis = every group in that Partition
binding expression = group coordinate -> Formula receiver / parameters
body = apply one RegisteredFormula / MetricFormula
```

该节点表达“把同一个 Formula 应用于 Partition 中每个实际 group”，不是一个新的 Formula。它：

- 不让 Formula 调用 Formula；
- 不新增只负责循环、转发与收集的 wrapper Formula；
- 不由 Factory 在运行后展开；
- 不把 group executions 加入 Pack Hub；
- 不要求运行前知道 group keys、数量或 members；
- 不把 renderer、Notebook 或 backend loop 升级为第二套科研语义。

Formula 的数学 identity 保持不变。Mapped application 自己保存 source axis、每组 binding、Formula
与处置规则，使这次动态应用仍然可类型检查、取得 bound identity、重放和解释。

##### **4. Typed Expression Tree 静态保存 binder，运行时只展开 Result axis**

完整类型化表达树在运行前保存一次动态 binder 和一次 body，而不是保存执行后才知道的 children：

```text
Pack root GraphView G
  -> Metric application A
       -> return P: Partition
  -> mapped application B
       source axis = A.P.groups
       binder = g
       local graph binding = replay G + evidence/context select(g)
       body = apply Formula B
```

运行时可以得到零个、一个或多个 `g`。这些 keys 改变 Result 的动态轴和机械执行分片，不改变：

- Typed Expression Tree topology；
- DiagnosticPackComputation identity；
- Pack Hub children；
- bound Computation DAG topology；
- Factory expansion result。

因此该能力不是 ADR-032 所延后的 result-aware staged Pack expansion。它是一个静态 Action 对动态
Data cardinality 的正常执行，类似同一 Formula 对一个运行时集合的全体主体求值。

##### **5. 整个 mapped application 形成一个 Metric computation**

当完整逐-group evidence 能独立回答一个统计问题时，mapped application 整体形成一个 Metric
computation。其规范 identity 至少由以下语义决定：

```text
Mapped Metric computation
  = producer MetricComputationID
  + typed Partition return coordinate
  + normalized group binding / context expression
  + normalized MetricFormula Action
  + normalized parameters
  + thin Context / dependencies
  + behavior-affecting conditions
```

实际 group keys、数量、members、执行顺序、worker 数量、物化位置和 payload checksum 不进入
identity。逻辑 dependency 指向 producer MetricComputationID；Partition return coordinate 是下游
Action 的有类型读取坐标，不是 ResultID 或新的 dependency identity。

这补充而不推翻 `MetricFormula -> MetricComputation -> MetricResult`：普通 MetricComputation 是
一次 Formula application；mapped Metric computation 是同一个 Formula 在一个冻结 typed axis 与
binding expression 上的完整应用。最终是否使用同一 concrete class、IR node 或 executor protocol
延后。

##### **6. Per-group graph expressions 和 executions 保持 mapped Action 内部**

对于每个实际 group `g`，mapped application 可以机械执行：

```text
G = replay nearest graph for g
subjects_g = select evidence members of g
H_g = select explicit graph context from G
value_g = Formula B(receiver = H_g)
```

只要 `H_g` 和 `value_g` 只服务本次 mapped application，它们就是 node-local expressions / execution
shards：

- 没有独立 GraphViewComputationID 或 MetricComputationID；
- 不进入 Pack Hub；
- 不形成独立 checkpoint；
- 不能被后续正式 Computation 单独依赖；
- 可以由 backend 并行、缓存或物化，但这些都是机械 policy。

若一个静态、唯一的 graph-valued expression 跨出当前 Action，成为另一个独立 Metric 的正式
receiver，ADR-032 的 promotion 规则仍然适用。作者不声明 `promote`；编译器根据使用位置自动把它
提升为 GraphViewComputation：

```text
graph expression 只在一个 Action 内使用
  -> local expression

同一 graph expression 成为独立 Metric receiver
  -> promoted GraphViewComputation
```

因此本 ADR 消除 author-visible promotion 的必要性，不取消 Computation lowering 中真正需要的
GraphViewComputation identity。

##### **7. Mapped MetricResult 具有完整动态评价轴**

Mapped application 产生一个 MetricResult。其动态 group axis 恰好覆盖 source Partition 的全部
groups：

```text
every group in source Partition
  -> one Formula ordered result
  -> or Formula-defined undefined / not-applicable disposition
```

空 Partition 产生合法的空 group axis 和空 MetricResult。合法 group 不能因为成员少、局部 View 为空
或 backend 便利而无声消失。公式定义的 empty、zero、undefined 与 not-applicable 可以逐 group
记录；backend crash、数据损坏或未声明的执行失败不能伪装成科研处置。部分执行、重试与 shard
checkpoint policy 延后。

Group display order 或临时编号不是稳定语义。Group result coordinate 必须通过 source producer、
Partition return coordinate、group membership coordinate 与 Graph Anchor 可确定性恢复。具体编码和
跨 run 稳定形式延后；当前 group-local outputs 是一个 mapped MetricResult 内的读取坐标，不是独立
Computation、Result artifact 或 Pack child。

##### **8. Pack、Factory、Projection 与 Comparison 责任保持分离**

Pack evidence Hub 组织 source Metric 与 mapped Metric evidence：

```text
DiagnosticPack evidence Hub
  ├─ Metric A: complete Partition
  └─ Mapped Metric B: Formula B evidence by group
```

运行时 group executions 和 local GraphViews 不进入 Hub。Factory 仍只按冻结 allowed-content contract
与静态参数组合生成 mapped application declarations；它不能枚举实际 groups。

Result Algebra / Projection 可以读取 mapped MetricResult 的 group axis、排序、计数、分页和标准容器
聚合，但不能重新执行 Formula 或发明 group graph context。跨 Pack 的 group membership 与顺序通常
不同，ComparisonProjection 不因双方都是 Partition-mapped results 就自动 group alignment；当前仍
只在明确 comparison coordinate 下并列。

##### **9. 连通 group 纵向切片能够完整 lowering**

作者声明：

```text
P = ConnectivityFormula(G, traversal = weak)

for each group g in P:
  H_g = nearest graph replay
        + select members(g)
        + select relations whose endpoints are both retained
  apply DegreeFormula(receiver = H_g)
```

冻结表达树保存一次 group binder 和一次 body。Bound Computation DAG 是：

```text
GraphViewComputation G
  -> Connectivity MetricComputation A
  -> Partition-mapped Metric computation B
```

每个 `H_g` 不 promotion。Mapped MetricResult 以全部 ConnectivityGroups 为动态评价轴，并为每个
group 保存 DegreeFormula 的有序返回或明确处置。从任一 group result 下钻时，引擎沿 B、A 与 G 的
Graph Anchor 重放 ConnectivityPartition，恢复 group coordinate，再执行 evidence/context select 与
DegreeFormula。整个过程不从 Partition payload 猜图，也不动态修改 Pack topology。

#### **不变量 (Invariants)**

1. Result payload 不产生 GraphView；所有图上下文恢复都沿 Graph Anchor、冻结表达式和 producer
   ancestry 进行。
2. Nearest graph replay 只恢复已有图值；局部图必须有显式 subject 与 relation context semantics。
3. Formula 不调用 Formula，也不把上游 MetricResult 当作普通 receiver；动态复用发生在 application
   层。
4. Factory 只静态展开；运行后 Partition groups 不改变 Pack 或 Computation topology。
5. Mapped application 整体形成一个 Metric computation 和一个 MetricResult；per-group executions
   只是内部表达式 / shards。
6. Dependencies 仍是 producer ComputationIDs；return coordinate 属于 Action，ResultID 不进入 DAG。
7. 作者不声明 promotion；图值跨越正式 Computation 边界时由编译器自动提升。
8. Pack Hub 只组织正式 Metric evidence 或同域 Hubs，不组织动态 groups 或局部 GraphViews。

#### **后果 (Consequences)**

- Result 下钻、group-local 图查询和后续 mapped evaluation 使用同一条 nearest-graph replay 与有类型
  select 机械能力，而不建立每种 payload 各自的图重构规则。
- 同一个 RegisteredFormula 可以对运行时 Partition groups 复用，同时保持 Formula identity、Pack
  topology 和 Computation identity 在执行前确定。
- 动态工作量可以由 backend 并行和缓存，但不会自动制造大量科研 identities 或 Hub children。
- 一个 mapped MetricResult 可以完整表达每个 group 的证据；默认 summary 不需要外层 wrapper
  Formula 或动态 Factory。
- 若未来需要单个 group result 成为正式 downstream dependency，当前坐标模型会明确暴露新的动态
  identity / staged-plan 需求，而不会静默把内部 shard 当成 Computation。

#### **拒绝的替代方案 (Rejected Alternatives)**

- **从 Set / Partition / Mapping payload 自动构造局部 GraphView：** payload 不拥有方向、关系保留、
  endpoint closure、Envelope 或 scope 谱系，无法唯一恢复图语义。
- **把所有图算法重新定义为普通 select：** 已知 evidence 可以成为 selection condition，但产生
  partition、distance、path 或 score 的 Formula / GraphOperator 仍拥有独立数学与行为语义。
- **新增 wrapper Formula 执行 `for each -> Formula -> collect`：** wrapper 没有独立统计意义，只把
  application mechanics 伪装成新的 Formula，并违反 Formula 不调用 Formula。
- **让 Factory 根据运行后 Partition 动态展开：** Pack topology 和 identity 会依赖 Result payload，
  并把 Factory 从静态 authoring 糖变成 staged executor。
- **为每个 group 动态建立 MetricComputation、GraphViewComputation 或 Hub child：** 运行前无法冻结
  children identity；机械 fan-out 会污染科研 dependency 与 checkpoint 边界。
- **要求作者显式声明 promotion：** promotion 由正式依赖、复用、恢复与 receiver 使用位置唯一决定，
  暴露手工指令会让相同语义获得不同 Computation topology。
- **默认允许选择任意更早 graph ancestor：** 可能越过 narrowing View、Envelope 与已声明 scope，
  并隐藏新的依赖或 widening 语义。

#### **明确延后 (Deferred)**

- nearest-graph replay、evidence select、context select 与 mapped application 的具体名称和表面语法；
- expression IR、source mapping、return coordinate、group coordinate 与错误对象的具体表示；
- 普通 MetricComputation 与 mapped Metric computation 是否使用同一个 concrete class；
- SQL、图数据库、内存后端、执行路由、shard scheduling、缓存、物化、重试和部分 checkpoint；
- per-group 独立 ComputationID、正式 downstream dependency、跨 Pack reuse 与动态 staged plan；
- 多个同样近 graph ancestors、显式选择更早 ancestor 与多图 Result 的接口；
- 跨 Pack group alignment、可计算 Delta 与稳定跨 run group identity；
- 是否把更广的 read-only retrieval 编译到统一 query algebra，以及具体 Selector / context operator
  catalog。

#### **重访条件 (Revisit Criteria)**

只有出现以下真实需求时才重访当前边界：

- 单个运行时 group result 必须被另一个正式 Computation 单独依赖、恢复或跨 Pack 复用；
- Pack 必须根据开放、运行后才知道的类别或 groups 生成新的公共 Metric children；
- 一个 Result leaf 合法依赖多个无法唯一选择的 graph-valued ancestors；
- 最近 GraphView 无法提供科研问题所需上下文，而访问更早 ancestor 又不能通过显式 graph-valued
  dependency 表达；
- 一个 mapped application 的完整逐-group evidence 不再构成独立有效 Metric，必须拆分公共身份。

#### **总结 (Summary)**

HelixPipe 对任意 Result leaf 使用 Graph Anchor 恢复唯一最近 GraphView，再以 evidence-indexed
select 和显式 context select 查询直接证据与图上下文；它不从 payload 发明局部图，也不把原始图
算法抹平成普通过滤。

运行后 `Partition -> for each group -> Formula` 由运行前冻结的 partition-mapped application 表达。
该 application 整体形成一个 Metric computation 和一个动态 keyed MetricResult；per-group 图值与
执行只是内部表达式 / shards，不产生动态 Computations 或 Hub children。作者不声明 promotion；
只有静态 graph-valued expression 真正跨越 Action 边界成为正式 receiver 时，编译器才自动提升
GraphViewComputation。
