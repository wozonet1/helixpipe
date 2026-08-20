### **ADR-020: 确立 Computation 身份、依赖 Hub 与复现边界**

**状态：** 部分由 ADR-029 与 ADR-032 取代
（Partially superseded by ADR-029 and ADR-032）

**仍然有效：** Computation / Hub 是逻辑依赖节点，Result 不形成第二套身份，Parallel 与
Sequential 关系必须区分，Hub 不执行也不产生 Result，Pipeline 是数据处理侧根 checkpoint。

**已不再有效：** `SequentialComputationHub` 的根语义必须是 data-changing mainline，以及该 Hub
只能用于 Pipeline 内主干动作的回答。

**当前规则：** 见
[ADR-029](029-metric-pack-and-domain-scoped-computation-composition.md)；Sequential Hub 当前表示一个
根级组合边界内部的有序因果依赖，Pipeline 与 DiagnosticPack 分别约束其 Component 与 Metric
children，“主干”只是 Pipeline 中的领域解释。

**后续局部取代：** [ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)
保留本文 Computation identity、Result 分离、Hub 无 Result、Pipeline checkpoint 与复用颗粒度；
取代 GraphViewComputation 的 Action 只能是 GraphViewDefinition，以及 Hub 承载完整只读推导顺序
的回答。当前图值表达式只有在需要正式依赖、复用或恢复时才提升为 GraphViewComputation，完整
作者推导由类型化实验表达树保存。

**日期：** 2026-07-17

**Awareness basis：**

- Governing: computation-aware
- Recorded as: decision-time reasoning

**对更早 ADR 的修订关系：** 本文部分取代 ADR-012 中 Step / Pipeline 的稳定结果与复现身份，
ADR-015 中独立于 Computation DAG 的 artifact / manifest 身份，以及 ADR-018 中
GraphViewDefinition / FoldPlan 的绑定和依赖方向。

#### **背景 (Context)**

HelixPipe 已经分别确定 Component / Step / Pipeline、研究子图冻结、统一只读 View、Metric、
FoldPlan、checkpoint 和结果查询边界。但如果没有一份横切 ADR 正式拥有它们共同依赖的身份规则，
不同文档会对同一个问题给出不同答案：

- 下游究竟引用 Computation、Hub、Result 还是 Artifact；
- View definition 是可复用规则，还是已经绑定具体研究图的数据对象；
- 并行组合与时序主干是否具有相同身份语义；
- checkpoint、manifest 和 payload checksum 是否形成第二套科研身份；
- 哪些复用可以在执行前跳过计算，哪些只能在执行后节省存储。

这些差异会直接产生不同 ComputationID、失效范围和依赖 DAG，不能只留在临时 working notes。

#### **决策 (Decision)**

##### **1. 逻辑依赖节点只有 Computation 与 ComputationHub 两类**

`Computation` 表示已经绑定数据对象、完整语义动作和所有行为条件的可执行确定性计算。
`ComputationHub` 表示不执行、不物化数据、只压缩并传递依赖关系的结构节点。

概念上，下游逻辑依赖只能引用：

```text
DependencyNodeID = ComputationID | ComputationHubID
```

这是一条语义约束，不要求第一版立即实现名为 `DependencyNodeID` 的公共 class。

- `ComputationID` 标识可执行动作实例。
- `ComputationHubID` 标识非执行的依赖结构。
- `FoldPlanID` 是领域化的 `ParallelComputationHubID`，不是第三种独立身份体系。
- Hub 不是 Computation，因此没有 ResultBundle、checkpoint 或执行状态。

“下游只依赖 ComputationID”的旧表述应精确化为：“下游只依赖 producer ComputationID 或 thin
ComputationHubID，不依赖 Result、Artifact、storage path 或展示坐标。”

##### **2. Computation 身份采用统一依赖分解**

每个确定性 Computation 在执行前由以下部分完整确定：

```text
Computation
  = Data
  + Action / Policy
  + thin Context / ComputationHub
  + behavior-affecting conditions
```

- `Data` 引用外部内容根或直接产生本次被读取数据世界的 producer Computation。
- `Action / Policy` 是完整语义动作；policy computation 与 mechanical execution 可以在代码上
  分离，但共同属于同一动作身份。
- `Context` 是当前动作所在主干的 thin SequentialComputationHub，不是临时 DataFrame、Step path
  或 worker 顺序。
- seed、规则版本、近似算法、随机数实现和会改变可观察结果的库版本进入 behavior conditions。

不同 policy 即使偶然产生相同 payload，仍是不同 Computation。后端可以共享物理内容，但不能
据此合并科研身份、Audit 或 provenance。

##### **3. 外部数据只在可信入口建立内容根，派生对象采用逻辑寻址**

没有 HelixPipe producer 的 `SourceSnapshot` 按实际交付内容建立根身份。SourceSnapshot 之后的
Component、Pipeline、View、Metric 和 Hub 只散列直接依赖 ID、规范语义和必要行为条件，不为建立
身份重复扫描或物化派生大数据。

这是 lazy logical hashing（延迟逻辑寻址）：框架依赖精确执行和确定性契约传播身份。payload
checksum 只用于完整性、隐藏非确定性检测和可选物理去重；同一 ComputationID 得到不同 payload
属于错误，不是需要再分配新科研身份的正常情况。

##### **4. Parallel Hub 与 Sequential Hub 保留不同关系语义**

- `ParallelComputationHub` 使用稳定 keyed mapping 组织互不依赖、合并兼容的 children。成员展示
  顺序不进入身份；key 与 child ID 进入身份。
- `SequentialComputationHub` 记录有因果顺序的主干 Data World Derivations。顺序进入身份；
  下游可以只引用最新 hub，再沿 DAG 查询完整 ancestry。Hub 只记录这些派生关系，不执行
  Component / Pipeline Action，也不自行产生数据世界。

相互冲突或互相读取的动作不能放入同一个 Parallel Hub。它们必须成为前后 Sequential Hub 中的
动作，或合并成一个拥有完整冲突策略的 Component。

Hub 只依赖 children；child 不反向依赖外层 Hub、FoldPlan 或 Pipeline。seed/config 必须先成为
child 自身的稳定输入，不能由整体 plan 临时注入，从而避免循环依赖。

##### **5. Definition 保存规则，Computation 绑定具体数据世界**

`GraphViewDefinition` 是可复用的只读 Action definition。它保存有类型的查询规则、所需主体类型、
Registry / Ontology / expression semantics 版本和对查询全集的要求，但不绑定某个具体
FrozenResearchGraph、fold 或 backend payload。

具体 `GraphViewComputation` 绑定：

```text
GraphViewComputation
  = Data: graph-producing producer ComputationID
  + Action: GraphViewDefinition
  + Context: current SequentialComputationHubID
  + semantic config
  + behavior-affecting conditions
```

上式中的 `Action = GraphViewDefinition` 已经表达 Definition；后面的加法项表示其余显式语义和
行为条件，不应再把 producer 与 Hub 写成二选一。producer 精确指出“读取哪一个图产物”，Hub
精确指出“这个读取动作处于哪一条已成立的时序主干”。即使 producer 可以从 Hub ancestry 中
追溯到，两者仍是不同类型的直接依赖槽位；身份只散列两个 thin ID，不展开或重复散列 Hub
内部 children 和数据 payload，因此不会重复读取或重复 hash 数据。

因此，取反和覆盖分母在执行时拥有由 Data producer 确定的具体全集；Definition 仍可跨兼容数据
世界复用。Metric 同样只依赖已经绑定明确输入的 QueryView Computation，不自行猜测全集。

##### **6. Result、Artifact、manifest 与 checkpoint 不形成第二套逻辑依赖身份**

```text
ComputationID -> ResultRecord / ResultBundle
```

Result 是执行后的单向绑定。它可以保存命名读取面、backend handles、payload bindings、Audit、
provenance、manifest、checkpoint 和 checksum。Artifact 是 Result 中可持久化或可导出的物理结果面。

这些对象可以有局部 key、storage reference、schema version 和 checksum，但没有供下游引用的第二套
科研依赖 ID。Result 可以缺失、重建、移动后端或与另一个逻辑结果共享物理内容，而不改变
Computation DAG。

完整逻辑 checkpoint 不等于物理全量复制。base checkpoint、mask、delta、manifest 和共享存储只要
能够确定性恢复完整产物，就可以共同实现 PipelineResult。

##### **7. Step 被规范化，Pipeline 才是完整复现边界**

Step 是可递归嵌套的编排结构，没有稳定 ResultBundle 或独立复现身份。PipelineDefinition 在建立
身份前把 Step nesting 规范化为 Component / ComputationHub DAG；不改变真实依赖的 Step 重命名、
重新分组或嵌套调整不改变 Component / Pipeline identity。

Pipeline 是根级组合 Computation，产生一个语义自洽、可被下游独立消费的主要 artifact，并具有
完整逻辑 checkpoint。下游 Pipeline 引用上游 PipelineComputationID，不展开其内部 Step / Component
DAG；内部 ancestry、Audit、policy 和 SourceSnapshot 仍由 ComputationRecord 查询。

PipelineComputation 已由规范化后的内部 DAG 决定，不额外散列一个重复的 final semantic
composition。最终数据世界属于 PipelineResult，不是 Pipeline 的另一个输入。

##### **8. 复用边界必须与可跳过的计算块一致**

只有能在执行前根据已声明依赖计算 identity、并整体跳过执行的复用单位，才能真正减少计算。
因此 Component / Pipeline result bundle 是有效复用块；单条 AuditFact 必须先执行才能比较，按
fact 内容复用主要只能节省存储，还会丢失 component input 与因果位置。

未来 delta run 可以复用相同前缀并重跑变化后缀，但必须与完整重放语义等价。base run 只是执行
提示和比较坐标，不进入新 ComputationID；更细粒度增量只由具有显式 delta contract 的 Component
提供。

#### **不变量 (Invariants)**

1. Result、Artifact、manifest、checkpoint 和 storage path 不成为下游逻辑依赖节点。
2. Hub 不执行、不产生 Result，Computation 不反向依赖拥有或组织它的外层对象。
3. 同一 ComputationID 的可观察结果必须确定；不同结果表示实现错误或遗漏了行为条件。
4. Definition 与具体 Data binding 分离；具体全集由 bound Computation 确定。
5. 后端物化、SQL 下推、缓存和存储布局变化不改变科研身份，除非它们改变可观察语义。

#### **拒绝的路径 (Rejected Alternatives)**

- **让下游依赖 ResultRef / ArtifactID：** Result 可以删除、重建或迁移，依赖它会把科研身份绑定
  到执行和存储状态，并形成第二套身份。
- **为每个派生图重新做 content hash：** 重复扫描大数据，破坏 lazy execution；相同 payload 也
  不能证明 policy、Audit 和 provenance 相同。
- **让 Plan / Pipeline 向 child 注入 seed 或 context：** 形成 parent-child 循环，child 无法独立
  成立和复用。
- **把 Parallel 与 Sequential 关系压成无类型列表：** 偶然顺序会污染身份，冲突动作也无法判断
  应并行、串行还是合并。
- **把 Hub 伪装成可执行 Computation：** Hub 没有 Action、Result 或 checkpoint；强行统一会模糊
  “依赖结构”和“执行动作”的边界。

#### **后果 (Consequences)**

**正面影响：**

- 身份、失效、复用、checkpoint 和 provenance 使用同一 DAG 推导。
- View、Metric、Component、Pipeline 和 FoldPlan 可以共享一套依赖原则而不抹平职责。
- 后端能够自由采用 lazy query、共享存储和等价物化，而不改变科研实验身份。

**负面影响/权衡：**

- 实现必须清楚区分 ComputationID、ComputationHubID、局部 Key 和 payload checksum。
- 所有会改变结果的 seed、规则版本和实现条件都必须进入身份，遗漏会被视为确定性错误。
- 第一版需要保存可查询的 ComputationRecord / HubRecord，不能只保存不可逆 hash 字符串。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 某类正式依赖既不是可执行 Computation，也不能表达为 Parallel / Sequential Hub；
- 某个后端无法在不引入 Result-level 依赖身份的情况下实现必要的跨运行恢复；
- 真实增量算法能够证明比 Component 边界更细的复用与完整重放严格等价，并带来显著计算收益。

仅仅更换数据库、图计算库、缓存格式或 UI 不构成重审理由。

#### **关联文档**

- `docs/adr/012-component-step-pipeline-boundaries.md`
- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
- `docs/adr/022-frozen-research-graph-augmentation-branches.md`
- `docs/architecture/design_principles.md`
- `docs/glossary.md`
- `docs/architecture/decision_map.md`
