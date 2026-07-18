# HelixPipe Awareness Model

> 本文件是当前架构的 living document（持续维护的当前文档）。它记录 HelixPipe 用来推导主要
> 架构边界的 awareness（认识层 / 显式关注维度），而不是新增 pipeline stage、class hierarchy
> 或运行时 API。具体 ADR 的历史决定和后续修订关系仍由 `docs/adr/` 保存。

## 1. Awareness 是架构决定的起点

对 HelixPipe 的重要架构问题，不能只记录最终对象和接口。首先应回答：

1. 当前由哪一种 awareness 主导？
2. 这种 awareness 原生关注什么对象？
3. 用户在这一层合理地想知道或控制什么？
4. 哪一种 evidence、query 或 action 能原生回答这个问题？
5. 是否需要让其他 awareness，尤其 biology-aware 的具体对象和解释显式浮现？
6. 这项语义如何绑定为可重放 Computation？

因此，awareness 不是为既有决定补上的解释标签，而是生成决定的方法。并非每个局部字段、
函数或存储细节都需要单独映射到 awareness；但会改变科研对象、实验可见世界、解释责任、
依赖身份或复现边界的设计，应能从本模型重新推导。

## 2. 领域 awareness 的关系与生命周期主导

### 2.1 Biology-aware 保护事实成立性

`biology-aware` 关注具体 source record、entity、relation、身份、来源和领域有效性。它回答：

- 这条输入记录描述的对象是什么？
- 身份是否能够规范化和路由？
- 证据与来源是否足以成为 canonical fact？
- 一条实际进入编译过程的 record 为什么没有沿默认路径进入 canonical graph，或为什么被实质改变？

这里保护的是 **事实成立性（factual validity）**：在当前输入证据、身份规则、领域语义和
编译 policy 下，一条具体 record / entity / relation 是否有资格作为 canonical fact 成立。
它不声称框架能够判断终极的生物学真理，而是要求进入图的事实具有明确身份、来源、证据和
可解释的领域有效性。

这一层的原生对象是可定位的具体 record，而不是抽象图中所有理论上可能存在的节点对。
Canonical identity、record-level Audit 和 source provenance 都建立在这一 awareness 上。

Biology-aware 与 experiment-aware 不构成包含关系。整个 HelixPipe 最终服务科研实验，不表示
所有数据正确性问题都是 experiment-aware 的子问题。Biology-aware 为后续所有实验提供共同事实
基底；experiment-aware 可以要求编译结果保留足够 provenance、label 或比较所需信息，但不能借
实验便利重新定义一条 source record 是否作为 biological fact 成立。

### 2.2 Experiment-aware 保护实验有效性

这里的 `experiment-aware` 采用较窄含义：它保护 **实验有效性（experimental validity）**，
关注实验设计能否公平、严谨、可比较、可复现地支持预定科研主张，而不负责判断底层 biological
fact 是否正确。它包括：

- task、label、target 和 evaluation scope；
- fold / split、cold-start、negative sampling 和 leakage policy；
- model-visible data、feature visibility 和 exporter contract；
- 不同实验条件是否共享正确的比较 population 与坐标。
- 当前选择的研究对象与对比方式究竟能够支持哪一种结论。

例如，“在增强信息充分的研究子图中验证配体信息是否有增益”，与“证明现实数据的一般信息
充分度下平均存在足够增益”是不同实验目的。Experiment-aware 要求研究子图选择、对比 population
和最终表述与前者或后者一致，但它不据此改变 source record 的事实成立性。

HelixPipe 不是为了构造一张脱离科研问题的“普遍最健康图”。它保存实验条件和可查询证据，
但不替研究者作出最终科研判断。

### 2.3 Graph-aware 持续提供图条件证据

`graph-aware` 在科研目的上几乎完全服务于 experiment-aware：图结构本身是实验条件的一部分，
连通覆盖、
碎片化、degree、hub、augmentation 结构影响和跨 fold 稳定性可能破坏实验公平性、完整性或
解释力，因此必须被观察并在必要时成为 policy evidence。

Graph-aware 的原生科研问题通常面对图、子图、节点集合、边集合和统计结构，而不是解释隐式
候选空间中每个具体实体对为什么没有形成一条边。框架仍可查询已经存在的具体 canonical /
derived fact 及其 provenance；但逐 pair 的未生成原因只有在真实科研问题需要时，才应显式让
biology-aware 细节浮现。

当前 Graph/task Metric 系统从完成 biology -> canonical graph 编译后的 nodes / edges 开始工作，
因此其 MetricComputation 都是 graph-aware：fold、task、visibility 和实验角色可以作为
experiment-aware 坐标约束它读取哪个 QueryView，但 Metric 的原生问题仍是“这个图条件是什么”。
`AuditView` 和 audit summary 则是 biology-aware facts 的 query / projection，不属于这套
Graph/task MetricComputation。

Diagnostics 以 QueryView 和 Metric 为主体进行调用、比较与汇总，因此同样是 graph-aware workflow。
MetricResult 即使被 Component 消费为 policy evidence，Metric 也不会因此改成 experiment-aware；
它仍然提供图条件证据。由 owning Component 按 experiment-aware policy 决定是否推进 scope、
visibility 或其他实验主干。

### 2.4 Governing awareness 随生命周期切换

Awareness 不是 pipeline stage，但每段生命周期应有明确的 governing awareness（主导认识）。
“主导”表示它决定当前问题对象、用户问题和动作合法性，不表示其他 awareness 消失。

| 生命周期范围 | Governing awareness | 同时存在但不主导的关注 |
| --- | --- | --- |
| source records -> canonical facts / PhysicalGraph compilation | biology-aware | experiment-aware 只提出后续所需 provenance 或信息要求；graph-aware 要等 canonical graph 成立后才有原生对象 |
| research-subgraph sample、candidate 诊断、选择与 freeze | experiment-aware | graph-aware 检查每个候选与冻结图世界；biology-aware 保留事实与下钻基底 |
| split / fold、启发式 negative sampling、per-fold TaskGraph、model subgraph | experiment-aware | graph-aware 对每次 scope、visibility、sampling population 和模型可见子图结果提供检查与 policy evidence；biology-aware 事实仍可追溯但不重新裁决 |
| model-specific export | experiment-aware | exporter 保留既定 task / fold / visibility 契约；若仍控制模型训练子图，graph-aware 查询与检查继续存在 |

因此，biology-aware 在最初 compilation 中毫无疑问地占主导，并以事实成立性支撑所有后续产物；
它不是 experiment-aware 的子集。Canonical graph 成立后，experiment-aware 与 graph-aware
几乎一直共同出现：前者决定为什么构造这一实验世界、怎样比较才合法，后者持续说明这个图世界
实际上呈现什么结构。Graph-aware 在目标上服务于 experiment-aware，但在生命周期中是一条反复
浮现的并行关注线，而不是一次性中间阶段。

横切的 computation-aware 在以上所有范围中始终存在，并且不参与领域 awareness 之间的包含判断。

### 2.5 Graph-aware 是 canonical graph 之后的持续检查线

Canonical graph 成立后，每一个会建立新的图数据世界，或改变 graph scope、visibility、
sampling population、edge set、model-visible subgraph 的 Computation result，都必须能够成为
graph-aware QueryView / Metric 的检查对象。框架应为该边界声明适用的 Metric preset；若本次
明确不需要检查，应记录不适用或跳过的原因。

这条普遍性不表示每一步都运行全部 Metric，也不表示每种算法都拥有独立 Diagnostics stage。
Graph-aware 检查附着在已成立的数据世界和转换结果上，而不是附着在算法名称上。

Augmentation 尤其不能被重新画成单独检查阶段。Task-independent augmentation 已经作为
FrozenResearchGraph 内的 sibling data world 存在：

```text
FrozenResearchGraph
  |- base-visible graph world
  `- augmented-visible graph world
```

Base 与 augmented worlds 都进入同一套后续 graph-aware 检查节奏，可以绑定相同 MetricDefinition
进行同坐标比较；不需要额外建立“augmentation diagnostics pipeline”。Fold-specific augmentation
同样作为 per-fold sibling / delta graph world 被检查，而不是成为 fold 主干前后的独立通用阶段。

## 3. 横切的 computation-aware

除领域 awareness 外，HelixPipe 采用横切的 `computation-aware`。它更完整地表示
“声明—Computation—Result”意识：

```text
Definition / Policy
  用户声明想做什么
        |
        | bind Data + Context + behavior-affecting conditions
        v
Computation
  已完全确定的逻辑计算、身份与依赖
        |
        | execute through an executor / backend
        v
Result / Materialization
  执行后的读取面、payload、checkpoint 与 storage binding
```

### 3.1 声明与执行分离

Policy / Definition 保存用户和框架认可的语义；Executor / backend 负责机械实现。Policy 与
execution 可以在代码上拆开，但共同属于一个完整 Action。行为等价的执行后端不应改变科研
身份；会改变结果的算法、版本、seed 或实现条件必须进入 Computation 的显式依赖。

这条边界首先保护声明式编程、高层抽象和实验语义，不是为了优化才存在。SQL 下推、后端替换
和执行推迟是它带来的后果。

### 3.2 Definition、bound Computation 与 storage 分离

可复用 Definition 不绑定某个具体数据世界或物理载荷。绑定 Data producer、thin Context /
ComputationHub、显式参数和行为条件后，才形成可以取得 ComputationID 的逻辑计算。Result、
artifact、manifest、checkpoint 和 backend handle 只是执行后的读取与物理绑定。

同一 Definition 可以绑定不同数据世界；同一 Computation 可以在等价后端重新物化；不同
Computation 即使偶然得到相同 payload，也不能仅因内容相同而合并科研身份。

### 3.3 语义失效与重新物化分离

是否形成新的逻辑 Computation，只取决于行为相关依赖是否改变：

```text
Data
+ Action / Policy
+ thin Context / ComputationHub
+ seed / semantic version / behavior conditions
```

依赖改变会形成新的 ComputationID。依赖未改变而 Result 被删除、损坏或不可访问时，框架可以
重新执行并物化同一个 ComputationID；这不是新的科研计算。由此得到的缓存复用、lazy execution、
checkpoint 恢复和精确失效是正确依赖模型的机械收益，不是 awareness 本身的根动机。

## 4. 跨 awareness 显露规则

当前 governing awareness 可以依赖其他 awareness 已经确定的事实，但不自动暴露对方全部原生
对象和解释能力。Biology-aware 是事实基底，不等于它在层级上从属于 experiment-aware。

```text
当前科研问题需要另一 awareness 的具体对象身份或命运
  -> 显式提供 provenance / Audit / drill-down

当前科研问题只需要本层集合、结构或实验条件
  -> 保持当前 awareness 的 QueryView / Metric / manifest
  -> 不为隐式候选制造另一套事实层
```

例如，biology-aware compilation 处理一条实际 source record 时，用户可能合理追问它为什么
没有成为 canonical fact，因此必须提供 record-level Audit。Graph-aware augmentation 检查通常
关注生成边集合对连通性、覆盖、degree 或 hub 的整体影响；若当前科研问题不要求解释任意两个
具体 entity 为什么相似度未过阈值，就不应把隐式 pair 空间伪装成 record-level Audit。

计算成本可以支持这一边界，但不是决定它的第一理由。即使逐 pair 解释完全免费，只要科研问题
仍停留在 graph-aware 的集合和结构层，框架也不应默认显露不需要的 biology-aware 细节。

## 5. QueryView、Data World Derivation 与 Scope Relation

这三个概念描述不同维度：

- `QueryView` 是某种 awareness 下的临时观察：“本次只读取、计算或知道这一部分。”
- `Data World Derivation`（数据世界派生）表示 owning Component / Pipeline 根据输入数据世界和
  完整 Action 产生新的输出数据世界。它可以排除无效 records、改变表示、增加 derived facts，
  或产生供后续依赖的较窄世界；不预设变化方向，也不表示原地修改。
- `Scope Relation`（范围关系）在 research / task graph 生命周期中，只比较同一
  `FrozenResearchGraph` 的 frozen membership（冻结成员集合）有多少被后续 lineage 承诺继续使用：
  可以保持 `preserve`，也可以收紧 `narrow`，但不能扩大。若需要重新使用更宽的成员集合，必须
  从仍包含这些对象的更早 producer 建立 sibling lineage，而不是让当前 lineage 发生反向
  Scope Relation。这里的 scope 不包含 augmentation layer 是否可见，也不等于当前物理
  materialization 中有多少 derived facts。

QueryView 始终只读，不自行推进 SequentialComputationHub。它可以最终停在 Diagnostics，也可以
被 Component 当作 graph-aware policy evidence。只有 owning Component / Pipeline Computation
产生新的 Data World Derivation，才会建立新的主干 producer / hub；若该输出承诺较小的 base
frozen membership 子集，其 Scope Relation 才是 `narrow`。QueryView 临时过滤出较小结果不构成
scope 收紧。

`Sibling Fork`（同源分叉）描述一个共同 producer 被多个可比较 lineage 引用，也不是需要执行、
产生 Result 的动作。Augmentation 的 augmented sibling 可以从共同 base world 派生新增 layer /
delta，而 base sibling 继续引用原 producer。若 task-independent augmentation layer 已随
FrozenResearchGraph 保存，freeze 后的 base-visible / augmented-visible QueryViews 只改变
visibility，不再执行一次 augmentation，也不改变共同 frozen membership。

“永久收紧范围”只表示在该 lineage 的后续依赖中生效，不表示原地删除上游数据。其他 sibling
branch 仍可引用更早的数据世界；每个 branch 成立后，再分别遵守自己的 Scope Relation。

AuditView 与 graph-facing QueryView 都属于 query：前者查询 biology-aware record facts，后者
查询 canonical / derived graph facts。它们可以共享 Selector、查询组合和后端机械能力，但
awareness 决定了查询对象、合法问题和结果解释。

## 6. Derived Decisions / 派生决定反向索引

本节提供从 awareness 到当前原则和历史决定的反向导航。ADR 顶部进一步区分
`decision-time reasoning` 与 `retrospective mapping`；这里不重复 ADR 的状态、取代关系或完整
推导。

### 6.1 Biology-aware

- Governing ADR:
  [ADR-012](adr/012-component-step-pipeline-boundaries.md)、
  [ADR-013](adr/013-audit-ownership-and-step-overview-projection.md) 的仍有效历史动机、
  [ADR-021](adr/021-audit-fact-ledger-and-projection-boundary.md)。
- Supporting ADR:
  [ADR-015](adr/015-data-centric-graph-view-semantics.md)、
  [ADR-016](adr/016-policy-computation-and-auditable-action-ownership.md)、
  [ADR-017](adr/017-programmable-graph-experiment-compiler.md)、
  [ADR-019](adr/019-unified-semantic-view-and-action-boundary.md)。
- Governing principles: Principle 1、2、3、4、6。
- Supporting principles: Principle 5。
- 主要派生对象：canonical identity、source provenance、record-level `AuditFact`、`AuditLedger`
  与 `AuditView`。

### 6.2 Experiment-aware

- Governing ADR:
  [ADR-014](adr/014-protocol-aware-fold-view-and-leakage-audit.md)、
  [ADR-017](adr/017-programmable-graph-experiment-compiler.md)、
  [ADR-018](adr/018-research-subgraph-candidates-and-freeze.md)、
  [ADR-022](adr/022-frozen-research-graph-augmentation-branches.md)。
- Supporting ADR:
  [ADR-012](adr/012-component-step-pipeline-boundaries.md)、
  [ADR-015](adr/015-data-centric-graph-view-semantics.md)、
  [ADR-019](adr/019-unified-semantic-view-and-action-boundary.md)。
- Governing principles: Principle 9。
- Supporting principles: Principle 1、8、12。
- 主要派生对象：protocol、fold、visibility、leakage、research scope、比较坐标、
  `Scope Relation` 与 `Sibling Fork`。

### 6.3 Graph-aware

- Governing ADR:
  [ADR-015](adr/015-data-centric-graph-view-semantics.md)。
- Supporting ADR:
  [ADR-014](adr/014-protocol-aware-fold-view-and-leakage-audit.md)、
  [ADR-017](adr/017-programmable-graph-experiment-compiler.md)、
  [ADR-018](adr/018-research-subgraph-candidates-and-freeze.md)、
  [ADR-019](adr/019-unified-semantic-view-and-action-boundary.md)、
  [ADR-022](adr/022-frozen-research-graph-augmentation-branches.md)。
- Supporting principles: Principle 5、12。
- 主要派生能力：connectivity、coverage、fragmentation、degree / hub、augmentation
  diagnostics，以及 graph-facing `QueryView` / `Metric`。

### 6.4 Computation-aware

- Governing ADR:
  [ADR-016](adr/016-policy-computation-and-auditable-action-ownership.md)、
  [ADR-019](adr/019-unified-semantic-view-and-action-boundary.md)、
  [ADR-020](adr/020-computation-identity-dependency-hubs-and-reproducibility.md)。
- Supporting ADR:
  [ADR-017](adr/017-programmable-graph-experiment-compiler.md)、
  [ADR-021](adr/021-audit-fact-ledger-and-projection-boundary.md)、
  [ADR-022](adr/022-frozen-research-graph-augmentation-branches.md)。
- Governing principles: Principle 5、7、8、10、11、12。
- Supporting principles: Principle 2、3、6、9。
- 主要派生对象：`Definition / Policy -> bound Computation -> Result`、`Data World Derivation`、
  Computation identity、Parallel / Sequential Hub、Pipeline checkpoint 和语义失效规则。

完整原则及其 `Governing / Supporting / Native question / Derivation` 见
[`design_principles.md`](design_principles.md)。`decision_map.md` 只保留本根模型的短入口，
不复制这份矩阵。

## 7. 架构不变量

1. 重要语义边界应能指出自己的主导 awareness、原生对象和用户问题。
2. Biology-aware 保护事实成立性，experiment-aware 保护实验有效性；二者不构成包含关系。
3. Source -> canonical graph compilation 由 biology-aware 主导；computation-aware 始终横切。
4. Canonical graph 之后的 Metric 与 Diagnostics 保持 graph-aware，即使结果成为 policy evidence。
5. 每个 post-compile graph world 或范围 / 可见性 / 采样 / 模型子图转换结果，都必须具有
   graph-aware 检查入口；适用 Metric 可以按边界选择，不要求全量执行。
6. Augmentation 是 sibling data worlds，不拥有独立通用检查阶段；各分支进入相同检查节奏。
7. Graph-aware 服务于 experiment-aware，但在后续生命周期中持续并行出现，不是一次性阶段。
8. 非主导 awareness 的对象只有在当前问题需要具体身份、命运或证据时才显式浮现。
9. Policy / Definition、bound Computation 和 Result / materialization 必须保持分层。
10. 逻辑失效只由已声明的行为相关依赖决定；物理 Result 状态不创建第二套科研身份。
11. QueryView 不自行改变主干；Data World Derivation 由 owning Component / Pipeline 产生，
    Scope Relation 只描述同一 FrozenResearchGraph frozen membership 的保持或收紧。

## 8. 不采用的解释

- **把 awareness 当成固定 pipeline stage：** 不同 awareness 只有在其原生对象成立后才能主导或
  提供证据，并且可能在后续多个 Pipeline 中持续出现，不能与一次性 stage 一一对应。
- **因为整个框架服务实验，就把 biology-aware 包进 experiment-aware：** 组织目标不能抹掉
  factual validity 与 experimental validity 的不同责任。
- **把 biology-aware 画成通向 experiment-aware 的下层：** biology-aware 提供共同事实基底，
  但二者不是上下包含关系。
- **把 graph-aware 当成只运行一次的子阶段：** 它在目标上服务 experiment-aware，却会从
  canonical graph 成立后一直通过 View、Metric、Diagnostics 和 policy evidence 反复浮现。
- **为 augmentation 单独建立检查阶段：** augmentation 是 sibling graph worlds；检查面向各
  data world 和后续转换结果，不面向“augmentation”这个算法名称。
- **把 computation-aware 解释成性能优化：** 优化是逻辑语义、依赖与物理执行正确分层后的收益。
- **让所有其他 awareness 细节默认显露：** 会把当前科研问题扩张成不需要的逐对象解释系统。
- **用 Result 或 storage 反向定义 Computation：** 物理存在形式不能决定用户声明与科研身份。

## 9. 重审条件

只有出现以下证据之一，才重新审查本模型：

- HelixPipe 开始支持脱离具体 experiment/task 目的的一般图科学工作流；
- 当前科研问题稳定要求对隐式候选实体对提供逐 pair biology-aware 解释；
- 某类重要架构边界无法由领域 awareness、跨 awareness 显露规则和 computation-aware 共同解释；
- 下游无法在不让 Result / storage 成为逻辑依赖身份的情况下正确重放计算。

具体 Audit、View、Metric、Scope、augmentation 和 fold ADR 正文与本模型的语义对齐，仍作为
独立文档修订任务处理。本文件只维护当前根模型与反向索引，不在这里改写历史 ADR 正文。
