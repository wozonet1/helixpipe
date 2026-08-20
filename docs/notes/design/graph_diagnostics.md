# 图诊断科研指标设计工作记录

> 状态：当前设计工作记录，不是 ADR，也不固定最终 Metric、preset、API、阈值、后端或界面。
>
> 更新时间：2026-08-04。
>
> 本文件记录 HelixPipe 在研究子图候选选择、augmentation 检查和 fold 验证中需要回答的
> 科研问题，以及这些问题如何组织为可复用图结构证据与 experiment-aware 诊断。论文依据
> 继续保存在 `../references/graph_diagnostics_literature.md`，软件能力依据继续保存在
> `../references/graph_diagnostics_libraries.md`；两份证据索引不承担当前设计契约。

## 1. 当前设计位置

当前顶层架构已经固定 MetricFormula、GraphView、Diagnostics、Component、Computation identity、
FrozenResearchGraph、augmentation sibling worlds 和 per-fold TaskGraph 的职责边界。接下来的
主要问题不再是怎样为 Metric 建立身份、依赖或执行容器，而是：

```text
研究者为了判断实验条件是否足以支持预定科研主张，
需要观察哪些图结构证据、在哪些实验坐标上比较，以及这些证据不能被解释成什么。
```

MetricFormula 是 graph-aware、与具体 Data binding 解耦的可注册统计图算法定义。它声明一个形式
GraphView receiver，只认识不带具体 ontology 角色的图结构、参数、GraphOperators 和有序返回签名，
不绑定具体 GraphView identity。Pack 先通过
GraphScopeDefinition 或其他 graph-valued preparation expression 形成 Formula 所需的 input View，
MetricComputation 再绑定该 immediate GraphViewComputationID；GraphOperator、backend 和 executor
只负责机械计算。Experiment-aware 不把 Formula 改造成另一类对象，而是决定为什么观察、准备
哪个 GraphView、采用什么参照和比较坐标，以及结果能够支持哪种科研结论。

当前接受的总体关系是：

```text
可复用的 graph-aware 原子指标
        ↓
experiment-aware 选择 GraphView、参照和比较方式
        ↓
候选选择 / augmentation 检查 / fold 验证
```

GraphView 是端点闭合的完整图值和统计总体。具体 MetricComputation binding 决定唯一 input
GraphViewComputation。缩小 graph operator 可读 entity / relation universe 的关系通道、类别总体
或其他条件，必须在 Formula 之前形成相应 GraphView。Formula 可以用固定 graph-formal attribute
axis 的有类型不透明值从完整 receiver 推导评价主体或其他非图值数学局部，但不能理解具体
ontology 名称、读取具体 identity 或用该值隐藏 graph scope 变化。ADR-028 的 `universe` 可以保留为
未来表面关键词候选，但当前 Formula declaration 必须保留形式 GraphView receiver，不能退化为
value-only Formula，也不能把上游 MetricResult 当作普通输入；实际 GraphView 只由
MetricComputation application 绑定。完整边界见 ADR-033。

Formula 预声明参数与有序返回的基础结构类型，一个 Formula 的有序返回共同形成一个主要输出。
RegisteredFormula 独立包装输入图空位、参数和结果变量的人类可读名称、说明或文字模板；框架
不预设固定科研角色词表，也不从表达式自动推断局部参照总体的科学含义。

每个 Metric 必须完整处置自己声明的评价主体。主体可以得到数值、分类、partition membership、
明确零值或带原因的 undefined / not-applicable 结果，不能无声遗漏。MetricResult 保存或引用完整
主体级证据并保留 Graph Anchor；默认 summary、table 和 plot 通过 Result Algebra 做标准读取，
不能在 Projection 中发明新的图算法或科研语义。

## 2. 四类可复用 graph-aware 原子指标

以下分类按科研问题组织，不表示最终必须建立四个注册表、模块、preset 或结果 schema。

### 2.1 规模与组成

原生问题是：

```text
当前图世界实际包含什么研究对象和关系证据？
```

它包括节点、边、实体类型、关系类型和来源等规模与组成证据。这一类通常提供其他指标的
解释背景和比较分母，不直接表示图健康或异常。

### 2.2 连通与碎片化

原生问题是：

```text
研究图是否破碎为互不相连的部分，哪些对象被隔离在主要结构之外？
```

这一类围绕孤立节点、ConnectivityPartition（连通划分）、ConnectivityGroup（连通组）、最大连通组、
连通组大小及其主体成员提供证据。公共架构语言避免用 graph-theory `component` 指称结果，以免与
HelixPipe 架构 `Component` 混淆。GraphView
保留关系方向；具体 Formula / GraphOperator 明确本次计算怎样解释方向，不能由 backend 或呈现层
隐式决定。

当前已经确认，连通基底结果是完整 ConnectivityPartition，而不是最大连通组摘要：

```text
bound GraphView 中的每个 entity
  -> 恰好属于一个 ConnectivityGroup
  -> 孤立 entity 属于单成员 group
```

每个 group 必须可查询完整 entity members、entity count 和占 GraphView 完整 entity universe 的
比例。group count、最大 group 覆盖、孤立比例和只展示少数大 group 都只是默认 Result Algebra /
projection 读取，
不能反向裁剪 MetricResult。按实体类型或实验对象重新汇总时，Formula 仍不认识这些标签；相应
条件若改变连通 operator 的可读 universe，应先形成 GraphView；若只读取完整 evidence 的已定义
分组，则由 Result Algebra / Projection 承担。需要另一个 Metric 以类别选择评价主体时，只能使用
ADR-033 定义的固定 graph-formal axis 与不透明绑定值，不能让 Formula 解释具体 ontology 标签。

用语言无关的概念记号，最小连通 Formula 表达
`connectivity partition of (GraphView, traversal) -> ConnectivityPartition`。评价域由 operator
契约唯一推导为完整 entity universe，不需要 selector、局部 GraphView、额外统计域、计数或聚合
表达式。孤立 entity 形成单成员 group，空图产生合法空划分；traversal 必须明确无向、弱连通或
强连通等行为条件，不能由 backend 隐式选择。具体 operator 名称、表面 DSL / API 与执行 lowering
尚未固定；Formula / Computation 边界见
[ADR-033](../../adr/033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md)，公共术语见
[glossary](../../glossary.md)。

需要把另一个已有 Formula 应用于每个实际 ConnectivityGroup 时，不新增只包装 `for each` 的
Formula，也不让 Factory 根据运行后 groups 动态展开。运行前声明一个 Partition-mapped Formula
application：它以 ConnectivityPartition return coordinate 为动态 group axis，逐 group 沿 Graph
Anchor 恢复最近 input GraphView，再用 evidence select 与显式 relation-context select 形成局部图。
整个 application 形成一个 Metric computation 与 keyed MetricResult；per-group graph expressions /
executions 不形成独立 Computations 或 Hub children。完整决定见 ADR-034。

方向解释当前采用以下边界：

- **无向连通 / 弱连通**：对同一组有向关系忽略方向后得到的分量，与普通无向连通在机械上是
  同一 partition，不保存两份重复证据。这是观察覆盖与碎片化的默认第一层，回答“只要存在关系，
  研究对象是否仍落在同一结构块中”。
- **强连通**：保留方向，要求分量内任意两个 entity 都能沿方向互相到达。它回答“哪些对象形成
  双向可达或循环可达的结构”，不代表通用 graph health，也不能当成弱连通的同一指标或自动
  Delta。两者可以并列解释，但不能把数值差直接解释为碎片化变化。

指定一个起点后沿方向寻找可达对象，不会产生对完整 entity universe 的互斥完整 partition，因而
属于 reachability evidence，而不是 connected-component evidence。通用 diagnostics 不接受研究者
点名某个 entity 作为特殊起点；若需要 graph-aware、但不依赖具体生物身份的个体层研究，应预先
声明抽样总体、样本数、对称抽样策略和随机种子，再对抽中的起点分别计算可达集合。每个样本的
完整证据保留，均值、中位数、分位数或分布只是 projection；entity identity 可以在计算后下钻
恢复，但不能反向驱动 Formula 的选择或分支。

关系投影由 GraphScopeDefinition 或 Factory 展开后的派生 View 表达，不进入 Formula。这里必须
区分两个不同实验问题：

1. **固定完整 entity universe，只改变可见关系**：未被当前关系覆盖的 entity 保留为孤立点，回答
   某个关系通道覆盖了完整研究总体中的哪些对象。这是“覆盖与碎片化”的默认口径。
2. **把 entity universe 同时裁到所选关系的端点**：未参与该关系的对象从分母消失，回答已参与
   对象内部怎样连接。这是合法的另一种 View，但不能与固定总体结果直接比较。

DTI-only population 是 GraphWorldEnvelope 的总体条件；DTI-relation-only 则是同一 Envelope 内的
关系 View，二者不能混称为“DTI-only”。一个 Pack 只绑定一个 root GraphView / Envelope；Factory
只能枚举该 Envelope 内 preserving / narrowing 的关系投影。Base 与 augmented sibling Envelopes
分别运行 Pack，再由 ComparisonProjection 并列。

直接比较遵守以下边界：

- 同一 View 的无向连通与弱连通是同一 partition，无需比较；弱连通与强连通只能解释性并列；
- 跨 Views 的弱连通对弱连通、或强连通对强连通，只有 entity universe 与方向 / traversal 规则
  相同时才能直接比较；固定总体的 PPI-only 与 DTI-only 可以比较关系通道覆盖；
- 固定总体与端点裁剪总体不能直接比较；DTI-only population 与 ligand-context 完整总体也只能
  并列说明。若显式固定同一个 core DTI EntitySet，并说明路径是否允许经过 ligand context，才可
  比较该共同核心对象的覆盖；
- base / augmented 可在总体和 View 选择对齐、只改变关系层时作 paired comparison；抽样可达性
  只有抽样总体、策略、样本数和方向规则一致时可比，逐起点配对还要求共享同一批抽样起点。

固定 entity universe、方向解释和既有边不变，且 `R_base ⊆ R_augmented` 时，加入关系不可能让
连通结构更碎：无向 / 弱连通的分量数不能增加、最大分量不能缩小、孤立 entity 不能增加；强连通
分量可以合并但不能拆分。这是一项用于发现比较条件漂移或计算错误的数学一致性检查，不是
“关系越多越健康”的科研结论。若增强同时引入新端点、改变总体或替换既有关系，该前提不成立，
不能套用这一检查；PPI-only 与 DTI-only 也不是单纯的加边关系。

### 2.3 度数与连接集中

原生问题是：

```text
连接机会怎样分布在研究对象之间，是否主要集中在少数节点、类型、关系或来源上？
```

这一类同时关注低度数对象、高度连接对象、度数分布和连接集中。高度连接本身不自动表示
异常；结果必须能够结合实体类型、关系类型和 provenance 解释。

当前已经用两种度数口径固定 Formula / scope 边界：

1. **relation-only degree**：若只计指定类别的关系，先形成只含该类别关系的 input GraphView，再
   运行通用 degree Formula；这项选择缩小 graph operator 可读 relation universe。
2. **participant-conditioned full-graph degree**：Formula 用不透明关系类别值 `r` 在完整 receiver 中
   选出参与 `r` 的实体作为评价主体，再对这些实体计算完整 receiver 上的 total incident degree；
   `r` 不限制被计数关系。

两者是不同的规范 Formula expressions 和统计意义，即使某次 payload 偶然相同也不能合并。第二种
返回只覆盖选中 participants 的完整 Mapping；域外实体不是零或 missing。allowed `r` 在实际图中
为空时得到合法空 Mapping，超出冻结 allowed contract 则是 compile / binding error。Result 下钻
重放 participant selection 与完整图 degree，并可以显示实际计入的 `r` 与非 `r` relations。当前只
固定 total incident degree；方向、权重、multi-edge、self-loop 与连接集中公式继续延后。

### 2.4 路径、邻域与结构瓶颈

原生问题是：

```text
即使图整体连通，任务相关对象之间是否仍存在过长路径、狭窄连接或特殊局部结构？
```

这一类包括局部邻域、路径、桥、关节点和可能的结构瓶颈。许多解释依赖任务、模型深度和
传播方式，因此保留在完整指标地图中，但不把全部内容提前写成第一版通用图健康规则。

## 3. 三类 experiment-aware 诊断

以下三类不是与原子指标平行的另一套 Metric 系统。它们选择并组合前述证据，同时绑定明确
的图世界、实验坐标和比较参照。

### 3.1 候选选择诊断

它回答：

```text
某个候选研究子图是否满足本次实验需要，并且相对于同一采样过程产生的其他候选处于什么位置？
```

候选诊断可以复用规模与组成、连通与碎片化、度数与连接集中等证据。多个完整候选形成的
统计分布是当前主要参照；系统不把这些证据压成脱离科研主张的统一健康总分，也不自动替
研究者决定唯一最佳候选。

### 3.2 Augmentation 检查

它回答：

```text
增强信息是否足以形成所需实验条件，并且相同冻结研究对象在两种 modes 下分别呈现什么结构证据？
```

检查应在同一个 FrozenResearchGraph 上，让同一 mode-independent GraphScopeDefinition 分别绑定
`GraphWorldEnvelope(relation-layer = base)` 与
`GraphWorldEnvelope(relation-layer = base + selected augmentation layers)`，对两个 sibling
graph worlds 进行同坐标、配对比较。LayerMode 是 Envelope 的 relation-layer axis，只改变本次
最大允许读取的关系层；GraphScopeDefinition 再在各 Envelope 内选择实际总体。检查可以观察增强关系的覆盖、
每节点候选关系数量、连接集中、已有结构重复、实体类型差异，以及对连通、度数和局部结构的影响。
具体公式与阈值尚未固定。

两个 sibling GraphViews 分别作为具体 DiagnosticPackComputation 的唯一 root View；同一 Pack 声明
可以复用，但一次 Pack 计算不能在内部从 base root View 切换到 augmented Envelope。Pack 内 Factory
只对自己的 root View 做 preserving / narrowing 派生，两种 modes 的结果在 Pack 外通过
ComparisonProjection 并列。

当前比较只把两个 modes 的 Pack results 作为 experiment-aware 坐标并列呈现：对应
Metrics 使用相同 MetricFormulaID、相同参数且候选关系唯一时自动配对；同一 Formula 多次绑定
造成歧义时，不按 Factory 路径、生成顺序或显示名称猜测，单边或歧义结果分别呈现。两侧
evidence 各自下钻，不根据返回类型自动计算逐主体差值、集合 delta 或 identity alignment。真正
可计算的 Comparison / Delta 等待用户显式声明运算与证据语义。

### 3.3 Fold 与协议验证

它回答：

```text
模型在各 fold 中实际可见的图条件是否符合协议，并足以形成公平、可比较和可复现的实验？
```

这一类在 per-fold Pipeline 已承诺的 model-input graph 上复用图结构指标，并对命名 train /
validation / test target sets 增加 partition、cold-start、目标边、negative sampling、leakage 和
跨-fold稳定性等协议检查。候选结构报告不能替代 fold 验证，fold-hidden valid facts 也不因此
成为 drop AuditFact。

当前采用一个持续检查不变量：PhysicalGraph 之后，每个新 GraphWorldEnvelope 或同 Envelope 内的
committed downstream graph scope 都必须在 model / export 消费前完成适用 graph-aware
diagnostics。若输入与适用 Computation identity 完全相同，可以复用已有 MetricResult；若某项
Metric 不适用，应记录 skip reason，而不是静默省略整个 diagnostics boundary。

### 3.4 Ligand-context 与 augmentation 的配对比较

当前 DTI reference experiment 还需要把 ligand context presence 与 augmentation 分成正交坐标。
2×2 科研设计的历史推导见
[ADR-027](../../adr/027-ligand-context-committed-scope-and-paired-graph-worlds.md)，当前架构规则由
[ADR-031](../../adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md) 拥有：同一次共同
compilation 只产生一个 PhysicalGraph；`DTI-only | ligand-context` population condition 与
`base | augmented` relation-layer condition 共同形成四个 sibling GraphWorldEnvelopes。它们处于
同一最大视野层级，不先把 population 建成 scope 再在 branch 内嵌套 LayerMode。

DTI-only population condition 排除 ligand-only entities 与失去端点闭合的 relations，同时保留
具有 drug 身份的 dual-role entities。四个 Envelopes 必须共享核心 DTI population、target
assignment 与其他比较条件；运行期间不能根据 Metric、ComparisonProjection 或模型结果回写已经
绑定的比较 Policy，也不能让某个 DTI-only Envelope 读取被其 population condition 排除的 ligand
context。

除了同一 PhysicalGraph 内的配对 Pack projection，纯 DTI 数据从头 compilation 还作为更严格的
cross-compilation control。它与 forked DTI-only 允许有额外的非行为性 type/source provenance
差异，但核心 entities / relations 必须能够一一对应。相关 Metrics 只观察各 bound GraphViews 的
匿名形式结构；ligand / drug / source 选择与等价判断属于 experiment-aware comparison coordinate，
不进入通用 MetricFormula。

## 4. 当前优先级

### 第一优先：候选选择与内部 augmentation 条件

当前先设计：

- 规模与组成；
- 连通与碎片化；
- 度数与连接集中；
- 多个候选之间以及候选相对于采样分布的同坐标比较；
- augmentation 覆盖、集中、冗余和结构条件的并列差异。

这些证据直接服务当前条件性增益实验：选择增强条件充分、同时没有明显结构异常的候选，
并明确该选择只能支持相应条件下的科研结论。

### 第二优先：正式实验前的 fold 与协议验证

随后设计：

- committed model-input graph、Committed Scope Transition 与 cold-start 条件；
- 目标边包含与 leakage；
- negative sample 的组成、难度和潜在结构捷径；
- train / validation / test 图条件差异；
- 跨-fold结构波动；
- 不同 LayerMode 条件是否共享正确的 split assignment 与 target population。

这些问题不能永久延后，但不要求与候选指标在同一轮全部敲定。

### 第三优先：模型或任务条件较强的结构证据

长路径、桥、关节点、传播瓶颈、结构捷径、同配性、过度挤压和过度平滑等问题保留在长期
地图中。进入具体专题时，应重新核对原论文的任务、数据和模型假设，再决定哪些指标适用于
异构 DTI 边预测；当前不把它们直接提升为通用第一版规则。

## 5. 当前阶段的指标讨论方法

当前阶段不把“为具体实验选择证据”和“验证框架表达能力”作为两条彼此独立的主线。讨论先从
具体实验需要作出的判断出发，选择能够改变该判断的最小证据，再用这些真实指标检验当前
`GraphView + MetricFormula + MetricResult + experiment comparison` 语义机制是否足够。现阶段
验证的是语义表达能力，不提前进入最终 class、field、DSL 或公共 API 设计。

每个真实指标都同时拆分三层责任：

1. **通用图机械能力**：数学计算本身需要哪些匿名节点、边、集合与 GraphOperator；
2. **可复用异构图诊断模式**：怎样组织完整总体、关系投影、不透明类别分区与主体覆盖；
3. **当前实验绑定**：为什么观察、绑定哪个 graph world、LayerMode、scope、比较参照，以及结果
   能够支持或不能支持什么结论。

这三层不是互斥的指标目录。同一个 MetricFormula 可以复用通用机械能力，由不同 GraphViews、
局部集合和 comparison coordinates 回答多个异构图或实验问题。只有真实指标无法在现有边界内
自然表达时，才判断它暴露的是框架缺口、缺少机械 operator，还是本来就不属于 graph-aware
Metric；不为假设中的未来指标提前扩张根抽象。

因此，每个指标专题最终至少形成三项结论：

1. **实验用途**：它帮助当前实验作出什么判断，需要什么最小证据；
2. **复用边界**：哪些是通用机械计算，哪些是可复用异构图模式，哪些只属于当前实验；
3. **机制检验**：现有语义机制能否完整表达，若不能，缺口具体位于哪里。

形成上述结论时，继续依次检查：

1. **科研问题**：研究者为什么需要观察它？
2. **观察对象**：Pack 先通过哪个 GraphScopeDefinition / GraphViewExpression 准备输入图，
   MetricComputation 最终绑定哪个 immediate GraphViewComputation？
3. **证据形状**：需要哪些数值、分布、主体级值、成员集合和下钻入口？
4. **比较方式**：与哪个候选、base / augmented sibling、fold 或参考分布比较？
5. **解释边界**：结果能够说明什么，不能直接推出什么？

## 6. 当前明确延后

- 各类指标的最终公式、名称、参数和普遍阈值；
- 默认 Metric preset 和候选自动选择策略；
- MetricResult schema、具体注册 API、执行和 backend 路由；
- summary、table、plot-ready projection 和 evidence reference 的具体接口；
- 具体界面、图形编码和交互；
- graph health 总分或自动科研结论；
- 根据 Formula 返回类型自动生成可计算 Comparison / Delta、subject alignment 或联合 evidence；
- `metric_execution.md` 中延后的具体 formula facade、执行路由和结果查询接口。

## 7. 下一轮讨论

“连通与碎片化”的方向解释、关系投影、抽样可达性、可比条件与加边一致性检查已经形成第一版
科研语义。ADR-032 固定 Typed Expression Tree、GraphScopeDefinition、图根植 MetricFormula、Graph
Anchor 与 Result Algebra；ADR-033 又用最小 ConnectivityPartition 与 participant-conditioned
full-graph degree 固定 Formula 评价主体选择和完整 receiver；ADR-034 完成 result-rooted replay、
Partition-mapped application、动态 Result axis 与 automatic promotion 的纸面编译。下一轮进入
语言无关的最小 expression / application categories、binding、类型传播与 source mapping 边界，
而不是继续扩张 Formula 的 attribute 语言；具体 class、field、schema 和 API 仍延后。
