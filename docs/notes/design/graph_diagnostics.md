# 图诊断科研指标设计工作记录

> 状态：当前设计工作记录，不是 ADR，也不固定最终 Metric、preset、API、阈值、后端或界面。
>
> 更新时间：2026-07-19。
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

MetricFormula 是 graph-aware 的只读统计 Action，原生回答“这个已绑定 GraphView 呈现什么图
条件”；GraphOperator、backend 和 executor 只负责机械计算。Experiment-aware 不把 Formula
改造成另一类对象，而是决定为什么观察、观察哪个 GraphView、采用什么参照和比较坐标，以及
结果能够支持哪种科研结论。

当前接受的总体关系是：

```text
可复用的 graph-aware 原子指标
        ↓
experiment-aware 选择 GraphView、参照和比较方式
        ↓
候选选择 / augmentation 检查 / fold 验证
```

GraphView 是端点闭合的完整图统计总体。MetricFormula 隐式读取其中全部 entities、relations 与
graph structure，不使用 Selector、type / category / source 或具体 identity。只有局部集合相对于
完整总体的问题才声明匿名 EntitySet / RelationSet / local subgraph；这些集合由独立 producers
作为 Data dependencies 提供，factory 只做类型连接，不读取实际成员。

每个 Metric 必须完整处置自己声明的评价主体。主体可以得到数值、分类、partition membership、
明确零值或带原因的 undefined / not-applicable 结果，不能无声遗漏。MetricResult 保存或引用完整
主体级证据；默认 summary、table 和 plot 只是薄 projection。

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

这一类围绕孤立节点、连通分量、最大连通分量、分量大小及其主体成员提供证据。具体指标、
有向性、关系投影和下钻要求留给后续专题逐项确认。

当前已经确认，连通分量的基底结果是完整 entity partition，而不是最大分量摘要：

```text
bound GraphView 中的每个 entity
  -> 恰好属于一个连通分量
  -> 孤立 entity 属于单成员分量
```

每个分量必须可查询完整 entity members、entity count 和占 GraphView 完整 entity universe 的
比例。最大分量覆盖、孤立比例和只展示少数大分量都只是默认 projection，不能反向裁剪
MetricResult。按实体类型或实验对象重新汇总时，Formula 仍不认识这些标签；上层对完整 member
sets 做 projection，或由独立匿名集合 producer 提供局部总体。

### 2.3 度数与连接集中

原生问题是：

```text
连接机会怎样分布在研究对象之间，是否主要集中在少数节点、类型、关系或来源上？
```

这一类同时关注低度数对象、高度连接对象、度数分布和连接集中。高度连接本身不自动表示
异常；结果必须能够结合实体类型、关系类型和 provenance 解释。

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
增强信息是否足以形成所需实验条件，并且它在相同冻结研究对象上改变了谁和什么结构？
```

检查应在同一个 FrozenResearchGraph 上，通过绑定 `LayerMode(base)` 与
`LayerMode(base + selected augmentation layers)` 的 GraphViews 进行同坐标、配对比较。
GraphViewDefinition 保持同一公式，LayerMode 只改变本次允许读取的关系层。检查可以观察增强关系
的覆盖、每节点候选关系数量、连接集中、已有结构重复、实体类型差异，以及对连通、度数和局部
结构的影响。具体公式与阈值尚未固定。

### 3.3 Fold 与协议验证

它回答：

```text
模型在各 fold 中实际可见的图条件是否符合协议，并足以形成公平、可比较和可复现的实验？
```

这一类在 per-fold Pipeline 已承诺的 model-input graph 上复用图结构指标，并对命名 train /
validation / test target sets 增加 partition、cold-start、目标边、negative sampling、leakage 和
跨-fold稳定性等协议检查。候选结构报告不能替代 fold 验证，fold-hidden valid facts 也不因此
成为 drop AuditFact。

当前采用一个持续检查不变量：PhysicalGraph 之后，每个新 graph world 或 committed downstream
graph scope 都必须在 model / export 消费前完成适用 graph-aware diagnostics。若输入与适用
Computation identity 完全相同，可以复用已有 MetricResult；若某项 Metric 不适用，应记录 skip
reason，而不是静默省略整个 diagnostics boundary。

### 3.4 Ligand-context 与 augmentation 的配对比较

当前 DTI reference experiment 还需要把 ligand context presence 与 augmentation 分成正交坐标。
完整规则由 [ADR-027](../../adr/027-ligand-context-committed-scope-and-paired-graph-worlds.md)
拥有：同一次共同 compilation 只产生一个 PhysicalGraph；其后由 bound GraphViews 形成 preserving
ligand-context scope 与 narrowing DTI-only scope，再由 owning Pipeline commit 为后续 sibling
graph worlds。每个 branch 分别建立自己的 FrozenResearchGraph，并在 branch 内比较 base /
augmented LayerModes。

DTI-only branch 排除 ligand-only entities 与失去端点闭合的 relations，同时保留具有 drug 身份的
dual-role entities。两个 branches 必须共享核心 DTI population、target assignment 与其他比较
条件；运行期间不能根据 Metric、delta 或模型结果回写已经绑定的比较 Policy，也不能在 DTI-only
后续计算中重新引入被排除的 ligand context。

除了同一 PhysicalGraph 内的精确 projection / delta，纯 DTI 数据从头 compilation 还作为更严格的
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
- augmentation 覆盖、集中、冗余和结构变化。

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

## 5. 每个指标专题的讨论模板

后续每一类指标先回答以下五个问题，再讨论公式或实现：

1. **科研问题**：研究者为什么需要观察它？
2. **观察对象**：它读取哪个完整 GraphView，以及是否需要匿名局部集合或结果关系？
3. **证据形状**：需要哪些数值、分布、主体级值、成员集合和下钻入口？
4. **比较方式**：与哪个候选、base / augmented sibling、fold 或参考分布比较？
5. **解释边界**：结果能够说明什么，不能直接推出什么？

## 6. 当前明确延后

- 各类指标的最终公式、名称、参数和普遍阈值；
- 默认 Metric preset 和候选自动选择策略；
- Metric API、结果 schema、注册、执行和 backend 路由；
- summary、table、plot-ready projection 和 evidence reference 的具体接口；
- 具体界面、图形编码和交互；
- graph health 总分或自动科研结论；
- `metric_execution.md` 中延后的 formula facade、执行路由和结果查询接口。
- 连通分量采用弱连通、强连通还是其他方向解释。

## 7. 下一轮讨论

下一轮继续“连通与碎片化”，先确定连通分量的方向解释与可比较关系投影，再讨论候选、
base / augmented siblings 与 folds 的比较坐标。该专题稳定后，再进入与其紧密相关的“度数与
连接集中”。在这些语义结论成立前，不设计具体界面或实现。
