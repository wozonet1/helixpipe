# Graph View 设计临时工作记录

> 状态：临时讨论记录，不是正式 ADR，也不作为最终 API 契约。
>
> 本文件保存自 2026-07-13 起已经达成共识的设计边界，避免后续专题讨论丢失上下文。
> 具体内容应如何分配到 ADR、glossary、design principles 和执行计划，留待后续统一整理。

## 1. View policy 前置编译

用户提供的实验协议、预设和便利开关，应先被编译为不可变的 `FoldPlan` 与
`GraphViewDefinition`。这相当于把 component 原本可能在运行时推导的 policy 提前生成，
从而允许用户在正式执行前进行 dry-run，检查框架最终理解的实验语义。

后续 component 消费已经解析的计划，不重新解释原始 CV 名称、YAML 或便利布尔开关。

## 2. 不设置通用 View component

`GraphViewDefinition` 应能导出后端无关的结构化查询表达。查询 capability 负责把这个表达
机械转换为 SQL、DataFrame 查询或其他具体后端操作，并返回标准化结果。

```text
GraphViewDefinition
  -> 后端无关查询表达
  -> 查询 capability
  -> 具体 backend
  -> GraphViewResult
```

不需要为了执行 View 再设置一个通用 View component。Sampler、Augmenter、task view builder、
Exporter 或其他领域 component 可以直接调用同一个查询 capability。

`GraphViewDefinition` 不应自行维护多套 `to_sql()`、`to_dataframe()` 等后端实现；具体后端
语法仍由 capability 负责。

## 3. Splitter / task view builder 可以很薄

未来的 split 动作不再逐条计算并保存永久的 train / validation / test 角色状态。角色由
`FoldPlan` 中具有明确字段含义的 `GraphViewDefinition` 推导。

运行时 component 可以只负责：

1. 读取 `FoldPlan`；
2. 取得相应的 View 定义；
3. 调用查询 capability；
4. 检查数据相关的跨 View 约束；
5. 形成 TaskGraph、fold artifact 或 exporter 所需产物。

这个 component 可以很薄，但仍拥有明确的 pipeline 衔接、输入输出和产物生命周期责任。

## 4. Audit 在物理事实底座处结束其主要职责

Audit 的主要用途，是解释为什么少量原始 record 没有进入后续 backend。被过滤或拒绝的
record 不会继续保存在物理事实底座中，因此需要 `AuditFact` 保存它们的缺席原因。

进入物理事实底座以后，sample、augment、split、fold visibility 和模型输入差异通常不再
删除底层事实，而是：

- 通过 View 选择或忽略已有事实；
- 生成带完整来源信息的计算事实；
- 形成新的图产物、成员索引或检查点。

这些阶段不应继续为全部节点和关系生成 record-level `AuditFact`。它们应主要使用：

- `GraphViewDefinition` 与 `FoldPlan` 解释可见性和实验用途；
- provenance 解释计算事实的算法、参数、输入范围和版本；
- diagnostics 解释已经形成的图或任务产物是否健康；
- artifact manifest / checkpoint 解释产物如何重建。

因此，旧的 `split_records` fold-scoped `AuditFact` 方向很可能不再只是推迟，而是应在正式
架构修订中取消。

## 5. 未达到阈值的候选不是被丢弃的事实

增强计算产生的关系表示：在明确算法、输入数据和阈值下成立的合法计算事实。它不等同于
生物学上的绝对真相，但可以作为具有完整来源链路的派生事实使用。

没有达到阈值的节点对从未成为关系事实，因此不应被描述为被 drop 的关系，也没有必要为
所有这类节点对生成 `AuditFact`。框架应保存算法、阈值、输入范围、数据版本和必要的总体
统计；这些属于 provenance 与 diagnostics。

## 6. 用户检查属于 pipeline 外的复现与检查系统

正常 pipeline 不需要支持用户在没有预先声明的情况下随时查看任意临时状态。用户若希望
检查中间产物，应提前启用明确的 dump、checkpoint 或 breakpoint，并在 component / stage
衔接处保存可复现产物。

研究子图选择可以是实验协议中明确存在的用户决策点，因此允许 pipeline 在该处暂停。普通
View 查看不是决策点，不应自动打断 pipeline。

pipeline 外的复现与检查系统可以共同读取：

- View 定义与执行结果；
- pipeline checkpoint 与 dump；
- `FoldPlan`；
- `AuditLedger`；
- 计算事实来源；
- diagnostics snapshot；
- exporter manifest。

## 7. 后半段需要面向科研问题的图诊断与可视化

前半段 Audit 面对的是记录为什么被保留或丢弃，适合用计数、表格、原因和样例表达。后半段
面对的是连通性、度数分布、增强覆盖、局部邻域、路径和多个 View 的结构差异，仅靠 summary
难以让用户形成清晰判断。

因此，图诊断与可视化应成为 View API 的重要只读消费者，而不是附属的整图绘制界面。大图
不应一次性全部画出；系统应根据科研问题提供全局统计、中间尺度结构、局部邻域、事实来源和
View 差异等逐层下钻表达。

第一批用途应围绕当前研究任务展开：

- 比较多个候选研究子图的物理结构健康度；
- 比较候选子图内部的增强条件；
- 对比无增强与有增强 View；
- 找出增强关系主要影响的实体、区域和局部邻域；
- 检查 train / validation / test View 的结构和可见性差异。

具体科研问题、诊断指标、呈现方式和保存产物应作为一个单独的小专题继续设计。

本专题新增 View、diagnostics 或可视化抽象时，统一采用 `docs/design_principles.md` 第 9 节的
必要性检验：新增层必须保存可指出的实验语义；通用算法、集合操作、后端查询和绘图能力优先
复用成熟工具。本临时记录不重复展开该原则。

## 8. Metric 与结果下钻的当前工作结论

> 更新时间：2026-07-14。本节是当前讨论快照，待结果契约与 identity / storage 原型稳定后，
> 再统一修订 ADR-019、glossary 和 decision map。

### 8.1 Metric 从 canonical graph fact 边界开始

Biological records、graph facts 和 task 使用条件不应形成互相冲突的三套真理。框架先通过
明确、可调节的 compilation policy 完成 canonical identity、deduplication、conflict
resolution、relation routing、score normalization 和必要的 record aggregation，再形成
具有稳定 node ID / edge ID、biology attributes 和 provenance 的 canonical graph facts。

这段 biology -> graph 编译受到 Audit 保护：

- 被排除的重复或无效 record 记录 drop / duplicate 原因；
- 多条 record 聚合为一条 edge 时，保留 record-to-edge lineage，而不是把仍提供证据的
  record 简单解释为 drop；
- policy 决定保留平行边时，graph 层看到具有不同 edge ID 的 multiedges。

Graph / task metric 不重新决定 record 如何成为 edge，也不在 relation fact、resolved relation
和 topology edge 层级之间切换。它只查询已经编译完成的 canonical nodes / edges；需要追问
某条 edge 的 biological 来源时，由 provenance 与 Audit 提供跨回 record 世界的下钻路径。

### 8.2 GraphViewDefinition 不绑定生命周期层级，但绑定明确图全集

Graph 与 task diagnostics 共享同一个 View / metric 查询视角。Task 只是 canonical graph
facts 在目标、可见性、答案和 fold 条件下的使用方式，不形成第二套 metric 系统。

`GraphViewDefinition` 不应以 `physical`、`augmented`、`task` 或
`fact / resolved / topology` 作为自身固定层级。Physical、Augmented、FoldPlan 字段和其他
known View 只是 metric 系统外部快速定位或生成具体 View 的坐标。

View 仍必须绑定明确 graph universe、identity space 和版本，否则取反、孤立节点分母、
degree、component 与跨 View 比较都没有确定含义。当前边界可以概括为：

```text
不绑定 layer，绑定 universe。
```

Metric 的自由度来自内部查询语句。它只通过 `GraphViewDefinition`、biology-aware
SubjectSelector、绑定 reference View 的 GraphPredicate、GraphOperator、上游 metric result
和显式参数选择与计算图。Metric 可以查询已经对齐到 canonical graph facts 的 node type、
edge type、source、evidence 等属性，但不拥有这些属性的生成或冲突解决 policy。

#### 8.2.1 当前统一使用的暂定术语

后续讨论先统一使用以下名称，但不据此固定最终 Python 类名、模块位置或 DSL 语法：

- `SubjectSelector`：现有 biology-aware 主体选择语言，即
  `EntitySelector | RelationSelector`。它回答“是谁、是什么类型、来自哪里、是什么关系”，
  不把 degree、hop、component 等依赖具体图的派生属性变成主体固定字段。
- `GraphOperator`：在明确 graph universe / reference View 上执行的原子只读图计算，例如
  degree、connected component、neighborhood、path 或其他可以交给图算法后端执行的机械能力。
- `GraphPredicate`：基于 `GraphOperator` 结果形成的 View-bound 图结构条件，例如
  `degree >= 5`、位于小分量中、距离某个 seed 不超过两跳。它不是第三种
  `SubjectSelector`，不能脱离 reference View 独立成立。
- `GraphViewDefinition`：绑定明确 graph universe，并组合 SubjectSelector、GraphPredicate、
  View 集合运算、task 条件和返回内容的不可变只读查询定义。

当前概念关系是：

```text
SubjectSelector 选择 biology-aware 候选主体
GraphOperator    在 reference View 中计算结构属性
GraphPredicate   根据结构属性继续筛选主体
        ↓
GraphViewDefinition 组合并保存完整只读查询
```

GraphPredicate 必须显式或可追溯地确定 reference View、参与计算的实体 / 关系范围，以及会改变
结果的有向性、多重边、权重和执行顺序。普通条件默认先在 reference View 中计算结构属性，
再筛选主体；需要筛选后反复重算直到收敛的过程属于显式 graph algorithm / action，不隐藏在
GraphPredicate 中。

对 canonical graph facts 已有字段的条件，例如 node type、edge type、source、evidence、
score threshold，仍由 SubjectSelector 字段逻辑表达；只有依赖当前图结构才能得到的条件进入
GraphOperator / GraphPredicate。两类条件可以在同一个 GraphViewDefinition 中组合。

#### 8.2.2 Metric-facing facade 与纯公式边界

Metric 不直接消费 `InteractionStore`、DataFrame、数据库连接或暴露 canonical ID 的记录。
框架应在 View executor 与 metric formula 之间提供一个类似不可变 Store 的只读查询 facade。
该 facade 内部保留 canonical node / edge identity，供框架执行、跨 View 对齐、结果索引和
下钻，但 metric 只操作抽象 SubjectSet / graph expression，不解释 auth ID、LogicID 或 edge ID
对应的具体对象。

Metric-facing facade 至少需要允许 metric 以声明式方式：

- select、group、aggregate 和 compare；
- 调用 GraphOperator，并用 GraphPredicate 继续筛选；
- 以显式 seed 对任意中间 SubjectSet 采样；
- 查询抽象主体的注册属性，例如 node type、edge type、source、provenance 和 task properties；
- 把中间 SubjectSet 或主体级值标记为 MetricResult evidence。

Metric 不应根据具体 auth / logic ID 编写分支或进一步筛选。如果研究问题围绕指定实体，调用方
应先在完整 View API 中用 identity-aware Selector 构造 anchor SubjectSet，再把该抽象集合作为
metric 输入。Metric 可以返回 sampled / selected SubjectSet，由框架在结果投影和下钻时附加
用户可识别 auth ID；公式本身不解释这些 ID。

Graph / task metric 可以使用已经编译到 canonical graph facts 上的 biology attributes，但不
直接解析分子结构、蛋白质序列、embedding 或其他 domain payload。此类计算属于 biology /
feature capability；它们可以先生成规范属性或派生 edge，再由 graph metric 分析其覆盖和结构
影响。

MetricDefinition 应尽量接近纯数学公式。它接收不可变 graph / subject expressions、显式参数
和上游 metric result expressions，并返回 scalar、主体级值、member set 或 evidence expression。
Metric 内部的 select、degree、component、aggregate 等调用只构造不可变表达式，不亲自向后端
发起查询。Metric 不执行 I/O，不读取 pipeline context、数据库、文件、当前时间或未声明的
全局状态；采样 seed 与 metric dependencies 必须显式进入不可变计算计划。

当前职责链暂定为：

```text
MetricDefinition
  纯公式 / 表达式构造

MetricBinding
  绑定 View、Selector、参数和上游结果

Immutable MetricPlan
  可检查、可重放的完整计算表达式

MetricExecutor
  选择后端、lazy 执行、缓存、物化与身份恢复

MetricResult
  summary、主体级结果和 evidence reference
```

#### 8.2.3 统一计算计划不等于单条 SQL

View / Selector 保证 metric 计算可以表示为统一、后端无关的计划，但不保证整个计划都能翻译
为一条普通 SQL。字段筛选、集合运算、join、group、degree 和常见聚合通常可以下推 SQL；
connected components、多跳邻域、PageRank、community、centrality、spectral metric 或论文中的
自定义图算法可能需要递归 SQL、图数据库、NetworkX / igraph 或内存算法。

同一个 MetricPlan 可以按能力拆成三种执行形态：

1. `SQL-native`：全部表达式由 SQL / table backend 执行；
2. `hybrid`：Selector、join 和 aggregate 在 SQL，GraphOperator 在图后端执行，再按隐藏
   canonical identity 对齐结果；
3. `materialized pure function`：View 先生成标准不可变输入，再调用用户纯 Python 公式。

三种形态共享相同 View、identity space、MetricPlan 和 MetricResult 语义。HelixPipe 负责表达式
边界、类型、身份恢复与执行路由，不负责重新实现 SQL optimizer 或通用图算法。Predicate
pushdown、join ordering、索引选择和数据库内部缓存交给具体 backend；无法下推的自定义公式
仍可保持纯函数，但需要物化输入，不能承诺 lazy 或 SQL 优化。

用户自定义算法若逐渐成为常用能力，可以从 materialized pure function 提升为注册
GraphOperator，并为 SQL、NetworkX、igraph 或其他 backend 分别提供实现。是否在第一版提供
完整 pure Python fallback、GraphOperator backend protocol 的最终形状，以及哪些表达式必须
支持 pushdown，当前不固定。

### 8.3 Metric result 是按 node / edge identity 索引的可组合结果

Metric result 不只是 summary、table 或 plot。它可以保存或引用 node-level / edge-level 的
计算值、分组和不可变 member set，并绑定 formula、参数、实际输入 View、identity space 和
来源。下游 metric 可以显式依赖上游 metric result；这些依赖应统一编译为不可变计算计划，
由框架检查依赖环、执行顺序、缓存和身份兼容性。

同一个 graph universe 派生的不同 View 可以按共享 node / edge identity 机械比较。跨 identity
space 时必须通过 canonical identity 显式映射，不能直接比较裸整数 ID。Metric 不固定某个
生命周期层级；它只对调用方提供的一个或多个 View-bound result 执行查询、对齐和公式计算。

### 8.4 下钻是一条客户端到后端的连续只读查询协议

支持下钻的 summary / table row / plot element 应关联 machine-readable evidence reference。
它不必是字面 URL，但必须至少绑定：

- metric run identity；
- input View identity；
- subject kind；
- result group 或 result condition。

客户端点击链接、表格行或图形区域时，只把这份 reference 交还后端。后端查询 MetricResult
的主体级索引，按需返回分页 node / edge members、局部 Graph View、属性、provenance 或下一层
可查询 reference。Web、Python、CLI、Notebook、MCP 和未来可视化工具都应消费同一协议，
客户端不得重新计算 metric、component membership 或 graph semantics。

典型下钻链是：

```text
Metric summary
  -> MetricResult node / edge members
  -> local Graph View
  -> canonical node / edge detail
  -> provenance
  -> source records and Audit evidence
```

MetricResult member set 可以成为后续 View 与 metric 的只读输入，但不会自动生成新的 graph
state。需要按需计算还是物化主体级结果属于 storage / performance policy，不改变上述语义。

### 8.5 MetricResult 是统一 View API 下的一等可查询结果关系

Metric summary 不应由每个 metric 单独维护一套面向前端的字段映射。它与 audit summary 的
原则相同：底层保存可查询结果，summary、table、plot-ready data、sample、下钻和 dump 都是
对该结果的只读 projection。

AuditFact 与 MetricResult 不是同一种事实，也不要求进入同一张表：

- `AuditFact` 是数据编译过程中由 component 写出的 append-only 过程证据；
- `MetricResult` 是绑定 metric formula、参数和实际输入 View 的派生计算关系。

二者可以查询不同 source schema，但共享统一 View 核心提供的 subject selection、filter、
group、aggregate、sample、pagination 和 evidence reference 机制。前端、Notebook、CLI、MCP
和 dump exporter 都消费这一结果查询协议，不直接理解某个 metric 的内部数据结构，也不维护
metric-specific 的 frontend-to-backend 映射。查询 MetricResult 只投影已经产生的结果，不隐式
重新执行 metric formula。

为保持用户扩展能力与运行期身份恢复之间的边界，需要区分以下阶段：

```text
MetricDefinition
  用户编写的纯公式，只操作框架提供的 SubjectSet / graph expression

MetricBinding + Immutable MetricPlan
  框架绑定 View、Selector、参数、seed 和上游结果

MetricExecution / MetricRun
  框架拥有的运行实例，解析 backend subject identity、执行计划并恢复结果身份

MetricResult
  按 typed subject identity 保存或引用 scalar、主体级值、group 和 member set

MetricResult View / Projection
  生成 summary、table、plot-ready data、下钻结果和 dump
```

这里的“运行实例可以看见身份”只指框架拥有的 executor、identity resolver 和 result
materializer 可以访问 backend identity、canonical identity 与 AuthID 映射。用户编写的
MetricDefinition 不获得 AuthID / LogicID / edge ID accessor，也不能按某个具体 ID 编写分支。
否则 metric 会从可复用公式退化为依赖特定数据对象的特殊程序。

身份恢复也不应由每个 metric 分别实现。Metric 只声明结果的 subject kind 与值形状，例如
scalar、node values、edge values、node member set 或 edge member set。统一结果身份层根据：

```text
identity_space + typed subject ID
```

恢复 node 的用户可识别身份，或恢复 edge identity、端点身份和 relation type。这样 degree、
connected component、hub、coverage 和其他 metric 不需要各自维护到 AuthID 的转换。

MetricResult dump 可以直接提供真实、用户可识别的 AuthID，但不应只保存脱离命名空间和图身份
的裸字符串。为了可重放和避免不同 ID 系统碰撞，dump projection 应同时保留或能够追溯：

- metric run 与 input View identity；
- identity space 与 subject kind；
- canonical / backend subject identity；
- preferred AuthID 及其 namespace；
- node type，或 edge identity、两端实体与 relation type；
- 本次 result value、group 或 member relationship。

因此，AuthID 转换是框架结果层的一次集中式 identity projection，不是前端转换层，也不是
metric-specific adapter。所有 summary、可视化、下钻和 dump 都以同一个 MetricResult 关系为
SSOT。

### 8.6 内容寻址的 artifact 身份与复用边界

HelixPipe 需要采用最小化的内容寻址 artifact identity，使 checkpoint、View、MetricResult 和
其他派生结果能够判断自己是否建立在同一个科研对象上。这里借用 Git / IPFS 的内容寻址思想，
但当前目标不是建设通用 CAS、分布式缓存或大数据资产管理系统，而是建立科研对象身份、依赖
引用和执行前复用判断的统一契约。

以下几类身份必须分开：

- `ContentID` 标识一个 canonical artifact 的内容与直接语义依赖是否相同；
- `ActionKey` 标识一次计算的输入、semantic config、实现版本和 seed 是否等价，用于执行前
  查询已有结果；
- `RunID` 标识一次真实发生的执行事件；相同 ActionKey 的两次运行仍然可以有不同 RunID；
- `LogicID` 是某个 IdentitySpace 内的局部连续坐标，不承担跨 space 的永久主体身份。

ContentID 应由带类型和版本的规范表示计算，而不是直接散列任意输入文件字节。概念上：

```text
ContentID = H(object type, canonicalization version,
              canonical content, direct dependency ContentIDs)

ActionKey = H(action type, implementation version,
              input ContentIDs, semantic config ID, seed)
```

只有会被其他阶段引用、比较、验证或复用的 artifact 才需要独立 ContentID。日志等级、输出路径、
worker 数等不影响科研结果的运行配置不进入 semantic config ID；能够改变结果的 policy、参数、
ontology / schema 版本和实现版本必须参与相应身份或 ActionKey。

IdentitySpace 不只是“允许哪些 entity 进入”的集合。框架必须保存一等、可查询的 canonical
identity 与外部用户可读 AuthID 之间的身份映射，至少支持：

```text
AuthID + namespace <-> canonical entity identity <-> LogicID
```

一个 canonical entity 如有多个外部身份，可以进一步区分 preferred AuthID 与 aliases。该映射
属于 IdentitySpace 的核心 artifact，而不是 summary、dump 或前端临时维护的展示 metadata。
IdentitySpaceID 应由 canonical entity 集合、AuthID identity mapping、identity policy 和
LogicID assignment version 共同决定。LogicID 通过对 canonical entity identity 进行规范排序后
连续分配；因此同一个 IdentitySpace 可以确定性重建同一套 LogicID，不同 IdentitySpace 中的
LogicID 则允许变化。跨 space 对齐使用 canonical identity，不依赖 LogicID。

GraphUniverseID 在 IdentitySpace 之上继续绑定 canonical relation / edge 事实与图语义版本。
凡是能够被 Selector、View 或 Metric 读取、并可能改变其结果的 canonical node / edge 信息发生
变化，GraphUniverseID 都必须变化，包括节点或边集合、node / relation type、方向以及可见的
canonical 属性。原始 record 冲突、去重过程、聚合过程和 lineage 仍属于此前受 Audit 保护的
graph 编译世界，不因内容寻址而被重新塞入 GraphUniverse。

第一阶段只需要 artifact 粒度的确定性哈希、manifest 和本地 `ActionKey -> Result ContentID`
索引，并在昂贵计算前给出 exact hit、失效原因或可复用结果提示。FastCDC、块级 Merkle DAG、
通用 block store、跨机器共享缓存、垃圾回收和部分结果重算均延后到真实规模与性能证据证明需要
之后；它们不是当前身份契约成立的前提。

### 8.7 Computation、单向依赖与逻辑身份

后续统一使用 `Computation` 表示“已经绑定具体数据对象、语义配置和必要实现条件的动作”。
View 是一种核心 Computation，而不是 FoldPlan 的附属对象：

```text
GraphViewID = ComputationID(
    operation = GraphViewDefinitionID,
    inputs = [GraphUniverseID],
    semantic config,
    behavior-affecting implementation profile
)
```

GraphView 不知道自己被哪个 FoldPlan 引用，也不因 train / validation / test 等计划内用途名称
改变身份。FoldPlan 只组织已经成立的 GraphView Computation；真正改变可见主体、关系、label、
mask 或 evaluation scope 的条件进入 View definition / semantic config。

内容寻址对象遵守单向依赖与直接依赖最小化原则：父对象只引用直接组成部分，不向已经建立
身份的子对象临时注入语义，也不重复平铺所有间接依赖。影响子对象身份的 policy / config 必须
先成为稳定、不可变的小对象；父对象通过子对象 ID 间接依赖它们。间接依赖变化沿 ID 引用链
自然传播到父对象，不形成 Plan 与 child 之间的循环依赖。

Fold 随机性采用框架约束的显式 SeedPolicy。用户提供 master seed；框架按版本化固定规则从
`master seed + fold_key + random purpose` 派生各 fold、各随机用途的 seed。派生 seed 可以写入
manifest 供检查，但因为可以重新计算，不作为第二份独立身份事实。FoldPlan 不直接重复引用
SeedPolicy，而是通过 FoldEntry 所引用的 GraphView Computation 间接依赖它。FoldEntry 可以
继续作为 FoldPlan 内的规范子结构，外部用 `(FoldPlanID, fold_key)` 引用，不要求全局 FoldID。

Computation 的结果由其完整输入与语义条件唯一决定，因此结果查询采用单向索引：

```text
ComputationID -> ResultRecord
ResultRef = (ComputationID, output_name)
```

结果载荷可以保存 `payload_checksum` 以检查文件损坏、传输错误和未声明的非确定性，但 checksum
不构成第二套科研身份。同一个 ComputationID 产生不同 checksum 属于隐藏依赖、版本遗漏或
确定性契约破坏，应当报错，而不是接受为两个合法 MetricResult。

公开概念继续使用 `ID` 表示身份职责，不把实现机制写成 `*Hash`：`ID` 用于对象或计算身份，
`Key` 用于局部坐标，`Ref` 用于复合引用，`Digest` / `Checksum` 用于物理载荷完整性。ID 的编码
可以携带对象类型、schema / canonicalization 版本和哈希算法，但不采用暗示完整 IPFS 协议的
`CID` 命名。

大数据身份遵守“单次内容锚定，之后传递式逻辑寻址”：数据只在进入可信边界时建立一次内容
身份；后续 Universe、View、FoldPlan、Metric 和 summary 只散列直接输入 ID、规范化逻辑表达、
semantic config 与必要实现条件，不为建立身份而重新扫描、执行或物化派生图。ComputationID
绑定的是 HelixPipe 后端无关的规范逻辑计划，不是原始 SQL 文本或某个物理执行计划；SQL 下推、
图后端、lazy execution 和 materialization 可以变化而不改变科研身份，只要其可观察语义严格
等价。若后端、近似算法、随机数实现或库版本会改变结果，它们就不再只是物理细节，必须进入
Definition、semantic config 或 implementation profile。

### 8.8 当前明确延后的内容

- GraphPredicate、result reference、member set 和 metric dependency plan 的最终类名；
- metric-facing immutable facade、SubjectSet 和 expression node 的最终类名与 API；
- GraphOperator backend protocol、能力发现和执行路由规则；
- node / edge subject result 的最终 schema；
- summary field 与 evidence reference 的具体 API；
- eager materialization、lazy replay、缓存和分页策略；
- identity space、edge identity 和 record-to-edge provenance 的物理储存；
- task target、negative sample 和 visibility 在统一图查询中的最终字段形状；
- 具体 Web / notebook / MCP 界面与交互。

ADR-019 第 5.1 / 5.2 节、glossary 的 Diagnostic Metric / Metric Result 和 decision map
D19 / D20 已同步当前结论：metric 只处理完成 record -> graph 编译后的 canonical node /
edge；relation record 的去重、冲突解决、聚合与 lineage 属于受 Audit 保护的 graph 编译世界。
Metric-facing facade、表达式节点和后端协议仍保留在本临时记录中，待真实 API 设计时再正式化。

## 9. 尚未正式敲定

以下内容不应从本临时记录直接推导为最终契约：

- 上述结论应分别归入哪些 ADR，以及是否需要新 ADR；
- `GraphViewDefinition` 导出的后端无关查询表达的最终对象名和 API；
- 实体选择与关系选择冲突时的图闭合规则；
- task view builder / splitter 的最终 component 名称和文件边界；
- 复现与检查系统、图诊断和图探索工具的最终模块边界；
- 第一版图可视化专题的具体科研问题与交互形式。
