### **ADR-023: LayerMode、下游图范围转变与任务投影**

**状态：** 部分由 ADR-024、ADR-031 取代；由 ADR-024、ADR-027、ADR-031 补充
（Partially superseded by ADR-024 and ADR-031; amended by ADR-024, ADR-027, and ADR-031）

**2026-07-23 后续修订：** [ADR-031](031-positive-graph-view-factory-expansion-and-pack-boundary.md)
保留本文的 LayerMode 关系层读取许可，以及 preserving / narrowing Scope Transition；当前将
LayerMode 解释为 `GraphWorldEnvelope` 的 relation-layer axis。Population 与 relation-layer 条件
共同决定具体 View 的最大可读 graph world；切换任一条件会建立 sibling Envelope，不属于同一
View lineage 的 Scope Transition。Scope Transition 只在共享同一规范 Envelope 的 Views 之间
成立。以下正文与 ADR-027 补充段保留当时的历史推导，不再作为这项层级关系的当前答案。

**决策形成日期：** 2026-07-18

**正式记录日期：** 2026-07-18

**Awareness basis：**

- Governing: experiment-aware
- Supporting: graph-aware、computation-aware
- Recorded as: decision-time reasoning

**修订：**

- 补充 ADR-019 中 GraphViewDefinition、bound GraphViewComputation 与 per-fold 命名 View 的边界；
- 局部取代 ADR-022 中 freeze 后 `base-visible / augmented-visible visibility branches` 的术语与
  Definition 归属；ADR-022 的 FrozenResearchGraph 增强层保存、sibling derivation、
  fold-specific augmentation 与 frozen membership 单向性继续有效；其中旧称
  `Scope Relation` 的主干范围概念在本文命名为 `Committed Scope Transition`，并补充只读的
  `Query Scope Transition`。

**后续取代与补充：**
[ADR-024](024-graph-view-metric-formula-and-audit-query-boundary.md) 保留本文的 LayerMode、共同
assignment、usage role、ScopeState、Query / Committed Scope Transition、committed model-input
graph 与持续 diagnostics 义务；取代只返回 target relations 或普通主体集合的命名结果也属于
GraphView / QueryView 的回答。当前 GraphView 只表示端点闭合的完整图总体；train / validation /
test targets 与 negative samples 保持为命名 RelationSet 或其他 query results。

ADR-024 同时补充本文对 Scope Transition 的推导：Data World Derivation 形成、改变或派生具体
数据内容；Scope Transition 只在已经有效的 canonical members 中表达实验总体的保持或收紧，
不重新裁决 fact 是否成立，也不把未选成员写成 drop AuditFact。以下正文保留当时决定。

**后续补充：** [ADR-027](027-ligand-context-committed-scope-and-paired-graph-worlds.md) 将本文的
Query / Committed Scope Transition 应用于 PhysicalGraph 之后、candidate / freeze 之前的配对
实验总体：同一 PhysicalGraph 可以产生 preserving ligand-context branch 与 narrowing DTI-only
branch；每个 branch 再分别建立自己的 FrozenResearchGraph 与 LayerModes。本文正文保留当时以
同一 FrozenResearchGraph 为主要对象的表述。该不对称层级已由 ADR-031 的 GraphWorldEnvelope
模型取代。

#### **背景 (Context)**

ADR-019 已确定 `GraphViewDefinition` 是可复用只读规则，具体 GraphViewComputation 绑定数据世界；
per-fold PipelineResult 可以暴露 `train_inputs`、`train_targets`、`validation_inputs`、
`validation_targets`、`test_inputs` 和 `test_targets` 等命名 View。ADR-022 又确定
FrozenResearchGraph 保存候选选择所需的 task-independent augmentation layers，无增强与有增强
实验共享同一个 frozen membership。

继续讨论 fold 验证与 graph-aware diagnostics 时，原有“visibility”说法暴露出四个混淆：

1. “允许当前查询读取哪些 augmentation layers”与“某个 View 公式实际选择了哪些对象”不是同一
   件事。若都叫 visibility，Definition、绑定条件与查询结果会被混成一个对象。
2. Train / validation / test role、target、negative sample 和 fold assignment 不是 augmentation
   layer 的开关，不应进入同一个 visibility plan。
3. 普通 QueryView 可以临时选择任意子集，但只有当 owning Pipeline 把其中一个 View 固定为下游
   模型实际消费的图时，才产生需要沿后续 lineage 保持的图范围承诺。
4. FoldTaskGraph 同时保存模型输入图与 train / validation / test target sets。整个 artifact 可以
   保留完整实验信息，但其中的模型输入图相对于 FrozenResearchGraph 仍可能已经收紧。

同时，canonical graph 成立后的 graph-aware 检查不能只在 PhysicalGraph 或候选选择时运行。
模型或 exporter 消费一个新的图世界、收紧后的模型输入图或新的采样结果前，系统必须明确哪些
诊断已经完成、哪些结果可以复用，以及哪些检查确实不适用。

#### **决策 (Decision)**

##### **1. LayerMode 只描述绑定时允许读取的关系层组合**

`FrozenResearchGraph` 保存共同的 canonical entities、canonical base relations，以及候选选择所需
并可稳定恢复的 task-independent augmentation relation layers。

`LayerMode` 描述一个具体 GraphViewComputation 绑定时允许读取的关系层组合：

```text
LayerMode
  = base relations
  + selected task-independent augmentation relation layers
```

当前 `LayerMode` 只负责关系层组合。Train / validation / test role、fold assignment、target /
label selection、negative samples、普通 Selector 与 features 不进入 `LayerMode`。若未来 feature
组合也需要同类模式，届时再判断是否建立独立 FeatureMode 或上提为更一般的 InputMode。

用户接口可以提供 `base`、`base + augmentation` 等 preset 或布尔开关；绑定前必须把它们解析为
不可变、规范化的 layer set。GraphViewComputation identity 依赖解析后的 layer identities、
versions 与其他行为条件，不依赖 preset 名称、声明顺序或 UI 表达。

##### **2. GraphViewDefinition 保持与 LayerMode 解耦**

`GraphViewDefinition` 只保存可跨兼容数据世界复用的查询公式、类型规则、返回对象要求与
Registry / Ontology / expression semantics 版本。它不内嵌某个 `LayerMode`、FrozenResearchGraph、
fold 或 backend payload。

具体 GraphViewComputation 在绑定 Data producer、Sequential Context Hub、Definition、semantic
config 和其他行为条件时，同时绑定解析后的 `LayerMode`。LayerMode 给出本次计算的允许读取范围；
Definition 决定实际查询什么。启用某个 augmentation layer 后，Definition 仍可以：

- 同时查询 base 与 augmentation relations；
- 只查询 base relations；
- 只查询允许的 augmentation relations；
- 完全不使用 augmentation。

因此，不再把 `visibility` 作为与 Scope Transition、LayerMode 或 QueryView 并列的顶层领域关系。
实现内部仍可使用 mask 等“可见性”词汇描述机械结果，但当前架构用
`LayerMode + GraphViewDefinition + bound GraphViewComputation` 精确表达相应语义。

##### **3. Task assignment 与命名 QueryViews 共同表达 role 和 target**

若 split 需要全局满足互斥、覆盖、cold-start 或其他共同约束，应由共享
`SplitAssignmentComputation` 一次求解；否则也必须存在语义等价、能够证明同一 partition 的
task assignment。Train / validation / test 命名 QueryViews 在同一 assignment 上查询各自成员，
而不是分别执行互不约束的临时筛选。

现有 canonical relation facts 作为正样本 target 时，可以由命名、可持久化的 QueryViews 表达。
`train_targets` 或 `test_targets` 的 usage role 来自 owning PipelineResult 中的命名位置和绑定，
不是从 Definition 公式内容自动推断，也不要求复制一张全局逐行 role 表。同一个 Definition 可以
在不同 fold 或命名位置绑定为不同 role。

Negative samples 不进入 FrozenResearchGraph ScopeState，也不是简单查询既有 relation facts。
它们由显式 producer Computation 根据候选 pair population、policy、seed、exclusions、fold 与
protocol 条件生成；生成后可以通过命名 QueryViews 暴露给下游。

命名 View 之间互斥、覆盖或允许重叠的最终约束对象与 API 名称继续延后，但约束必须由共同
assignment 或等价的联合求解结果保证，不能留给 exporter 猜测。

##### **4. Scope Transition 区分只读查询与正式主干采纳**

`Scope Transition`（范围转变）是上游 `ScopeState` 到下游 `ScopeState` 的总称。它只适用于输出
完整 ScopeState，即联合 entity 与 canonical base relation membership 的 scope-bearing graph
View；只返回 target relations、标量、聚合表或 Audit facts 的普通 View 不因此具有图 Scope
Transition。

```text
ScopeTransition = (
  input_scope_state,
  output_scope_state,
  kind = preserving | narrowing,
  role = query | committed
)
```

`ScopeState` 联合比较实体成员和 canonical base relation 成员：

```text
ScopeState = (
  entity_members,
  base_relation_members
)
```

- `preserving`：两部分都与输入相等；
- `narrowing`：两部分都不超出输入，且至少一部分是真子集；
- 同一 lineage 中任一部分扩大：非法，必须从仍包含所需成员的更早 producer 建立 sibling；
- closure invariant：每条保留 base relation 的两个端点都必须属于保留实体集合。

`ScopeState` 是成员集合的语义，不是新的 content-addressed identity，也不要求每次 Transition
重新物化或哈希完整成员集合。Scope Transition 及其 owning Computation 的逻辑身份继续遵守
ADR-020：只绑定上游 ComputationID、Definition / policy 与必要行为条件。若操作契约保证不改变
成员，`preserving` 可以由语义直接确定；若实际效果依赖数据，则在查询正常执行时产生精确的
selector、mask、delta 或等价成员证据，据此判断本次实际为 `preserving` 或 `narrowing`，不得仅
比较成员数量。具体 Result 表示继续延后；可选 checksum 只用于完整性验证或物理去重，不成为逻辑
依赖身份。

`Query Scope Transition`（查询范围转变）由 scope-bearing GraphViewComputation 产生。View 可以
保持或收紧本次可读 membership；它的结果 ScopeState、输入 producer、LayerMode、Definition、
Context Hub 和 View dependency chain 都可以被记录、持久化和追溯，但仍属于只读计算。物化或
缓存 QueryViewResult 不会把它变成主干写入。

MetricComputation 通过已绑定 QueryViewComputationIDs 读取这些范围；组合 Metric 还可以依赖其他
MetricComputationIDs。沿 Computation DAG 可以追溯 Metric 最终观察过的全部 Query Scope
Transitions。MetricResult 即使包含 member set 或被其他 Metric 读取，也只是 evidence；它不因此
建立 Committed Scope Transition。

若 owning Component / Pipeline 把某个 Query Scope Transition 的结果 ScopeState 正式采纳为下游
authoritative data scope 或 model-input scope，则建立 `Committed Scope Transition`（已提交范围
转变）。这里的 committed 表示语义上发布新的下游范围契约，不表示物理写表或 Result 已经物化。
因此，持久化只读 View 仍是 query transition；采用 lazy execution 的 Pipeline 也可以在逻辑
Computation 中声明 committed transition。系统不新增“主干 View”类型。

数据库的只读 View 与 transaction commit 可以辅助理解这一区分：QueryView 计算候选 ScopeState，
owning action 只有在正式采纳时才建立 committed transition。未采纳是正常结果，不是执行失败；
上游 committed scope 从未被原地修改，因此不需要 rollback，QueryView / Metric evidence 仍可
保留和追溯。这个类比不引入新的 Transaction / Abort 领域对象，也不承诺数据库 ACID 实现。

若 owning Pipeline 把某个已经绑定的 QueryViewComputation 固定为下游模型唯一认可的图成员输入，
该命名结果建立 **committed model-input graph**（已承诺模型输入图）。这里是语义角色，最终字段或
class 名称延后。

Augmentation relations、negative samples、derived label values、role assignments 与临时
QueryView payload 不进入 frozen membership。Base 与 augmented LayerModes 因而可以共享同一
ScopeState；LayerMode 改变允许读取的 derived relation layers，不自动构成 scope 扩张。

例如，test target relations 从模型 message-passing graph 中排除时，即使实体集合完全不变，
模型输入图的 base relation membership 仍然收紧。FoldTaskGraph artifact 可以同时保存完整的
train / validation / test target sets，因此其完整实验信息没有丢失；但 committed model-input
graph 分支相对于上游仍建立一次 `narrowing` Committed Scope Transition。

##### **5. 每个新图世界或 Committed Scope Transition 都必须完成适用诊断**

PhysicalGraph 成立后，每个新的 graph world 或 Committed Scope Transition，在被模型或 exporter
消费前都必须完成适用的 graph-aware diagnostics。Diagnostics 内部产生的 Query Scope
Transitions 不递归触发同一义务：

- scope 收紧：在新的 committed scope 上绑定并完成适用图结构诊断；
- scope 保持但 augmentation / edge content 改变：在新图条件上完成适用诊断；
- 图未改变而 negative sampling 改变：已有连通等图结构 MetricResult 可以复用，但 sampling /
  protocol diagnostics 必须更新；
- Data、LayerMode、Definition、参数和适用条件完全相同时，可以复用既有 MetricResult，不要求
  为满足边界而机械重算；
- 某项 Metric 确实不适用时，可以明确记录 skip reason；不能静默省略整个 diagnostics boundary。

当前 DTI 中，test target set 不是模型图输入，因此不要求对它单独计算连通与碎片化；它仍需要
partition、coverage、leakage、negative sampling、cold-start / composition 与跨-fold protocol
检查。若未来为每个 target pair 建立 enclosing subgraph 等实际模型图输入，这些子图也进入同一
graph-aware 检查不变量。

##### **6. Exporter 只消费已经承诺的图输入与任务集合**

Exporter 消费 owning Pipeline 已经建立的 committed model-input graph，以及命名 train /
validation / test target sets 和相应 diagnostics evidence。Exporter 不重新决定 split、role、
LayerMode、scope 或 masking。

若某种模型格式或运行时限制要求进一步删除节点或关系，这不再是纯格式转换。上游必须先建立
新的 model-specific committed graph scope 与 Committed Scope Transition，完成适用 diagnostics，
再交给 exporter 物化。

当前主线因此是：

```text
FrozenResearchGraph
  + LayerMode
  -> SplitAssignment / NegativeSampling
  -> FoldTaskGraph Pipeline
       committed model-input graph
         Committed Scope Transition: preserving | narrowing
         graph diagnostics
       train / validation / test target sets
         partition / leakage / sampling diagnostics
       diagnostics evidence
  -> Exporter
```

Base 与 augmented 实验应共享 split assignment 和 target population，保证比较只改变声明的
LayerMode 条件。Train target relations 是否进入 message-passing graph 属于具体 protocol，当前不
统一决定。

#### **不变量 (Invariants)**

1. LayerMode 只描述当前绑定允许读取的 base relations 与 task-independent augmentation relation
   layers；它不吸收 task role、target、negative sample、Selector 或 feature 语义。
2. GraphViewDefinition 保持公式级复用；具体 GraphViewComputation 才绑定 Data、LayerMode 与
   fold / task 条件。
3. Usage role 来自 owning result 的命名 View 位置；互斥与覆盖由共同 assignment 或等价联合求解
   保证。
4. Scope-bearing GraphViewComputation 可以产生 `preserving` 或 `narrowing` Query Scope
   Transition；它保持只读，但其依赖链可以完整记录。
5. ScopeState 联合比较实体与 canonical base relation membership，并保持 relation endpoint
   closure；它不是新的内容身份，不得要求重新哈希完整成员集合来建立 Computation identity。
6. 只有 owning Component / Pipeline 正式采纳结果 ScopeState，才建立 Committed Scope
   Transition；物理物化与语义 commit 分离。
7. 每个新 graph world 或 Committed Scope Transition 都必须在模型 / export 消费前完成适用
   graph-aware diagnostics，允许身份完全相同时复用结果；Query Scope Transition 不递归触发该
   不变量。
8. Exporter 不拥有 split、role、LayerMode、scope、masking 或 graph-health policy。

#### **拒绝的路径 (Rejected Alternatives)**

- **保留一个包办所有“可见性”的顶层 visibility 对象：** 会混淆 augmentation layer permission、
  View 实际选择、fold role、target 与模型图范围。
- **把 LayerMode 写入 GraphViewDefinition：** 同一公式会被 base / augmented、不同 layer preset
  重复定义，Definition factory 也会被数据模式污染。
- **把 Query Scope Transition 与 Committed Scope Transition 合并：** 会让只读 View 被错误提升
  为主干动作，也会使 diagnostics 自己产生的查询范围递归触发新的 diagnostics。
- **用是否物化判断是否 committed：** 会让物理 Result 状态反向定义 Computation 语义；持久化
  View 与 lazy Pipeline 都会被错误分类。
- **把数据库类比实现成 Transaction / Abort 对象族：** no-adoption 不需要回滚已经写入的上游
  状态；类比只解释 read-only query 与 semantic commit，不建立新的运行时事务模型。
- **分别查询 train / validation / test 而没有共同 assignment：** 无法保证互斥、覆盖与跨 View
  一致性。
- **把 negative sampling 解释为 Scope Transition：** negative pairs 是派生 task content，不是
  FrozenResearchGraph canonical membership 的子集。
- **让 exporter 决定最终模型图：** 会绕过 experiment-aware protocol、graph-aware diagnostics 与
  可重放 Computation identity。

#### **后果 (Consequences)**

**正面影响：**

- augmentation 模式、View 公式、task role 和 Committed Scope Transition 具有互不重叠的语义
  职责；
- 同一 MetricDefinition 可以绑定不同 LayerMode 与 scope，支持候选、增强和 fold 诊断复用；
- QueryView / Metric 的只读 scope dependency chain 可以完整追溯，而不污染主干范围语义；
- FoldTaskGraph 可以同时保存完整 target evidence 和真正供模型消费的较窄图；
- exporter 保持为格式 / artifact adapter，不暗中改变实验世界。

**负面影响/权衡：**

- PipelineResult 必须明确区分 committed graph input、named target Views 与 diagnostics evidence；
- split assignment、negative sample producer 和 diagnostics applicability 需要稳定 identity；
- 最终 schema 必须表达联合 ScopeState 和 resolved LayerMode，但本 ADR 不提前固定 API。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- feature 组合也稳定需要与 relation layers 完全相同的模式、身份与比较机制；
- 某类模型必须同时消费多个彼此不可归并的 committed graph inputs，单一图输入承诺无法表达；
- GraphViewDefinition 无法在不内嵌 LayerMode 的情况下保持类型安全或可编译；
- 某类 exporter 必须拥有不可上移、且会实质改变图成员或实验语义的模型适配动作。

#### **明确延后 (Deferred)**

- `LayerMode`、Query / Committed Scope Transition metadata、committed model-input graph 和 View
  partition constraint 的最终 class / field / API；
- train target relations 是否进入 message-passing graph；
- 具体 split、cold-start、leakage 与 negative sampling policy；
- Metric 公式、阈值、preset 与 diagnostics result schema；
- feature mode、通用 InputMode、Definition factory、backend 与界面；
- 具体 exporter 格式。

#### **关联文档**

- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/022-frozen-research-graph-augmentation-branches.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/design_principles.md`
- `docs/glossary.md`
- `docs/architecture/decision_map.md`
- `docs/notes/design/graph_diagnostics.md`
