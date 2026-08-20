# HelixPipe 术语表

> 本文件是当前术语契约：给出足以正确使用一个词的最小完整定义、它与相邻概念的关键区别、
> 必须保持的不变量和 owning 文档入口。完整架构推导见
> [`architecture/`](architecture/README.md)，决定形成时的论证见 [`adr/`](adr/)。

本文件不保存长篇设计动机、历史迁移正文、未来愿景、实现计划或字段草案。条目状态分为：

- **Accepted**：当前设计与实现讨论应直接采用；
- **Deferred**：概念角色已成立，但最终类名、字段或 API 尚未固定；
- **Retired**：仅用于识别旧代码或旧文档，不得作为新设计入口。

---

## Core Object / 核心对象

**状态：Accepted。**

长生命周期、持有状态或身份映射，并被多个 Component 或 Step 共享的领域对象。例如
`IDMapper`、`InteractionStore`、`SelectorExecutor`。Core Object 不是执行层级，也不因为被调用
就成为 Component。

## Capability / 基础能力

**状态：Accepted。**

可复用的机械算法、外部库适配或轻量服务。Capability 可以返回计算证据，但不拥有编译 policy，
也不以审计责任单元身份 author `AuditFact`。

典型例子包括分子属性计算、ID 格式检查、结构验证和通用图算法调用。

## Component / 业务组件

**状态：Accepted。**

最小 auditable action（可审计动作）和原子 Computation 边界。Component 绑定完整
Action / Policy 与执行，可能改变 record 命运或后续数据世界，并对相应 `AuditFact` 负责。

Component 的第一性质是审计责任，而不是代码复用。内部 policy computation 可以拆文件，但不
成为独立审计单元；跨场景应优先复用完整 Component，而不是自由复用它的 policy builder。

完整边界见 [ADR-012](adr/012-component-step-pipeline-boundaries.md) 与
[ADR-016](adr/016-policy-computation-and-auditable-action-ownership.md)。

## Step / 流程步骤

**状态：Accepted。**

围绕一个局部 aspect / audit question 递归编排 Components 或其他 Steps 的结构。Step 不拥有稳定
ResultBundle、独立复现身份或完整 checkpoint；名称、嵌套和展示顺序不进入规范化 Computation
DAG 的身份。

Step 不是脱离上下文的通用函数。跨场景复用通常落在 Capability / Component，或重新形成
Pipeline。

## Pipeline / 流程

**状态：Accepted。**

产生单一主要自洽产物和完整逻辑 checkpoint 的根级组合 Computation。下游只依赖上游
PipelineComputationID，不展开其内部 Step / Component DAG；内部 ancestry、Audit 与 provenance
仍可查询。

完整逻辑 checkpoint 不要求物理复制全量数据。Base、delta、scope、manifest 与共享载荷只要能
确定性恢复完整数据世界，就可以共同实现 checkpoint。

Pipeline / Step 的复现边界见
[ADR-020](adr/020-computation-identity-dependency-hubs-and-reproducibility.md)。

## Exporter / 导出器

**状态：Accepted。**

把已经确定的实验产物翻译为外部模型或工具需要的格式。Exporter 作者以 HelixPipe 的规范结果
词汇声明自己需要的 committed results，不建立 exporter-local canonical schema，也不依赖长期
物理 artifact reader。Exporter 不重新决定 split、negative sampling、node mapping、LayerMode、
scope、task role、masking 或 leakage policy。

若目标格式需要进一步删除模型图成员，应先在 exporter 上游形成新的 model-specific committed
scope 并完成适用 diagnostics；不能把实验语义变化隐藏在格式适配中。

完整信息流与 legacy reader 边界见
[ADR-035](adr/035-canonical-result-vocabulary-and-processor-exporter-flow.md)；contract satisfaction 与
封闭机械投影见
[ADR-036](adr/036-provided-required-contract-satisfaction-and-closed-export-projection.md)；公共结果坐标与
Export Computation identity 见
[ADR-037](adr/037-framework-declared-result-coordinate-and-export-computation-identity.md)。

## Framework-declared Public Result Coordinate / 框架声明的公共结果坐标

**状态：Accepted conceptual contract；最终名称、namespace、schema 与 API deferred。**

Producer 结果契约预先声明的稳定、有类型消费位置。它可以 source-map 到冻结表达树中的规范
expression coordinate，但不允许任意内部节点因可下钻或被添加便利 tag 就成为外部依赖。作者可见
名称只确定性解析到规范公共坐标；显示名、文件路径、目录和表达式树偶然位置不定义计算身份。

一次绑定地址由 `producer PipelineComputationID + public result / expression coordinate` 唯一定位。
若内部表达式结果需要成为正式外部依赖，必须先进入 producer 声明的结果契约，并继续遵守适用的
Computation promotion 边界。完整决定见
[ADR-037](adr/037-framework-declared-result-coordinate-and-export-computation-identity.md)。

## Export Computation / 导出计算

**状态：Accepted conceptual computation；具体 class、identity encoding 与 Result schema deferred。**

把一个 root producer Computation 的公共结果绑定，在规范化 Required Contract 通过后，按规范化
Projection Contract 确定性物化为模型原生表示的正式 Computation：

```text
Export Computation
  = Data: root producer PipelineComputationID + public result coordinates
  + Action: normalized Required Contract + normalized Projection Contract
  + thin Context / ComputationHub
  + behavior-affecting conditions
```

公共坐标只选择 root producer Result 的有类型读取位置，不成为独立 dependency node。只有改变
acceptance 或可观察输出的 core policy / implementation conditions 进入身份。Result、
artifact、checksum、run ID、storage path 与等价 backend 不建立第二套身份；它们负责执行读取、
完整性、物化和 provenance。完整决定见
[ADR-037](adr/037-framework-declared-result-coordinate-and-export-computation-identity.md)。

## Canonical Result Vocabulary / 规范结果词汇

**状态：Accepted conceptual contract；最终名称、term schema 与 API deferred。**

Processor、内部 producer 与 Exporter 作者共同引用 HelixPipe 已有权威语义的公共表面。它不是
万能表、平面字符串字段目录或新的中间领域；EntitySet、RelationSet、GraphView、Partition、
Mapping、Feature artifact 与其他结果继续保持原生类型和 producer responsibility。

涉及 entity、relation、endpoint 与领域属性的术语由 Ontology Registry 锚定；fold、task role、
positive / sampled-negative、committed scope、producer 与 result coordinate 等由 Experiment /
Computation contracts 补足。未来可以由 ontology + framework-owned typed template 确定性生成
一部分规范术语或 requirements，具体机制延后。

## Provided / Required / Projection Contract / 可提供、需求与投影契约

**状态：Accepted conceptual contract；最终名称、最小类型单位、语法与 API deferred。**

- **Provided Contract**：Reader mapping 或正式 Result access 基于实际证据声明当前输入已经提供的
  规范结果、关系和形式限制；无法证明的关系不进入有效 contract。
- **Required Contract**：Writer 声明模型必须获得哪些规范结果、关系与额外形式限制，不反向定义
  所有 HelixPipe 结果的全局必备字段。
- **Projection Contract**：在 `Provided ⊨ Required` 成立后，声明规范结果怎样通过框架已知的机械
  操作投影为目标列、数组轴、局部 ID、dtype 与物理布局。

三者共同引用 Canonical Result Vocabulary，不建立新的数据领域。v1 只使用封闭的机械操作集合，
不允许 Writer 通过任意自定义函数获得 contract guarantee。完整推导见
[ADR-036](adr/036-provided-required-contract-satisfaction-and-closed-export-projection.md)；Contracts 进入
Export Computation identity 的规则见
[ADR-037](adr/037-framework-declared-result-coordinate-and-export-computation-identity.md)。

## Policy Computation / 策略计算

**状态：Accepted。**

把用户声明、配置、Ontology、protocol、fold 条件和运行上下文编译为本次 Action 实际采用的
不可变 policy。Policy computation 默认不单独改变数据，也不独立 author `AuditFact`。

```text
Definition / user declaration
  -> bound policy
  -> execution
  -> owning Component result and evidence
```

Policy 与 execution 可以在代码上拆开，但共同属于 owning Action / Component 的语义身份。

## Definition / 声明

**状态：Accepted。**

可跨兼容数据世界复用的规则或公式，描述用户与框架认可的语义，但不绑定某次具体 Data、
Context 或物理载荷。Definition 本身不执行，也没有 Result。

便利 preset、YAML 或布尔开关必须先规范化为明确 Definition / Policy，不能由各 executor 在运行时
分别解释。

## Typed Expression Tree / 类型化表达树

**状态：Accepted authoring / compiler structure；具体 IR 与 API 未固定。**

运行前由实验声明、Definition、Policy、Formula、Factory 和 preset 完整展开形成的不可变类型化
表达结构。它保留作者原始逐步推导以及各步骤的人类说明；运行时只执行、物化和报告，不能根据
present payload 或 Metric 结果改变其 topology。

表达树节点可以返回 GraphView、EntitySet、RelationSet、Partition、Mapping 或 Scalar。整棵树
不因后端优化而重排；只有单个节点内部表达式可以在保持可观察语义时规范化。表达树包含的内部
步骤多于正式 Computation DAG，只有足够大、可复用、可依赖、可恢复或反复读取的语义节点才提升
为 Computation。

它是 authoring / compiler structure，不新增覆盖全部 Pipeline 与 DiagnosticPack roots 的
ExperimentComputation。完整决定见
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)。

## Preset / 预设

**状态：Accepted convenience input。**

固定 Component、Pipeline、Definition、Metric pack 或 Projection 已经声明结构后，对其配置自由度
进行便利赋值的 authoring 输入。Preset 主要展开为标量、枚举、阈值、seed、命名 Policy 或命名
Definition 集合；它不保存 producer ComputationID，不调整内部引用关系，也不创建 Computation
dependency DAG。

Computation identity 依赖 preset 展开后的最小相关规范化语义，不依赖 preset 名称、版本、路径
或 AI 辅助来源。后者可以作为 authoring provenance 记录，但记录不等于逻辑依赖。若用户需求需要
改变结构或依赖，应定义正式 Definition 或 composition object，而不是扩大 preset 的权力。

**决定链：**

- [ADR-026](adr/026-author-aware-public-language-and-extension-boundary.md) 确立 preset 的
  authoring、依赖和身份边界。

## Computation / 计算

**状态：Accepted。**

绑定后已经完全确定、可重放并可取得 ComputationID 的逻辑计算：

```text
Computation
  = Data
  + complete Action / Policy
  + thin Context / ComputationHub
  + all behavior-affecting conditions
```

Seed、算法版本、规则版本或实现条件只要会改变结果，就必须进入身份。物理表、worker 顺序、
展示位置和 Result 路径不构成逻辑依赖身份。

## Result / Materialization / 结果与物化

**状态：Accepted。**

Computation 执行后的读取面、payload、checkpoint、checksum 和 storage binding，由
ComputationID 单向索引。Result 不进入依赖 DAG，也不定义 Computation 身份。

同一 Computation 可以在等价后端重新物化；Result 丢失、损坏或迁移不创建新的科研计算。

## SourceSnapshot / 源快照

**状态：Deferred；具体 schema 未固定。**

没有框架内 producer 的实际输入根。HelixPipe 可以按内容为 SourceSnapshot 建立根身份；之后的
确定性派生产物统一由 producer Computation 寻址。

源文件保存、数据集版本治理和跨来源科研等价判断属于用户责任。不同 Computations 即使偶然产生
相同 payload，也不自动合并 Audit、provenance 或实验身份。

## ComputationHub / 计算依赖汇合点

**状态：Accepted；最终类名与 API 可继续细化。**

不执行、不物化数据、没有 ResultBundle，只为下游压缩并传递 Computation 依赖的 thin 对象。

- `ParallelComputationHub`：以稳定 keyed mapping 组织互不依赖、合并兼容的 children；成员顺序
  不进入身份。
- `SequentialComputationHub`：记录一个根级组合边界内部有因果顺序的 children；顺序进入身份。
  Pipeline 用它组织 ComponentComputations，DiagnosticPack 用它组织 MetricComputations；Hub 自身
  不赋予 child 数据世界主干语义，也不能混放两种 responsibility。

Hub 只记录规范 Computation dependencies，不根据 producer ancestry 推导当前 GraphView 的 allowed
或 present content，也不保存 Factory authoring 历史、类型化表达树或人类说明。图内容由
GraphWorldEnvelope、GraphScopeDefinition、GraphViewExpression 与 GraphViewResult 解释。

此前的 `GraphComposition` / `CompilationComposition` 是旧工作名称。完整决定见
[ADR-020](adr/020-computation-identity-dependency-hubs-and-reproducibility.md) 与
[ADR-029](adr/029-metric-pack-and-domain-scoped-computation-composition.md)；Hub 不承担内容推导的
补充见 [ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md)。

## ComponentResultBundle / PipelineResultBundle

**状态：Accepted；具体 schema 与 backend binding 未固定。**

相应 Computation 的执行后读取、恢复与 checkpoint 契约，由 ComputationID 单向索引，不取得独立
科研身份。

Component bundle 原子绑定业务 data、audit segment / facts、provenance 与必要统计；Pipeline
bundle 绑定自洽主产物、manifest、Audit / provenance roots 和完整逻辑 checkpoint。Step 不拥有
稳定 ResultBundle。

---

## Entity / 实体

**状态：Accepted。**

外部科研对象及其规范化身份，例如 PubChem CID、UniProt ID、疾病或通路 ID。Entity 强调外部
世界和 source records 中的对象；通过编译并进入图后才成为 Node。

## Node / 节点

**状态：Accepted。**

进入 canonical graph 的图计算主体，具有 canonical identity、node type、可选特征与元数据，并
可参与 edges、Views、Metrics 和导出。

`LogicID` 是当前编译层的紧凑 canonical entity identity / index。它服务图构建和训练，但不能
脱离相应 identity space 单独解释。

## SubjectSelector / 主体选择器

**状态：Accepted；最终 API 未固定。**

HelixPipe 对 biological subject 的共享选择语言：

```text
SubjectSelector = EntitySelector | RelationSelector
```

Selector 使用 auth ID、实体类型、关系两端、relation type、source / evidence 等结构化字段。
`LogicID`、row ID 和 graph edge ID 是 backend 定位形式，不是 biological selector 的核心身份。
Selector 不使用自由 metadata 作为兜底扩展；稳定需要的字段应显式进入 schema。

不同 awareness 对 Selector 的合法能力不同：`AuditQuery` 可以按具体 identity 追问 record 命运；
GraphScopeDefinition 负责在 graph-aware 权限内形成 Metric 的输入图范围，MetricFormula 不直接
使用 ontology-aware SubjectSelector，也不按具体 subject identity 编写分支。若条件缩小 graph
operator 可读 universe，必须先形成 input GraphView；若只定义 Formula 的评价主体或其他非图值
数学局部，可以在注册 / 编译后使用固定 graph-formal attribute axis 与有类型不透明绑定值。两种
情况都不把独立集合 producer 绑定进 Formula。完整边界见 ADR-033。

## RelationRecord / 关系记录

**状态：Accepted。**

数据层中的 canonical relation fact / candidate record，尚未必然路由为图边。它可以来自原始数据
或派生过程，并携带 relation type、source、raw score 与 provenance。

RelationRecord 可能在编译时被过滤、合并或无法路由；这些具体 record 命运由 Audit 解释。

## RecordID / 关系记录身份

**状态：Accepted requirement；实现尚未完全闭合。**

一条 RelationRecord 的稳定身份，用于追踪：

```text
RelationRecord -> ResolvedEdge -> task target / exported record
```

复合键无法稳定区分同一 pair 的多来源、多证据、多 score 或重复记录。当前实现差距见
[`implementation_gaps.md`](implementation_gaps.md)。

## BaseRelation / 基础关系

**状态：Accepted。**

RelationRecord 的基础谓词，例如 `interacts_with`、`inhibits`、`associated_with` 或
`similar_to`。它描述关系语义，不等于最终图中的 EdgeType。

## Edge / 图边

**状态：Accepted。**

进入 canonical / task graph 的图结构关系，已经绑定图内 source / target node、EdgeType、可选
score 与 provenance。

## EdgeType / 图边类型

**状态：Accepted。**

图 ontology 中的最终边类型，通常由以下组合路由：

```text
source_node_type + target_node_type + BaseRelation -> EdgeType
```

EdgeType 用于稳定表达图结构与配置语义，不能替代 source-level BaseRelation。

## EdgeOntology / 图边本体

**状态：Accepted。**

合法 EdgeType 的注册与路由契约，定义哪些 node-type / BaseRelation 组合可以进入图，以及其
canonical direction、命名和必要 score policy。

## ResolvedEdge / 已解析图边

**状态：Accepted conceptual object；实现边界仍待迁移。**

经过 node eligibility、EdgeOntology 路由、方向规范化和 score policy 后，已经成功进入
PhysicalGraph 场域的有效边。

无法路由的 RelationRecord 不混入 ResolvedEdge 主表；owning resolver / Component 为它产生
record-level `AuditFact`。完整实现差距见
[`implementation_gaps.md`](implementation_gaps.md)。

## TaskEdge / 任务边

**状态：Accepted descriptive term；row-level schema 不作要求。**

描述一条 canonical edge 在特定 task / fold 中的使用语境。当前设计优先以命名 RelationSets、
target sets 和 committed model-input graph 表达 role，不要求为所有 edges 复制逐行 `usage_role`
字段。

## EdgeResolver / 图边解析器

**状态：Accepted responsibility；具体对象尚未实现。**

拥有 `RelationRecord -> ResolvedEdge` 的合法性、类型路由、方向和 score policy。GraphBuilder、
diagnostics 与 exporter 不应分别重新解释这一语义。

## Relation / 关系

**状态：Accepted as informal umbrella term。**

口语化总称。需要准确表达时使用 `BaseRelation`、`RelationRecord`、`ResolvedEdge`、`Edge` 或
`EdgeType`。

## Source Dataset / 数据来源

**状态：Accepted。**

记录 entity、RelationRecord 或 edge 来自哪个数据源。派生关系必须使用明确 provenance，不能
伪装成原始事实。推荐保留 `derived_by`、生成策略和版本，而不是只改写一个模糊 source 名称。

## Score / 分数

**状态：Accepted。**

关系或边的强度、置信度、相似度或其他数值证据。不同 BaseRelation / EdgeType 的 score 语义可能
不同，不能默认跨类型直接比较。

- `raw_score`：来源或派生函数给出的原始值；
- `score`：按显式 normalization policy 产生的标准化值；
- normalization strategy / parameters：单独记录，不能混入 source 名称。

---

## Awareness / 认识维度

**状态：Accepted。**

把现实中的科研要求映射为持续架构关注的认识起点，不是事后标签、数据视角或固定 Pipeline
stage。每种 awareness 必须说明现实动机、原生对象、原生问题和语义主导权。

- experiment-aware 是语义 awareness 的动机根，主导已经声明的实验契约；
- biology-aware 由实验需要事实基底的要求推导，主导 PhysicalGraph 之前的事实成立性；
- graph-aware 由图模型依赖信息传播环境的要求推导，主导 canonical graph 之后匿名主体、关系、
  数量比例和结构的形式解释；
- computation-aware 由可复现要求推导，横切地主导 Computation identity、dependency DAG、
  结果等价契约和重放。
- author-aware 来自用户拥有的外部变化接入框架的现实压力，位于 Experiment 语义动机包含树
  之外，主导公共编写、规范化、验证和受控扩展边界。

Experiment 的 **动机包含（motivational containment）** 不转移派生 awareness 的
**语义主导权（semantic authority）**。Supporting、crosscutting 和 surfacing 也不转移语义
主导权；同一对象可以同时受多个 awareness 约束。

**决定链：**

- [ADR-025](adr/025-experiment-rooted-semantic-awareness-and-authority.md) 保存当前根模型与被拒绝
  的旧包含关系；
- [ADR-026](adr/026-author-aware-public-language-and-extension-boundary.md) 保存 Author-aware
  的外部根、公共语言与 preset 边界；
- [`architecture/awareness_model.md`](architecture/awareness_model.md) 维护完整当前定义。

## Data World Derivation / 数据世界派生

**状态：Accepted。**

Owning Component / Pipeline 根据具体科研对象、证据、属性和完整 Action 产生新输出数据世界的
逻辑派生。它可以排除 records、改变表示、增加 derived facts 或形成更窄世界，不预设增减方向，
也不表示原地修改。

GraphView、Metric 和 terminal Diagnostics 只读，不自行产生 Data World Derivation。

**决定链：**

- [ADR-019](adr/019-unified-semantic-view-and-action-boundary.md) 与
  [ADR-020](adr/020-computation-identity-dependency-hubs-and-reproducibility.md) 保存
  data-changing action、只读 query 与 Computation lineage 的基础边界；
- [ADR-022](adr/022-frozen-research-graph-augmentation-branches.md) 将 Data World Derivation
  应用于 augmentation sibling；
- [ADR-024](adr/024-graph-view-metric-formula-and-audit-query-boundary.md) 固定 Data World
  Derivation 与 Scope Transition 的当前分层。

## GraphWorldEnvelope / 图世界包络

**状态：Accepted root semantic term；最终 Definition / Computation / ID / API 未固定。**

位于已经成立的 graph artifacts 与具体 GraphScopeDefinition 之间，表示一个 graph-world branch 在
既定实验条件下允许具体 Views 读取的最大 entity / relation universe。当前至少联合两个正交轴：

```text
population condition
  = DTI-only | ligand-context

relation-layer condition
  = base | base + selected augmentation layers
```

二者形成 sibling Envelopes。Population condition 决定最大可读 canonical entities 与 base
relations；relation-layer condition 通过 LayerMode 决定最大允许读取哪些已经由上游计算的
augmentation relation layers。Envelope 不计算或重新裁决 facts，GraphScopeDefinition 只在其内部
进一步正向选择。

底层可以把 Envelope 规范化为正向 selector contract / selector set，但其规则只表达最大读取上界，
并必须对 preserving / narrowing 封闭。同一 Envelope lineage 的后续 View 只要不扩大成员、保持
Envelope identity 与 GraphView 不变量，就自然继续符合该 contract；不必重新建立 population 或
relation-layer 条件。“必须实际存在某类关系”或“必须覆盖某类实体”等要求不随 narrowing 保持，
属于 View / Metric applicability 或 diagnostics，不属于 Envelope。

切换任一 Envelope 条件不是同一 lineage 的扩大或收紧；跨 Envelope 差异通过明确实验坐标和 Pack
Comparison 解释。Scope Transition 只在共享同一规范 Envelope 的 Views 之间成立。完整决定见
[ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md)。

## ScopeState / 范围状态

**状态：Accepted conceptual state；具体存储形式未固定。**

同一可比较 canonical graph lineage 上某个 research / task scope 的 membership：

```text
entity_members + canonical_base_relation_members
```

保留的每条 base relation 的两端必须仍属于 entity members。ScopeState 不包含 augmentation
relations、negative samples、derived labels、role assignments 或临时 View payload。

ScopeState 表达同一规范 GraphWorldEnvelope 内某个 View 已经选中的 research / task membership。
比较双方必须共享该 Envelope 及能够容纳全部待比较 canonical members 的共同上游 producer；不能
跨不同 Envelope 或无映射事实世界只凭数量建立 Scope Transition。

## Scope Transition / 范围转变

**状态：Accepted。**

比较同一规范 GraphWorldEnvelope 与 canonical graph lineage 的上游和下游 ScopeState：

- `preserving`：entity 与 base-relation members 都相等；
- `narrowing`：两者都不扩大，并且至少一项变小。

它是推导出的关系元数据，不是 Action、Computation 或独立执行对象。需要恢复同一 Envelope 内
更宽成员时，从仍包含它们的更早 producer 建立 sibling lineage，不能让当前 lineage 反向扩大。
需要读取当前 Envelope 不允许的 population 或 relation layer 时，必须切换到相应 sibling
Envelope，不能把它伪装成 Scope widening。

Scope Transition 表达的是已经成立的 canonical members 怎样按来源、类型、统计结构、实验角色
或其他抽象研究规则形成当前实验总体；它不重新裁决具体 facts 是否成立。实际 transition 仍需
精确 member set、selector、mask、delta 或等价证据支持，不能只比较数量。

**决定链：**

- [ADR-022](adr/022-frozen-research-graph-augmentation-branches.md) 以 `Scope Relation` 保存
  frozen membership 的单向保持或收紧；
- [ADR-023](adr/023-layer-modes-scope-transitions-and-task-projections.md) 正式定义 ScopeState、
  Query Scope Transition 与 Committed Scope Transition；
- [ADR-024](adr/024-graph-view-metric-formula-and-audit-query-boundary.md) 进一步澄清 Scope
  Transition 只改变既有有效 facts 的实验总体，不属于 Data World Derivation 或 record fate。
- [ADR-027](adr/027-ligand-context-committed-scope-and-paired-graph-worlds.md) 形成 ligand-context 与
  DTI-only 的配对 experiment population 历史方案；
- [ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md) 将 population 与
  relation-layer 条件统一为 GraphWorldEnvelope，并把 Scope Transition 收紧到同 Envelope Views。

## Query Scope Transition / 查询范围转变

**状态：Accepted。**

Scope-bearing GraphViewComputation 只读地产生的 Scope Transition。它可以物化、缓存和追溯，但
不会推进 Sequential Hub，也不自动产生后续 diagnostics 义务。

Metric 通过 GraphViewComputationIDs 追溯这些范围变化；evidence dependency 不等于 semantic
commit。

## Committed Scope Transition / 已提交范围转变

**状态：Accepted。**

Owning Component / Pipeline 正式采纳结果 ScopeState，并把它作为 authoritative downstream
scope 时建立的 Scope Transition。`Committed` 表示语义提交，不由 GraphViewResult 是否物化决定。

每个新的 GraphWorldEnvelope 或 Committed Scope Transition 在 model / exporter 消费前必须完成
适用 graph-aware diagnostics；身份完全相同时可以复用已有 MetricResult。

## Sibling Fork / 同源分叉

**状态：Accepted。**

多个可比较 lineages 引用共同 producer 的依赖关系。Fork 不执行、无 Result；siblings 可以从共同
graph artifacts 建立不同 GraphWorldEnvelopes，也可以在同一 Envelope 内从共同 producer 建立
preserving / narrowing scopes；一个 sibling 还可以继续引用 base producer，另一个通过 Data World
Derivation 产生 delta / derived layers。

Ligand-context population 与 augmentation LayerMode 都可以形成 sibling Envelope，但二者是正交
条件：前者限定最大 canonical entity / base-relation universe，后者限定最大可读 derived layers。

## LayerMode / 关系层模式

**状态：Accepted。**

GraphWorldEnvelope 的 relation-layer axis，在 bound GraphViewComputation 中规范化为关系层读取
许可：

```text
base relations + selected task-independent augmentation relation layers
```

LayerMode 不进入 GraphScopeDefinition，也不包含 population condition、train / validation / test
role、fold assignment、target selection、negative samples、Selector 或 features。允许读取某 layer
不表示查询公式必须实际读取它。不同 LayerModes 形成 sibling Envelope conditions，应在 model /
exporter 消费前完成适用 graph-aware diagnostics；身份完全相同时可以复用结果。

## Committed model-input graph / 已承诺模型输入图

**状态：Accepted semantic role；最终字段 / class 名未固定。**

Owning Pipeline 将某个 bound GraphView 固定为下游模型唯一认可的图成员输入。该承诺形成
Committed Scope Transition；完整 target sets 可以与更窄的 model-input graph 同时保存在
FoldTaskGraph artifact 中。

Exporter 只能物化这一既定图与 target sets，不能再暗中裁剪。

---

## PhysicalGraph / 物理事实图

**状态：Accepted。**

Biology-aware compilation 完成后形成的 record-grounded canonical fact graph。非法 identity、
无法路由的 relation 或无效 score 在 finalization 前被 owning Components 排除并写入 Audit。

进入 finalized PhysicalGraph 的 node / edge 不应在后续被重新判定为 biological invalid。孤立、
稀疏、hub 或模型不适配等 graph-aware 条件只影响下游研究 / 任务范围，不回写事实有效性。

同一次共同 compilation 只形成一个保存全部有效 canonical facts 的 PhysicalGraph 事实权威。
实验可以从它建立不同 population / relation-layer 条件的 sibling GraphWorldEnvelopes，再由 bound
GraphViews 在各 Envelope 内选择实际总体；故意不使用某类有效 facts 不产生第二套 PhysicalGraph
truth。

## Research Subgraph / 研究子图

**状态：Accepted。**

从 PhysicalGraph 选择、供一组正式实验共同使用的封闭研究范围。未选 physical facts 仍然有效，
不写成 drop `AuditFact`。

候选可以经过结构和 augmentation 条件检查，再由用户或 policy 选择并冻结。

## FrozenResearchGraph / 冻结研究图

**状态：Accepted。**

被选定 Research Subgraph 的自洽 Pipeline checkpoint，固定后续所有 folds 共享的 entity 与
canonical base-relation membership。

它还可以保存或引用候选选择所需的 task-independent augmentation layers、选择依据与 provenance。
Augmentation layers 不属于 frozen membership。

## Augmented Graph / 增强图

**状态：Descriptive term；不是必需独立 Pipeline artifact。**

更准确地指 relation-layer condition 允许读取的 augmentation relation layers 与相应
GraphWorldEnvelope。Task-independent layers 随 FrozenResearchGraph 保存；base 与
base-plus-augmentation 条件通过 sibling Envelopes 在同一冻结成员上比较。

Fold-specific 或 leakage-constrained augmentation 留在 per-fold Pipeline 作为 task-local delta。

## TaskGraph / 任务图

**状态：Accepted。**

面向具体 task / fold 的实验 artifact，组合 committed model-input graph、命名 train /
validation / test target RelationSets、negative samples、evaluation / pool scope、cold-start sets 和必要
manifest。

TaskGraph 不改变 PhysicalGraph facts 的有效性。Role 来自 owning PipelineResult 中的命名集合
位置与具体绑定，不从 GraphScopeDefinition 公式内容自动推断。Positive canonical relations 可以
由命名 target RelationSets 暴露；negative samples 必须来自显式 producer Computation。

## GraphScopeDefinition / 图范围定义

**状态：Accepted；取代 GraphViewDefinition 当前术语。**

可复用、只读、mode-independent 的正向图范围声明。它在 bound GraphWorldEnvelope 或输入
GraphView 上用 entity / relation selection clauses 声明当前可见总体；多条 clauses 可以形成 union，
没有被声明纳入的有效 facts 仍存在于上游数据世界，但不进入当前 View。选中的 relation 自动纳入
两个端点，显式 entity clauses 还负责保留孤立实体，共同形成完整 entity universe、relation
universe 与 endpoint closure。

Definition 不绑定具体 Data、GraphWorldEnvelope、LayerMode、fold、Context 或 backend payload，
也不创造 augmentation facts 或越过 Envelope。Definition 继承只是 authoring 复用，不自动建立
GraphViewComputation dependency；同一 Envelope 内需要恢复更宽成员时，必须回到仍包含相关 facts
的共同上游建立 sibling View；需要更大的最大视野时则切换 sibling Envelope。只返回 target
relations、局部主体集合、标量或 Audit facts 的查询定义不属于 GraphScopeDefinition。

Definition 定义的是“看哪部分图”，不是 GraphView 这个 value 的全部语义；应用 Definition 才是
Action，执行结果是 GraphView。`GraphViewDefinition` 是 ADR-032 之前的历史名称。具体语法与 API
尚未固定，完整决定见
[ADR-024](adr/024-graph-view-metric-formula-and-audit-query-boundary.md) 与
[ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md)，术语取代与当前边界见
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)。

## GraphViewComputation / 条件图 View 计算

**状态：Accepted conceptual computation；具体 API 未固定。**

把一个需要正式依赖、复用或恢复的 GraphViewExpression 与输入 graph-valued producer、
GraphWorldEnvelope condition、thin Context / dependencies 和其他行为条件绑定后形成的只读
Computation。其 Action 可以是应用 GraphScopeDefinition，也可以是 MetricFormula 中被提升的其他
graph-valued expression。它产生 GraphViewResult，并以自身 ComputationID 进入依赖 DAG；只有与
前序 View 共享同一规范 Envelope 时，结果才可相对上游 ScopeState 建立 preserving 或 narrowing
Query Scope Transition。

规范 Envelope 与 underlying graph / ontology contract 决定 Envelope allowed universe；规范
GraphScopeDefinition 或其他 graph-valued expression 在其内决定 View allowed content。执行后
GraphViewResult 报告 present content 与实际成员证据。Present content 支持 warning、empty /
zero / undefined / not-applicable 处置，不建立新的 Computation / Hub identity，也不默认改变
Pack topology。

## GraphView / 图统计总体

**状态：Accepted。**

类型化图表达式产生的 identity-neutral、端点闭合、只读图值和图统计总体。它完整提供当前 Graph
结构、entity universe 与 relation universe，可以供 MetricFormula、后续 GraphViewExpression 或
Component policy 使用，但不会自行推进主干，也不存在第二种“mainline View”类型。

持久化 GraphViewResult 仍然只读；是否物化不决定它是否被 downstream lineage 正式采纳。

`QueryView` 是 ADR-019 / ADR-023 阶段对普通只读 graph query result 的历史宽泛名称。当前设计
只把端点闭合的完整图总体称为 GraphView；普通 EntitySet / RelationSet、target set、标量和
Audit query result 不再属于 GraphView。

## GraphViewExpression / 图视图表达式

**状态：Accepted semantic expression category；不要求同名公共 class。**

任何返回类型仍为合法 GraphView 的类型化表达式节点。GraphScopeDefinition 应用于输入图、
MetricFormula 内尚未执行最终 value extraction 的图值前缀，以及其他保持 canonical identities、
同一 Envelope、endpoint closure 和 preserving / narrowing 的只读图操作都可以属于该类别。

GraphViewExpression 不自动取得 ComputationID。只有其结果需要被正式依赖、跨上层共享、独立恢复
或反复读取时，才提升为 GraphViewComputation。产生新节点或新关系 identity 的凝聚图、line graph
等不属于第一版 GraphViewExpression；它们作为未来 DerivedGraph 问题延后。完整决定见
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)。

## GraphOperator / GraphPredicate

**状态：Accepted conceptual vocabulary；具体 DSL 未固定。**

- `GraphPredicate`：声明主体或图结构必须满足的条件；
- `GraphOperator`：在明确输入与返回类型上执行集合、邻域或图结构操作。

它们属于查询与机械图计算能力，不拥有 Pipeline、Audit 或 task role 语义。MetricFormula 可以
调用已声明的 GraphOperator。GraphOperator 不能隐藏具体 identity、ontology-aware Selector 或
对 receiver universe 的 type / source / relation-layer 收窄；它可以在 Formula 固定的 graph-formal
attribute axis 上，以有类型不透明值推导评价主体或其他非图值数学局部。完整边界见 ADR-033。

## FoldPlan

**状态：Accepted。**

稳定的 `fold_key -> FoldTaskGraphPipelineComputationID` keyed
`ParallelComputationHub`。FoldPlan 只组织已经成立的 per-fold children，不执行 split、没有
Result / checkpoint，也不被 children 反向依赖。

跨 fold Metric 由 binder 先解析为明确的 per-fold GraphView ComputationIDs；Metric 不直接认识
FoldPlan。

## GraphViewSnapshot / GraphViewDelta

**状态：Historical / Deferred；不属于当前对象契约。**

ADR-015 曾用这组术语描述跨 View 观察与变化。当前 diagnostics 由 DiagnosticPack 组织
MetricResults；两个 Packs 的默认比较使用只读 `ComparisonProjection`。框架不根据 Metric 返回
类型自动生成 GraphViewDelta。未来可计算 Delta 必须显式声明主体对应、运算、缺失语义和 evidence
粒度，完整边界见 [ADR-030](adr/030-pack-projection-and-comparison-boundary.md)。

## RepairPolicy / RepairPlan

**状态：Deferred implementation concepts。**

Repair / prune Component 可以消费明确的 DiagnosticPackComputation 及其中的 Metric evidence
coordinate 作为 policy evidence，并产生新的主干 graph artifact。RepairPlan 记录采用的 policy、
影响对象和 evidence producer IDs，但不反向引用后置 terminal Diagnostics。

---

## Processor

**状态：Accepted source-facing role。**

把外部数据源翻译为由 HelixPipe 规范词汇表达的 canonical facts 的 source-facing Component
family。Processor 拥有来源特定 parsing / normalization 与相应 Audit 责任，但不重新拥有 Ontology
Registry、IDMapper、split、diagnostics 或 exporter 语义。Processor 与 Exporter 分别是进入和离开
同一 HelixPipe semantic core 的 author-aware 边界，完整规则见
[ADR-035](adr/035-canonical-result-vocabulary-and-processor-exporter-flow.md)。

## Entity Enrichment Provider

**状态：Accepted extension responsibility；通用协议尚未实现。**

为 entity 补充外部属性的 provider，例如 molecule SMILES、protein sequence 或 disease ontology
信息。Provider 必须保留来源、版本、cache / failure evidence；当前 `StructureProvider` 是 DTI
reference 实现，不定义通用边界。

---

## AuditLedger / 审计账本

**状态：Accepted。**

Root run orchestrator 拥有的 append-only run-level fact container。Standalone Pipeline 可以建立
local ledger；Pipeline 拥有 append points / segments；Component 只返回 facts，不持有或修改 ledger。

Ledger 保存扁平 `AuditFact` 与必要 run metadata，不保存固定 summary tree。

## Audit Context / 审计坐标

**状态：Accepted。**

`AuditPipelineContext`、`AuditStepContext` 与 `AuditComponentContext` 是不可变坐标 helper，表达
data layer、pipeline、step、component 和可选 fold 等位置。它们不是运行状态容器，也不拥有
AuditLedger。

## AuditFact / 审计事实

**状态：Accepted。**

Owning Component 对一个可定位 entity / relation record 产生的 record-level evidence。它不是日志、
summary 或 graph-health observation。

核心结构：

```text
context
subject_selector
event
metadata
```

- `subject_selector` 直接使用 `EntitySelector | RelationSelector`；
- `event_type` 可用于有限的跨 Component 查询；
- `event_code` / `condition_code` 默认保持 component-local；
- 稳定结构化证据进入 event detail；
- 尚未稳定的局部上下文才进入 `AuditFact.metadata`。

Counts、samples、tables 和 reports 都是 AuditFact projection，不是第二事实来源。完整决定见
[ADR-021](adr/021-audit-fact-ledger-and-projection-boundary.md)。

## AuditQuery

**状态：Accepted capability boundary；完整 API 未实现。**

读取 AuditLedger facts、必要 run metadata 与 provenance 的只读查询框架。它与 graph-facing View
可以共享 Selector 编译、组合与 backend mechanics，但查询对象和解释仍由 biology-aware 决定。
AuditQuery 可以按具体 identity 追问 record 命运；Audit facts 不要求 endpoint closure，也不产生
Query Scope Transition。

## Audit query recipe / AuditProjection

**状态：Deferred convenience definitions。**

- 可保存、复用和覆盖的 Audit 查询定义；最终对象名延后；
- `AuditProjection`：Recipe / query 执行后的 counts、tables、samples 或 report blocks。

Recipe 与 Projection 都不保存新的事实，也不进入 data-changing mainline。

## Diagnostics

**状态：Accepted。**

以 GraphViews 与 Metrics 为主体，最终停在 observation results 的只读 workflow。Diagnostics 可以
通过 DiagnosticPack 的正式 Metric / Hub evidence 结构以及完整 typed Computation ancestry 组织
MetricResults、warnings、tables、plots 和 drill-down，但不建立 data-changing mainline，也不追加
data-change `AuditFact`。

判断边界看终点：Metric 若被 Component 消费并据此改变主干，它是 policy evidence；只有最终停在
观察结果的工作流才是 terminal Diagnostics。

## Metric / Diagnostic Metric

**状态：Accepted。**

产生一份独立有效统计证据的最小只读语义单位，也是
`MetricFormula -> MetricComputation -> MetricResult` 对象族的口语总称。Graph / task Metric 从
已完成 biology -> canonical graph 编译的 nodes / edges 开始，通过 MetricComputation 绑定的
GraphView 读取数据，不在 RelationRecord、ResolvedEdge 和 topology edge 层级间自行切换。

同一 MetricFormula 既可以用于 terminal Diagnostics，也可以被 Component 作为 policy evidence
消费；不建立两套 Metric 系统。MetricFormula 是 Metric 的内部 Action，不新增独立
FormulaComputation。

## MetricFormula

**状态：Accepted conceptual contract；具体 API 未固定。**

`MetricFormula` 是与具体 Data 和 GraphViewComputation binding 解耦、可独立识别并通常通过
RegisteredFormula 注册复用的统计图算法 Action。它声明一个形式 GraphView receiver，只认识不带
具体 ontology 角色的 graph-aware 基础结构、参数、由图结构 / 集合 / 标量运算与 GraphOperators
组成的纯表达式，以及预先固定的有序返回签名和 empty / zero / undefined / not-applicable 语义。

Formula 不绑定或认识具体 GraphView、LayerMode、scope、fold、ontology、主体 identity、source 或
backend。缩小 graph operator 可读 entity / relation universe 的条件由上游 GraphScopeDefinition
或其他 graph-valued preparation expression 形成 input View。Formula 可以在固定 graph-formal
attribute axis 上接受 application 绑定的有类型不透明值，并用它推导评价主体或其他非图值数学
局部；它不能据此解释具体 PPI / DTI 名称、隐藏 scope 变化或把集合 payload 反向构造成 GraphView。
Formula 不把上游 MetricResult、Mapping、Partition、EntitySet 或 RelationSet producer 当作自由
receiver，也不调用另一个 Formula。

一个 Formula 的有序返回共同形成一个主要输出，不形成 named Result DAG nodes。第一版只要求
基础结构检查与扁平返回，不固定完整类型系统、嵌套结果或具体 DSL。ADR-028 的 `universe`
仍可作为未来表面关键词候选，但当前语义要求 Formula 声明且仅声明一个形式 GraphView receiver，
每次 MetricComputation application 再绑定一个实际 input GraphView；不再允许没有形式图 receiver
的 value-only Formula。历史决定见
[ADR-028](adr/028-metric-formula-registration-and-runtime-binding.md)，当前边界见
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 与
[ADR-033](adr/033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md)。

## FormulaDescription

**状态：Accepted conceptual contract；具体模板 API 未固定。**

MetricFormula 的 author-aware 人类解释契约。它为 Formula 整体、输入 GraphView 空位、参数和
有序结果提供开放的名称、说明或文字模板，不进入数学计算 identity。计算端不需要它执行
Formula；呈现端结合它与实际 binding 解释结果。

## RegisteredFormula

**状态：Accepted conceptual contract；具体 registry 与模板 API 未固定。**

由 `MetricFormula + FormulaDescription` 组成的 author-aware 公共注册单位。框架不预设
`reference_graph`、`evaluated_relations` 等科研角色词表；Formula 作者负责解释局部参照总体和
结果含义，呈现层只替换实际 binding 的易读名称。

同一个 MetricFormula 可以拥有多个 RegisteredFormula。标题、说明、模板和本次应用名称属于
authoring / presentation metadata，不改变数学计算 identity；变量或结果公共名称的变化可以是
authoring compatibility change，但不要求重算。

## MetricComputation

**状态：Accepted conceptual contract；具体 binding API 未固定。**

普通 MetricComputation 是把 MetricFormula 与唯一 input GraphViewComputationID、规范化参数、
thin Context / dependencies 和行为条件绑定后的最小有效只读统计 Computation。Pack 可以先从 root
View 形成 Formula 所需的 preserving / narrowing input View，再进行 Formula binding。
MetricComputation 不依赖 ResultID、storage path、展示名称或外层 Pack membership。

Binding 只连接、检查和规范化，不执行 Data、枚举成员、隐藏范围选择 / 方向转换 / identity
对齐，也不根据实际 payload 改写 Formula。MetricComputation 只直接看到自己的 input
GraphViewComputationID；该 View 的上游 graph producer、Pack root、Factory 来源、兄弟 Views 与
无关 Metrics 只保留在 Pack authoring 或传递 ancestry 中，不摊平为 Metric 的直接知识。

Metric 不认识 Pipeline stage、FoldPlan、知名 View 名称、DataFrame 或 storage backend。
MetricComputationID 用于 Pack 内依赖、失效、复用与下钻；Pack 外部默认依赖
DiagnosticPackComputationID。Pack root View、immediate View dependency 与 graph-rooted Formula
的完整决定见 [ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md) 与
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)。

静态声明的 Partition-mapped Formula application 也可以整体形成一个 Metric computation。它依赖
source MetricComputationID，以 typed Partition return coordinate 作为 Action 内的动态评价轴；实际
groups 只形成一个 keyed MetricResult 内的坐标，不形成动态 MetricComputations。完整决定见
[ADR-034](adr/034-result-rooted-replay-and-partition-mapped-formula-application.md)。

## MetricResult / Metric 结果

**状态：Accepted。**

由 MetricComputationID 索引，并关联实际 input GraphView、Formula、有序返回签名、参数、typed
subject kind、identity space 与表达谱系的 Pack 内只读计算产物。它可以保存或引用一个主要输出
中的有序结果项、node-level / edge-level values、完整 member sets、partitions 与明确的 zero /
undefined / not-applicable disposition，支持下钻和组合。

每个评价主体都必须获得值、分类、membership、零值或带原因的未定义 / 不适用结果。Summary、
table、plot、sample 和 report 都是该丰富结果的薄 projection，不能为了默认展示裁剪基底证据。

Pack 外部消费者依赖 DiagnosticPackComputationID，并通过 `MetricComputationID + Formula ordered
return position` 定位 Pack 内 evidence。完整输入图由 MetricComputation ancestry 中的
GraphViewComputationID 锁定和恢复，不在每个 MetricResult 中重复复制。任何未来逐主体跨
identity-space 运算必须通过显式 canonical identity 映射；当前 ComparisonProjection 不执行这种
对齐。Metric 内部 group ID 只在本次 run 内稳定。

每个 MetricResult 都具有 Graph Anchor，可以沿冻结的类型化表达树和 Computation ancestry 回到
Formula application、输入 GraphView、内部表达式坐标与完整计算路径；这不表示 Scalar、Set、
Mapping 或 Partition payload 本身可以直接变成图。完整规则见下面的 Graph Anchor 与 ADR-032。

Partition-mapped application 的 MetricResult 可以具有运行时才出现的 typed group axis。该 axis
完整覆盖 source Partition groups，每个 group 获得 Formula ordered result 或明确处置；group-local
coordinates 不是独立 Computation、Result artifact 或 Pack children。

## ConnectivityPartition / ConnectivityGroup / 连通划分与连通组

**状态：Accepted conceptual vocabulary；具体 operator 与结果 API 未固定。**

`ConnectivityPartition` 是 graph-rooted connectivity partitioning 在明确 traversal 下对 input
GraphView 完整 entity universe 产生的互斥完整 Partition；每个 entity 恰好属于一个
`ConnectivityGroup`，孤立 entity 形成单成员 group，空图产生合法空划分。公共架构语言不用
graph-theory `component` 指称这些结果，以免与 HelixPipe 架构 `Component` 混淆。具体 operator
名称、DSL 与结果 API 未固定。

完整 ConnectivityPartition 是 Metric evidence。group count、size、最大 group、比例、排序与 top-k
属于 Result Algebra / Projection 读取；group 下钻沿 Graph Anchor 重放原 Formula 和 input GraphView，
不从 Partition payload 猜测局部图。Formula 边界见
[ADR-033](adr/033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md)，完整科研口径见
[`graph_diagnostics.md`](notes/design/graph_diagnostics.md)。需要把同一个
Formula 应用于每个实际 ConnectivityGroup 时，使用 ADR-034 的 Partition-mapped application，
不使用动态 Factory 或 wrapper Formula。

## Result-rooted replay / 结果根植重放

**状态：Accepted conceptual contract；具体 operator、coordinate 与 query API 未固定。**

任意 MetricResult leaf 通过完整 result coordinate 和 Graph Anchor 找到唯一最近的 graph-valued
ancestor，回到最近 checkpoint 并沿冻结表达与 producer ancestry 前向重放，恢复准确 GraphView。
随后以 evidence-indexed select 查询直接 subjects，并以显式 context select 查询 incident、induced、
N-hop、path witness 或其他图上下文。

Nearest graph replay 只恢复已有图值，不从 Scalar、Set、Mapping、Partition 或 group payload 发明
局部 GraphView，也不默认越过最近图节点读取更早、更宽的 graph ancestor。已知 evidence 可以成为
selection condition，但这不取代产生它的 Formula / GraphOperator 数学语义。完整决定见
[ADR-034](adr/034-result-rooted-replay-and-partition-mapped-formula-application.md)。

## Graph Anchor / 图锚点

**状态：Accepted conceptual contract；具体 source mapping 与 replay coordinate 未固定。**

Result 沿冻结类型化表达树和 Computation ancestry 准确定位其 Formula application、输入
GraphView、内部表达式坐标与完整计算路径的能力。所有 MetricResults，包括 Scalar，都具有图
锚点；引擎可以重新执行产生它们的任意内部表达式，图锚定不要求 payload 本身是一张图。

下钻先从 Result coordinate 定位 bound Formula、输入 GraphView、所需内部表达式与最近可恢复
checkpoint，再沿原 Computation dependencies 和冻结表达式前向重新执行。不得从 Set / Partition
payload 猜测 induced subgraph。Partition group 下钻在同一次重放中重新求得 group membership 与
原图上下文；若请求局部 View，还必须应用显式 context condition 决定关系语义。作者和用户不需要
预先保存额外图值分支。Scalar 同样可以重放完整计算并查看输入图与图值中间状态，但 scalar
payload 本身不被反向猜测成新的局部子图。完整决定见
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 与
[ADR-034](adr/034-result-rooted-replay-and-partition-mapped-formula-application.md)。

## Partition-mapped Formula application / 按 Partition 映射的 Formula 应用

**状态：Accepted application-level contract；具体语法、IR 与执行协议未固定。**

运行前声明的 application-level 组合节点：它以 producer MetricComputationID 的 typed Partition
return coordinate 为动态 axis，为每个运行时 group 执行同一个 group binding / context expression
和 MetricFormula。它不是 Formula、Factory、Hub 或动态 Pack expansion；整个 application 形成一个
Metric computation 与一个动态 keyed MetricResult。

Per-group graph expressions 和 Formula executions 保持为该 Action 内部节点 / execution shards，
没有独立 ComputationID 或 Hub membership。只有静态 graph-valued expression 真正成为另一个正式
Metric receiver 时，编译器才按 ADR-032 自动 promotion。完整决定见
[ADR-034](adr/034-result-rooted-replay-and-partition-mapped-formula-application.md)。

## Result Algebra / 结果代数

**状态：Accepted typed read capability；具体 operator catalog 与 API 未固定。**

Result 基础类型自带的标准、有类型读取运算，例如标量读取、计数、简单聚合、排序和集合交并。
Projection 可以调用这些运算读取既有 evidence；它们继承输入 Result 的 Graph Anchor 与 provenance，
但不重新执行 Formula，也不为每次 accessor / aggregation 建立新的 Formula、MetricComputation 或
MetricResult。

Result Algebra 不能改变科研总体、分母、方向、missing 语义或 identity alignment，也不能接受
任意 renderer lambda 形成隐藏算法。需要新的图统计算法或独立科研解释时，应在运行前声明
Metric；跨 Pack Delta 继续要求显式科研语义。完整决定见
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)。

## Diagnostic Factory / Metric Factory

**状态：Accepted authoring convenience；具体接口未固定。**

Pack 编写阶段可使用的参数化枚举策略 / 语法糖。Factory 在运行前根据具体 Pack root GraphView
的符号 allowed-content contract、作者指定的 RegisteredFormulas、图值准备规则与枚举参数，在
同一 Envelope 内展开为零个或多个规范 MetricComputations 及其 preserving / narrowing
GraphViewExpressions。它不能读取 present payload、切换 Envelope，也不是 Computation、Hub child、
Result owner、Metric 位置或 Comparison pairing identity。

Factory 展开后从规范 Pack 中消失；多个 Factories 与显式 Metric 声明形成完整类型化表达树，再
按规范 GraphView / Metric identity 自动共享提升后的 Computations。必须保存展开后的规范语义，
不能只保存 Factory 调用。Factory 名称、顺序和路径最多属于非行为性 authoring provenance，不
进入计算 identity。对一个 Formula 的多个合法 attribute values 做 `for each` 也属于这种静态展开，
不建立只负责循环、调用和收集的外层 Formula。完整决定见
[ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md) 与
[ADR-032](adr/032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 及
[ADR-033](adr/033-metric-formula-evaluation-subject-and-complete-receiver-boundary.md)。

运行后 `Partition -> for each group -> Formula` 不属于 Factory；它由一个运行前冻结、运行时只展开
Result axis 的 Partition-mapped Formula application 承担，见
[ADR-034](adr/034-result-rooted-replay-and-partition-mapped-formula-application.md)。

## DiagnosticPack

**状态：Accepted conceptual contract；具体 authoring、result 与执行 API 未固定。**

面向某类 diagnostics target、以正式 Metric evidence 与同域 ComputationHubs 形成的根级组合
Computation。它是 diagnostics 默认公共执行、依赖、checkpoint 与读取边界，结构上对应数据处理
侧 Pipeline；单 Metric Pack 合法。默认 summary、projection、report 与查询从 Pack 开始，用户
需要不同 Metric 子集时声明新 Pack。

可复用 Pack 声明可以显式声明 Metrics 或使用零个、一个、多个 Factories；每个具体
DiagnosticPackComputation 先绑定唯一 root GraphViewComputation。Root View 已经固定 Envelope、
最大实际 scope 与 allowed-content contract；Pack 内 derived Views 只能沿同一 Envelope preserving /
narrowing。规范化后 Pack 保存 root GraphViewComputationID、完整类型化表达 source mapping、
提升后的 GraphView / Metric Computation ancestry 与正式 Metric / Hub evidence 结构，不再拥有
Factory。Pack Hub 仍只组织 MetricComputations / nested same-domain Hubs；
GraphViewComputations 作为 Pack / Metric Data dependencies，不混入 Hub children。完整 ancestry
可以包含预先声明的 Metric -> GraphView -> Metric 链。

同一 Pack 声明可以分别绑定不同 sibling root Views，形成不同 DiagnosticPackComputations；一次
具体 Pack 计算不能包含多个 Envelope branches。跨 Envelope 证据由这些 Packs 通过
ComparisonProjection 并列。

Pack 内 MetricComputationIDs 仍用于计算复用、失效与下钻；相同 bindings 和真实因果依赖可以被
多个 Packs 复用。Pack 必须保证全部 Metric evidence 及其 bound universe 可读取或确定性恢复，但
后端是否按 Metric 分别缓存、持久化或共享载荷属于物理策略。Pack 不定义新的事实层、Audit query
系统或统一 graph-health score。完整决定见
[ADR-029](adr/029-metric-pack-and-domain-scoped-computation-composition.md) 与
[ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md)。

## Pack Projection

**状态：Accepted conceptual contract；具体读取与呈现 API 未固定。**

从 Pack result 通过 `MetricComputationID + Formula ordered return position` 定位已有 evidence，并
结合 FormulaDescription、实际 bindings 与实验说明读取。Projection 可以调用已注册 Result
Algebra 形成 summary、table、排序、分页或其他读取形态，但不重新执行 Formula，不改变总体、
分母、方向、missing 或主体对应，也不产生新的 Computation、MetricResult 或事实。若读取需要
新图算法或独立科研证据，应声明 Pack 内 Metric。

Factory 路径、章节、显示顺序和应用别名不属于计算 coordinate。Projection 可以注入 presentation
metadata，并在不同读取上下文中多次呈现同一个 MetricResult，而不复制 Pack membership。

## ComparisonProjection

**状态：Accepted conceptual contract；具体 pairing 与呈现 API 未固定。**

在明确 experiment comparison coordinate 上并列读取两个 Pack results 的元 Projection。
默认自动配对要求两侧相同 MetricFormulaID、相同规范参数且候选关系唯一；同一 Formula 在任一
Pack 中绑定多个 Views 时，不按 Factory 路径、生成顺序或显示名称猜测。单边存在或无法唯一配对
的 Metric 分别呈现；需要时由 experiment-aware Comparison / presentation 显式声明左右
MetricComputation 对应。缺席不解释成零、空、未定义或不适用。

ComparisonProjection 不执行 Formula、不建立 Computation / Result、不自动对齐 identity spaces，
也不合并两侧主体级 evidence。每侧下钻仍回到自己的 Pack。可计算 Comparison / Delta 明确延后，
完整决定见 [ADR-030](adr/030-pack-projection-and-comparison-boundary.md) 与
[ADR-031](adr/031-positive-graph-view-factory-expansion-and-pack-boundary.md)。

## DiagnosticReport

**状态：Deferred presentation result。**

组织 diagnostics metadata、MetricResults、warnings、plots、artifact references 与可选 Audit
projections 的读取面。正式 finding / executive-summary schema 尚未固定；renderer 需求不能反向
定义 MetricResult 或 AuditFact。

---

## Retired audit vocabulary / 已退役审计术语

以下名称只用于识别旧代码或历史文档，不得恢复为当前事实层或兼容主线：

- `AuditStepSummary`：已退役；step overview 由 AuditFact projection 生成。
- `AuditComponentSummary`：已退役；Component 直接返回 data 与 record-level AuditFacts。
- `AuditTrail`：已退役；由 append-only `AuditLedger` 取代。
- `DropEvent`：已退役；drop evidence 是 AuditFact，counts 是 projection。
- `DropReasonSpec`：已退役；当前不建立独立 registry，稳定机器码由 component-scoped event /
  condition / detail contract 拥有。
- `AuditCollector`：已退役；不再从 rejected side table 构造 summary 事实。
- `AuditWarning`：已退役为独立事实对象；warning 属于 Diagnostics / projection evidence。

历史 schema、迁移背景和旧字段保留在 Git 与
[ADR-021](adr/021-audit-fact-ledger-and-projection-boundary.md)，不在 glossary 重复维护。
