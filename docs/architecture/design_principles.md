# HelixPipe Design Principles

> 本文件记录跨 ADR 反复出现的设计原则。它不替代 [`glossary.md`](../glossary.md)、ADR 或
> [`project_structure.md`](../project_structure.md)；它的作用是帮助维护者和 agent 理解为什么 HelixPipe
> 经常选择更严格的语义边界，而不是只追求短期实现方便。
>
> 每条编号原则必须包含 `Awareness Derivation`，明确 semantic authority、原生问题和直接推导；
> supporting awareness 只在它确实改变推导时列出。无法完成这项推导的条目，应先检查它是否只是
> 实现偏好、是否缺少根动机，或当前 awareness 模型是否仍有缺口。

## 使用方式

会改变科研对象、实验可见世界、解释责任、依赖身份或复现边界的设计，先按
[`awareness_model.md`](awareness_model.md) 确定主导 awareness、原生观察对象和用户问题，再使用
本文件判断哪些跨决定原则必须保持。这里不重复 awareness 之间的关系、生命周期切换、显露规则
或术语定义。

每条原则只保存其跨 ADR 仍然成立的规则、直接推导、常见错误和少量当前例子。具体决定的完整
问题与取舍仍由 ADR 保存；当前决定索引见 [`decision_map.md`](decision_map.md)。

## 1. Boundary Design Should Make Misuse Uninteresting

**Rule:** 通过正确拆分对象、责任和坐标，让错误的跨边界查询、复用或聚合自然失去统计意义。

### Awareness Derivation

- Semantic authority: biology-aware
- Supporting: experiment-aware
- Native question: 两个看似相同的记录、事件或统计，是否描述同一种具体科研事实？
- Derivation: 事实必须连同 subject、责任来源和实验坐标解释；若跨边界组合会丢掉这些条件，
  架构就不应让该组合看起来像默认成立的科研指标。

### What It Means In HelixPipe

HelixPipe 不只依赖文档提醒用户“不要误用”。更理想的状态是：当 step、component、
event、graph view 和 exporter 边界被拆对后，跨这些边界做粗暴聚合本身就很难产生有意义的
科学解释。

例如，`event_code` 默认是 component-local。若用户跨 step 或跨 component 聚合同名
`event_code`，通常不应得到一个可直接解释的指标。更合理的跨边界查询应基于
`event_type`、context、subject selector 或显式 projection grouping。

### Common Wrong Move

- 把 `event_code` 设计成全局 ontology，导致不同 component 被迫共享看似相同、实则语义不同的 code。
- 为了方便 dashboard，把多个 step 的局部 summary 强行合并成一个全局统计口径。
- 在 exporter 或 diagnostics 中重新解释 record 生命周期，而不是回到拥有该责任的 component audit。

### Current Examples

- ADR-021: `AuditFact` 使用 `context + subject_selector + event + metadata`。
- ADR-016: event spec 是 component-scoped，用户自定义 grouping 只属于 projection 层。
- ADR-015: task/fold-local view 不回写 physical graph facts。

---

## 2. Rich Facts, Thin Projections

**Rule:** 底层事实应尽量丰富、可查询；中层 summary 和 report 应保持薄 projection。

### Awareness Derivation

- Semantic authority: biology-aware
- Supporting: computation-aware
- Native question: 一条具体 record 经历了什么，与用户现在想怎样汇总它，是否是同一事实？
- Derivation: record 命运是稳定事实，summary 只是对事实的观察；因此 Fact 必须独立成立，
  projection 只能单向读取，不能反向定义事实或 Computation 身份。

### What It Means In HelixPipe

当前审计接口以 component-authored `AuditFact` 和 run-level `AuditLedger` 为事实层。复杂业务证据
进入 `AuditFact.event.detail`，未稳定信息才进入 `AuditFact.metadata`。counts、samples、tables
和 report 都是 facts 加必要 run metadata 的只读 projection。旧 `AuditStepSummary`、
`AuditComponentSummary`、`AuditTrail`、`DropEvent` 和 `AuditCollector` 已从实现主线删除。

更进一步说，summary 不应长期作为流程内原生对象定义 audit 语义。Pipeline、step 和
component 的核心职责是产生领域数据、artifacts 和 record-level `AuditFact`；summary
应被理解为流程外、框架内的自动化 AuditQuery recipe / projection 结果，类似 SQL view 或
materialized query result。这样事实层保持扁平、稳定、可重放，用户和框架通过 AuditQuery API
决定如何观察、聚合和展示这些事实。

### Common Wrong Move

- 为每个 step 在 summary 顶层新增专属字段。
- 把稳定业务证据塞进自由 metadata，导致 AuditQuery API 无法可靠查询。
- 把 report renderer 里的展示需求反向塑造成事实层 schema。
- 让 component / step 自己拥有不可替换的 summary 语义，而不是只写 facts 并交给
  AuditQuery projection。

### Current Examples

- Molecule property filtering 的 failed criteria 应成为 event detail，而不是 summary 顶层字段。
- `drop_reason_counts` 是常用 projection，不是唯一事实来源。
- 旧 `AuditStepSummary` / `AuditComponentSummary` 是已经删除的历史 projection 结构，
  不是当前事实层，也不是长期兼容 API。

---

## 3. Component Owns The Auditable Action

**Rule:** 复用完整 auditable action，谨慎复用 action 内部的 policy helper。

### Awareness Derivation

- Semantic authority: biology-aware
- Supporting: computation-aware
- Native question: 谁能够对一条 record 为什么被保留、改变或排除作出完整解释？
- Derivation: 只有同时拥有 policy 与 execution 的完整 Action 知道 record 命运为何改变；
  因此 Audit ownership 和可复用 Computation 边界都必须停在 owning Component。

### What It Means In HelixPipe

Component 不是纯 executor。它可以包含 policy computation、policy artifact 和 execution，
并对最终 audit 语义负责。若另一个调用方需要相同行为，应优先复用或扩展完整 component /
action，而不是把内部 policy builder 抽出去给多个 executor 共享。

### Common Wrong Move

- 把 `*_policy.py` 当成自由 helper 在不同 action 之间 import。
- 让 policy computation 单独成为 component，制造“只思考不行动”的 audit unit。
- 让 capability 理解 `FilteringConfig`、source policy 或 component audit 语义。

### Current Examples

- Molecule filtering 使用 component 内部 source-aware criteria policy + mechanical evaluator capability。
- Task graph 中的 fold 角色与可见性分配应由一个完整 action 负责。该 action 内部可以执行
  多个相互约束的 View 查询，但这些只读查询不需要被拆成多个级联 component。

---

## 4. Record Semantics Come Before Graph Artifact Semantics

**Rule:** Audit 系统首先解释 entity record 和 relation record 的命运；graph layer 是受控投影和视图语境。

### Awareness Derivation

- Semantic authority: biology-aware
- Native question: 用户是否在追问一条已经进入处理过程的具体 record 为什么没有成为
  canonical fact，或为什么被实质改变？
- Derivation: 只有这种具体身份与命运问题需要 record-level Audit 上浮；graph/task 层的范围、
  可见性和结构问题应留在各自的 View、Metric、manifest 与 provenance 中。

### What It Means In HelixPipe

`data_layer` 在 audit context 中表示当前 awareness / pipeline concern 的主导语境，不表示
`AuditFact` 自己必须看见 graph edge 或 artifact。v0 的 `subject_selector` 应描述 entity
record 或 relation record，并且直接使用 `EntitySelector | RelationSelector`，不额外套
subject wrapper。若未来需要 artifact-level diagnostics run metadata，应走 diagnostics/report
metadata 或专门的 projection，而不是把所有东西都升格为 AuditFact subject。

Selector 也不应有兜底 metadata。它描述的是框架应能稳定理解的 biological subject，而不是
component-local 扩展面。稳定选择字段应该结构化；缺字段是数据/schema 问题，不是允许各
component 自由定义 selector metadata 的理由。

### Common Wrong Move

- 把 relation record、resolved edge、task label edge 都混成 audit subject 的不同本体类别。
- 为 relation selector 引入以 row id / graph edge id 为核心的身份模型，而不是从两端 entity、relation type 和 source / evidence 解释它。
- 给 selector 加自由 metadata 字段，导致同一类 entity / relation 的选择语义由不同 component 临时定义。
- 在 task graph 阶段把 fold-local task projection 或 model-input scope 决策回写成 physical graph
  validity。
- 把 graph artifact metadata 当成 record-level audit fact。

### Current Examples

- ADR-015: PhysicalGraph 是 factual base，TaskGraph 表达 protocol / fold-conditioned view。
- ADR-021: `subject_selector` 不另起 `AuditSubject` schema。

---

## 5. Framework-Level Query Freedom, Not Step-Local Schema Freedom

**Rule:** 用户自由度应来自 awareness-specific query、selector、Formula 与 projection 的明确
责任边界，而不是每个 step 自己设计厚重中层结构，也不是让 MetricFormula 隐藏图算法可读总体的
变化。

### Awareness Derivation

- Semantic authority: computation-aware
- Supporting: biology-aware、graph-aware
- Native question: 如何让不同事实世界上的只读问题保持可声明、可组合和可重放，而不依赖
  某个 Step 的临时 schema？
- Derivation: 查询语义必须先以框架级 Definition 成立，再绑定具体 Data 与 Context 执行；
  各 awareness 只扩展合法查询对象和字段，不能各自创建不兼容的中层查询体系。

### What It Means In HelixPipe

Principle 2 已经规定 Fact -> Projection 的单向关系；本原则不再重新定义事实与观察结果的
边界，而是进一步规定：projection 的声明、组合与重放能力属于框架级 Query Definition，
不属于某个 Step 的临时 schema。

Step 和 component 可以声明自己拥有的 events 与 metadata 字段，但必须按事实层契约登记；
sample、grouping、summary 和 report 则属于 projection 配置或结果。AuditQuery API 可以提供
recipes、helper 和未来 DSL，但 component 不应通过自定义 query / summary schema 创造只有
自己能解释的中层对象。

框架级查询自由也必须有明确边界。`AuditQuery` 查询 record-level Audit facts，可以使用
identity-aware Selector；`GraphView` 则提供 identity-neutral、端点闭合的完整图统计总体。
普通 EntitySet / RelationSet、targets 和标量 query results 不冒充 GraphView。二者可以共享
Selector 编译、集合操作和 backend mechanics，但 awareness 决定合法对象与 identity policy。

MetricFormula 是匿名基础结构上的纯表达式，不包含具体 identity-aware Selector，也不绑定实际
GraphView。具体 GraphViewComputation 只在 MetricComputation 中绑定为唯一形式 receiver。改变
后续 graph operator 可读 entity / relation universe 的条件，必须先由 GraphScopeDefinition 或其他
graph-valued preparation expression 形成输入 View；Formula 不能隐藏这种 scope 变化。

不改变 receiver universe 的评价主体选择可以留在 Formula 内：Formula 预先声明固定的
graph-formal attribute axis，application 只绑定经过类型检查的不透明值，再从完整 receiver 推导
EntitySet、RelationSet 或其他非图值数学局部。Formula 不解释具体 ontology 名称，不按具体主体
identity 分支，也不把局部集合反向构造成 GraphView。Registry（注册表）与 Ontology（本体系统）
负责在注册或编译边界验证允许值和端点契约；RegisteredFormula 提供人类说明，但不改变计算
identity。

### Common Wrong Move

- 每个 step 自己发明一套 query/report 字段。
- 让普通用户直接面对底层 selector DSL，而没有 recipes。
- 把用户自定义 grouping 固化进基础 event 结构，而不是作为 projection 层配置。
- 允许没有基础研究子图或 Registry / Ontology 版本的全局取反查询。
- 让外部 preset 或便利布尔开关一直流入 component，由不同调用方各自解释。
- 让 MetricFormula 按具体主体 identity 分支，或用 type / source 条件隐藏 graph operator 可读总体
  的收窄。
- 把 Formula-local 评价主体集合误当作新的 GraphView，或从集合 payload 反向推断方向、关系层与
  endpoint closure。
- 把 AuditFact query、target RelationSet 与闭合图总体都命名为 View。

### Current Examples

- `fact_selector = context selector + subject selector + event selector`。
- 普通用户入口应是 dropped records、warnings、leakage blocks、fold assignments 等 recipes。
- ADR-024 / ADR-028 / ADR-033: `AuditQuery` 与 `GraphView` 共享 query compiler 和 backend
  mechanics，但 GraphView 只表示闭合图总体；MetricFormula 不绑定实际 GraphView 或具体 identity。
  范围收窄先形成输入 View，Formula-local selection 只在完整 receiver 内定义评价主体。

---

## 6. Compatibility And Compensation Are Not Core Semantics

**Rule:** 兼容层、用户自定义 grouping 和跨边界聚合可以存在，但不应反向定义核心事实模型。

### Awareness Derivation

- Semantic authority: biology-aware
- Supporting: computation-aware
- Native question: 某个分类究竟是 record 的稳定领域事实，还是为了当前展示而采用的便利分组？
- Derivation: 只有前者进入事实语义；兼容、grouping 和跨边界聚合属于后置 projection，
  不能反向改变 Fact schema 或其 producer Computation。

### What It Means In HelixPipe

有些聚合是特殊分析，有些是对历史设计或组件拆分不够理想的补偿。它们可以在 projection /
view 层显式配置，但不应为了它们在 `AuditEvent` 基础结构中加入默认 `event_family` 或全局
event class。

### Common Wrong Move

- 因为一个 dashboard 需要跨 component 展示，就把 event taxonomy 做成全局稳定层。
- 为了保留旧接口，把 legacy aggregate projection 当作未来事实层继续扩展。
- 把“用户偶尔想一起看”误认为“框架核心语义上同类”。

### Current Examples

- `DropEvent` 是 legacy aggregate projection，不是 `AuditFact`。
- `event_family` 不进入 v0 event；用户 grouping 属于 projection 层。

---

## 7. Logical Semantics Before Physical Materialization / 逻辑语义先于物理储存

**Rule:** 先用不可变 Computation lineage 定义领域对象的身份、来源、数据世界派生与可见范围，
再决定它以表、索引、差异记录还是 checkpoint 的形式储存或执行；不要用原地删除底层数据表达
后续实验可见性。

### Awareness Derivation

- Semantic authority: computation-aware
- Native question: 当前 Computation 是派生了新的数据世界，还是只改变了后续可以看见哪些既有
  facts；这一关系由逻辑依赖决定，还是由本次物理载荷决定？
- Derivation: 逻辑语义必须在执行前成立，因此 Result、表、checkpoint 和 storage handle
  只能绑定既有 Computation，不能反向成为身份或依赖节点；后续范围变化也不应通过破坏上游
  数据来表达。

### What It Means In HelixPipe

Physical Graph、Frozen Research Graph 和 per-fold TaskGraph 是逻辑上可区分、可重建的实验产物；
`GraphScopeDefinition` 是可复用图范围声明，`FoldPlan` 是无 Result 的并行依赖 Hub。它们都不要求
对应固定的 Python class、DataFrame 或数据库表，但三者不能被混成同一类可物化 artifact。

Data-affecting Component / Pipeline 根据完整 Action / Policy 产生新的 Data World Derivation，
而不是原地改写此前的数据世界。Biology -> canonical graph compilation 可以决定具体 record /
entity / relation 的命运；owning Component 因而返回相应 AuditFact，使未进入新世界或被实质
改变的对象仍可从 source 与 provenance 追溯。

Canonical facts 成立后，研究子图选择、fold projection 和 model-input narrowing 若只是在既有
有效 facts 中改变当前 lineage 的可见总体，应表达为 Query / Committed Scope Transition，而不是
再次删除或否定这些 facts，也不写成 drop AuditFact。Query transition 保持只读；owning
Component / Pipeline 正式采用结果范围时才形成 committed transition。两者都需要精确 membership
或等价 provenance，但只有数据内容确实被形成、改变或新增时才产生新的 Data World Derivation。

Augmentation facts 是新的 derived content，因此从共同 producer 建立 sibling data world；
LayerMode 只决定 bound GraphView 在该 world 中可以读取哪些既有 relation layers，不把可见性
差异重新解释成原地增删数据。

绑定具体 Data 与 Context 后的 `GraphViewComputation` 才可以执行、缓存或物化 Result；
`GraphScopeDefinition` 本身不执行。FoldPlan 只以 keyed mapping 引用已经成立的 per-fold
PipelineComputationID。无论选择哪种后端形式，系统都必须保留 producer identity、Definition、
Registry / Ontology 版本和必要来源链路，使同一实验语义能够被重放和比较。

### Common Wrong Move

- 因为当前使用 DataFrame，就把图状态身份等同于某个内存变量或列布局。
- 因为某个 View 被物化成表，就把它重新解释为新的全局物理事实。
- 通过删除物理图数据表达 fold 局部不可见、采样未选中或模型阶段差异。
- 把正常 research-scope selection 或 fold projection 写成 drop AuditFact。
- 让不同后端自行猜测关系身份、取反全集或 View 组合语义。

### Current Examples

- ADR-015: Physical Graph 保存共享事实底座，task / fold 局部决定不回写全局有效性。
- ADR-019: View 定义与后端执行分离；图状态逻辑身份不绑定表、DataFrame 或 checkpoint 形式。
- ADR-022 / ADR-023: augmentation 使用 sibling data worlds；scope transition 表达既有有效
  members 的可见范围，不把未选成员重新解释成无效 facts。

---

## 8. Convenience Declarations Compile Into Immutable Plans / 便利声明必须编译为不可变计划

**Rule:** 用户可以使用模板、preset、YAML 和便利开关，但框架执行前必须把它们展开为
不可变、可检查、可解释和可重放的核心计划。

### Awareness Derivation

- Semantic authority: computation-aware
- Supporting: experiment-aware
- Native question: 用户的便利声明是否已经完整确定本次实验真正会执行的 policy、scope 和条件？
- Derivation: 实验语义只有在声明被规范化为不可变 Definition / Plan 后才能绑定为
  Computation；否则 executor 会在运行时重新解释 protocol，破坏比较与复现。

### What It Means In HelixPipe

外部实验协议是面向用户的声明接口，不是内部 component 长期共同解释的隐式配置。CV preset、
默认 pipeline 和少量布尔开关应先经过规范化、冲突检查和 dry-run（只预览、不提交），再生成
明确的 split assignment、LayerMode、FoldTaskGraphPipelineDefinition 与 per-fold computations，
最后由 FoldPlan 组织 children。后续 component 不重新解释 CV 名称或原始 YAML。

不可变不表示计划之间不能演进。用户确认预览、选择候选研究子图或派生下一阶段 View 时，
框架应生成新的计划或 View，并保留来源关系，而不是原地修改旧对象。静态打印解释规则；需要
实际数量、重叠、样例和约束结果时，应显式执行只读报告查询。

### Common Wrong Move

- 只把 `cv2 = true` 一直传到 exporter 或训练组件，而不展开它的实体和背景可见性语义。
- 让同一个可变 context 从训练阶段原地变成验证或测试阶段，导致旧状态不可重放。
- dry-run 只回显用户输入，不展示模板、默认值和 Ontology 展开后的实际计划。
- 让 component 同时解释用户 YAML、执行 View 查询并自行决定未声明的实验规则。

### Current Examples

- ADR-019 / ADR-023: 外部实验协议通过 dry-run 生成不可变 split assignment 与解析后的
  LayerMode；同一个 per-fold PipelineDefinition 按 fold_key 实例化，FoldPlan 再以 parallel hub
  组织 children。
- ADR-018: 候选研究子图报告可以先交给用户选择；确认后生成新的冻结研究子图，而不原地
  修改物理图或候选 View。
- GraphScopeDefinition 的组合返回新对象；组件读取 View 后产生新的领域产物，View 本身不隐式写入。

---

## 9. New Abstractions Must Preserve Experimental Semantics / 新抽象必须保存实验语义

**Rule:** 每个新增抽象都必须说明它保存了哪一种 HelixPipe 实验语义；如果它只是在重新实现
成熟外部工具已经提供的机械能力，应优先直接复用、薄适配或编译到现有后端。

### Awareness Derivation

- Semantic authority: experiment-aware
- Supporting: computation-aware
- Native question: 为了让实验公平、可比较、可复现，HelixPipe 必须保存什么，而哪些只是
  可替换的机械执行？
- Derivation: 身份、scope、LayerMode、protocol、provenance 和比较坐标属于框架；
  不保存这些语义的新层只是在包装机械能力，不足以成为 core abstraction。

### What It Means In HelixPipe

HelixPipe 应拥有 canonical identity、图状态与查询全集、候选与冻结边界、fold / LayerMode /
Query 与 Committed Scope Transition / leakage、策略与来源、checkpoint 身份、诊断坐标和 export
projection 等实验语义。通用图算法、过滤与连接、数据库执行、图布局、绘图和模型训练运行时通常
应交给成熟库或后端。

外部库的能力仍可能需要一层 HelixPipe adapter 或编译边界。这层抽象即使代码很薄，只要它把
外部机械能力绑定到稳定的实体身份、关系类型、View 范围、LayerMode、来源或重放契约，就是必要
工作；反过来，包装层若没有增加这些语义，只是改名或转发通用操作，就不应扩张为新的核心抽象。

新增抽象在进入 core 前至少应能回答：

1. 去掉它会丢失哪一种 HelixPipe 实验语义？
2. 外部图算法、SQL / DataFrame、可视化或训练库是否已经提供相同的机械能力？
3. 如果已经提供，本层是否增加了稳定的身份、类型、范围、LayerMode、来源、验证或重放契约？
4. 如果没有增加，是否可以改为直接调用、薄适配或后端编译，而不建立新的核心对象？

### Common Wrong Move

- 在 core 内重新实现通用连通分量、集合运算、查询优化、图布局或训练运行时。
- 因为调用了成熟库，就把 fold、leakage、图状态身份或 provenance 的解释权也交给该库。
- 把没有增加实验语义的转发包装误认为领域抽象。
- 因为 adapter 代码很薄，就绕过它，让每个 metric、exporter 或 UI 各自猜测 HelixPipe 语义。

### Current Examples

- Diagnostics 可以复用 NetworkX 等图算法，但应在 HelixPipe 选定的图状态、关系范围和诊断坐标上执行，并返回统一的诊断结果。
- View 可以编译到 SQL / DataFrame 后端；HelixPipe 定义查询全集、主体身份、LayerMode 与组合
  语义，而不重新实现数据库。
- Exporter 可以生成 DGL / PyG 可消费的对象；HelixPipe 保存实验 View 与来源契约，而不重新实现模型训练运行时。
- Cytoscape 等工具可以消费 View、执行机械集合操作和可视化；它们不拥有研究子图、fold 或增强实验条件的语义。

---

## 10. Computations Declare Data, Action, And Context / 计算必须声明数据、动作与上下文

**Rule:** 每个可重放的 `Computation`（计算）都必须在执行前声明它读取的 `Data`（数据世界）、
执行的 `Action / Policy`（语义动作与策略）、所在的 thin `Context / Composition`（薄依赖上下文），
以及所有会影响结果的 seed、规则版本和实现条件；物理执行只负责实现这份声明。

### Awareness Derivation

- Semantic authority: computation-aware
- Native question: 需要哪些条件才能在执行前唯一确定一项可重放的科研计算？
- Derivation: Data、完整 Action / Policy、thin Context / Hub 和所有行为条件共同决定
  Computation；缺少其中任何一项都会让复现依赖被隐藏到 executor 或运行环境中。

### What It Means In HelixPipe

这是一种贯穿各层的 computation-aware（计算依赖意识），不是新的 pipeline 阶段：

```text
Computation
  = Data
  + Action / Policy
  + Context / Composition
  + behavior-affecting conditions
```

`Action` 不是一般意义上的事件或函数调用，而是具有确定数据处理语义的完整动作。策略计算把
用户声明、配置和领域规则编译为本次动作的具体 policy；execution 再由 SQL、DataFrame、图库
或其他后端机械执行。二者可以在代码上拆开，但共同构成一个 Computation 的语义身份。

在 biology -> canonical graph 编译世界中，`Component` 是可能改变 record 命运或后续数据世界的
最小可审计 Computation。它绑定 `SourceSnapshot`、完整 component action / policy、此前已经成立
的 thin sequential computation hub（此前暂称 `CompilationComposition`），以及会影响行为的实现条件，并联合产生 data、Audit、provenance
和必要统计。当前 Component 都属于这种 data-affecting action。MetricFormula 是只读统计
Computation 的语义 Action，GraphOperator / backend / executor 是机械计算能力；只有以
GraphView / Metric 为主体并最终停在观察结果的工作流才是 Diagnostics。若 Component 消费
MetricComputation 并改变主干，该 Metric 是 policy evidence。不要用“叶子 Computation”作为
对象类别，也不要仅因为一个对象产生报告就把它命名为 Component。

在 canonical graph 之后，`GraphScopeDefinition` 是产生闭合图范围的可复用只读声明；应用它或
执行其他合法 GraphViewExpression 可以形成 GraphViewComputation。具体 MetricComputation 把
immediate GraphViewComputationID 绑定为 MetricFormula 唯一输入图；Formula 不消费上游
MetricResult 做普通 value 运算。MetricFormula 作为纯图算法 Action 预声明参数和有序返回签名，
RegisteredFormula 的文字模板不进入计算 identity。这样 Query、Metric 与 Component 共享同一
依赖拆解方法，但 AuditFact 与 MetricResult 不会被错误合并为同一种证据。

`Composition` 只记录能决定当前数据读取世界的直接语义依赖，不物化数据，也不等于 UI 展示位置、
pipeline step 序号或前一个物理表。不同 policy 即使偶然产生相同 payload，仍形成不同 Computation
与 Composition；后端可以复用相同物理内容，但不能据此合并科研身份。

### Common Wrong Move

- 让后一个 Component 的公共身份直接依赖前一个临时 DataFrame、表名或 checkpoint，而不经过
  thin Composition 表达此前已经成立的数据处理世界。
- 把 policy helper 与 owning action 分开寻址和复用，使同一策略被不同 executor 重新解释。
- 把 pipeline 展示顺序、worker 完成顺序或 run timestamp 当作 Context 的科研语义。
- 因为某个检查会输出 Audit 或报告，就把永久只读的 observation 误称为 Component。
- 看到 SourceSnapshot 只改变了一个 source asset，便自动复用其他 Component；新增或删除输入可能
  通过 resolve、deduplicate 或 aggregate 影响既有对象，跨 snapshot 局部复用必须由未来 delta run
  证明与完整重放等价，不能从文件未变直接推出。

### Current Examples

- 编译侧：`SourceSnapshot + Component Action / Policy + sequential hub -> ComponentComputation`。
- 图侧：`graph-producing Computation + graph-valued Action / GraphScopeDefinition + thin dependencies -> GraphViewComputation`。
- 统计侧：`input GraphViewComputationID + MetricFormula + parameters + thin dependencies -> MetricComputation`；RegisteredFormula 只提供 authoring / presentation metadata。
- 旧 `GraphComposition` / `CompilationComposition` 的角色统一纳入 ComputationHub 对象族，但具体
  class、schema 和 API 仍待后续设计。

### Revisit Condition

只有当某类长期对象既必须成为后续数据世界的正式依赖、又无法用 Data、Action、Context 和行为条件
完整表达其可重放性时，才重新审查这套分解；后端储存形式变化或新增执行引擎本身不构成重审理由。

---

## 11. Reproduction Boundaries Define Pipeline Encapsulation / 复现边界定义 Pipeline 封装

**Rule:** Computation 与 ComputationHub 构成逻辑依赖节点；Result 只记录执行后的储存和读取；
Step 负责递归编排，Pipeline 负责产生可以独立恢复的完整逻辑产物。

### Awareness Derivation

- Semantic authority: computation-aware
- Native question: 下游需要依赖什么，才能在不理解上游内部编排和物理存储的情况下继续重放？
- Derivation: 下游只能依赖上游 Computation / Hub；当一个组合产物具有自洽语义和完整逻辑
  checkpoint 时才形成 Pipeline 边界，Step 和 Result 都不能冒充该复现边界。

### What It Means In HelixPipe

下游只引用 producer ComputationID 或 non-executing ComputationHubID。`ResultRecord / ResultBundle` 由 producer ID 单向索引，保存
payload bindings、checkpoint、checksum、Audit / provenance 和用户可读投影，但不成为 DAG 中
新的依赖节点。这样 Computation 可以在尚未执行时成立，Result 也可以被删除、重建或迁移后端，
而不改变科研身份。

Component 是原子复用边界；Step 是可嵌套的组合编排器，没有稳定 ResultBundle 或独立复现承诺；
Pipeline 是根级组合 Computation，其产物在语义上自洽，并具有完整逻辑 checkpoint。下一个
Pipeline 只引用上一个 PipelineComputationID，而不展开其内部 Step / Component DAG。内部 ancestry
仍由 ComputationRecord 保存并可查询，hash 封装不等于 provenance 消失。

完整逻辑 checkpoint 不等于物理全量复制。base、scope、delta 与 manifest 只要能够确定性恢复
完整数据世界，就可以共同实现 Pipeline checkpoint。

### Common Wrong Move

- 让下游依赖 `ResultRef`、storage path 或 named output，而不是 producer Computation。
- 为 Step 建立稳定 ResultBundle，使纯重命名或重新分组改变科研身份。
- 因为 Pipeline 隐藏内部 context，就丢弃其 Computation ancestry 和 Audit 下钻路径。
- 把“全量 checkpoint”解释为必须复制全部底层数据，破坏 lazy materialization 与共享存储。

### Current Examples

- Physical Graph、Frozen Research Graph 与需要独立恢复的 per-fold graph 都可以成为 Pipeline
  产物；其准确 pipeline / artifact 命名仍待具体图阶段设计。
- ComponentResultBundle 和 PipelineResultBundle 都由 ComputationID 查询；Step 只有临时执行返回值。

### Revisit Condition

只有当下游无法仅凭上游 Computation 的公开产物契约继续执行，或 Step 本身必须承担稳定的跨 run
恢复承诺时，才重新审查 Pipeline / Step 的复现边界。

---

## 12. Dependency Relations Must Stay Explicit / 依赖关系必须显式区分

**Rule:** 并行组合、有序因果依赖和只读查询是三种不同关系；即使共享底层机制，也不能用一个
模糊 Composition / Plan 概念抹平它们。Sequential Hub 的通用语义是 owner 内有序因果关系，
是否推进 data-changing mainline 由具体 Action 与根级组合的 terminal effect 决定。

### Awareness Derivation

- Semantic authority: computation-aware
- Supporting: experiment-aware、graph-aware
- Native question: 当前关系是在组合独立 siblings、保存 owner 内因果顺序，还是暂时观察既有
  数据世界？
- Derivation: 三者对身份、顺序和后续可见 scope 的影响不同，必须分别表达为 Parallel Hub、
  Sequential Hub 和 GraphView；Pipeline mainline 与 DiagnosticPack 正式 Metric evidence grouping
  是 Sequential Hub 在不同 responsibility domains 中的具体应用。

### What It Means In HelixPipe

`ParallelComputationHub` 用稳定 keyed mapping 组合互不依赖的 Computations，成员顺序不进入身份；
`SequentialComputationHub` 保存一个根级组合内部的有序因果 children，前后顺序进入身份。Hub 只
传递依赖，不执行动作，也没有 ResultBundle。PipelineDefinition 将任意 Step 嵌套规范化为
Component / Hub DAG；DiagnosticPack 的 Hub 只组织正式 Metric evidence，但完整 typed ancestry
可以包含 Metric -> GraphView -> Metric。两者复用同一 Hub 对象族，内部 Hub 不混放 Component 与
Metric responsibilities，也不跨根级组合共享。每个具体 DiagnosticPackComputation 先绑定唯一
root GraphViewComputation；root View 已固定 Envelope，Pack 内的 derived Views 只能沿同一 Envelope
preserving / narrowing。

`GraphWorldEnvelope` 联合 population 与 relation-layer 条件，表示具体 View 的最大可读图世界；
`GraphScopeDefinition` 只在 bound Envelope 或输入 View 内正向声明端点闭合图范围。绑定具体
Data、Envelope condition 与 graph-valued Action 的 GraphViewComputation 才产生 GraphView。
GraphView 与 Metric
可以为 Component 提供策略证据，但只有 Component 能产生新的 Data World Derivation；Pipeline 中
这类动作链才解释为 data-changing mainline。DiagnosticPack 内的 Sequential Hub 只组织只读
Metric 因果链。GraphViewComputation 只在共享同一规范 Envelope 的 Views 之间产生只读 Query
Scope Transition，联合比较 entity 与 canonical base relation membership，类型为 `preserving` 或
`narrowing`。Metric 通过 GraphViewComputationIDs 追溯这些范围变化，但 evidence dependency 不推进
主干。Augmentation 从共同 base producer 建立 sibling lineages：base 侧复用原 producer，augmented
侧派生 layer / delta；freeze 后由 LayerMode 形成 relation-layer Envelope condition。

Owning Component / Pipeline 正式采纳结果 ScopeState 时，才建立 Committed Scope Transition；
不新增“主干 View”类型。物理物化不决定 semantic commit。每个新 GraphWorldEnvelope 或同
Envelope 内的 Committed Scope Transition 都必须在 model / export 消费前完成适用 graph-aware
diagnostics；输入与计算身份相同时可以复用结果，Diagnostics 内部的 Query Scope Transitions 不
递归触发该义务。

所有 fold 共享同一 FrozenResearchGraph，并由同一个 FoldTaskGraphPipelineDefinition 实例化为
独立 per-fold PipelineComputations。FoldPlan 是组织这些 children 的 parallel hub，不是它们的
父 Computation，也不产生 Result。Diagnostics binder 先把 FoldPlan 展开为 per-fold GraphView
ComputationIDs，再绑定给跨 fold Metric；Metric 不认识 FoldPlan。当前汇总最终停在观察结果，因此
属于 Diagnostics workflow。DiagnosticPack 是其根级公共执行与 checkpoint 边界；若 Pack evidence
未来被 Component 消费并改变数据世界，它在该 Component workflow 中属于 policy evidence。

### Common Wrong Move

- 让 child Computation 引用外层 FoldPlan / Pipeline，形成 plan 与 child 的循环依赖。
- 让 Pack membership 反向进入所有 child Metric identities，或在同一个 Hub 混放 Component 与
  Metric responsibilities。
- 把无序 siblings 放进 list 后让偶然顺序改变身份，或把相互冲突的写动作错误声明为并行。
- 创建“主干 View”让只读查询自行改变后续数据世界。
- 把 Query Scope Transition 和 Committed Scope Transition 合并，使 Metric / Diagnostics 内部
  查询递归触发主干 diagnostics 义务。
- 为 augmentation 单独建立通用 Pipeline，重复已经随 FrozenResearchGraph 保存的 augmentation
  layers，并破坏同一研究子图上的 base / augmented 公平比较。
- 把未选研究子图 fact 或 fold-hidden fact 写成 drop AuditFact，混淆无效编译记录、研究范围选择和
  task projection。
- 把 LayerMode 写进 GraphScopeDefinition，或让 exporter 在没有新 scope 与 diagnostics 的情况下
  继续删除模型输入图成员。

### Current Examples

- `FoldPlan = {fold_key: FoldTaskGraphPipelineComputationID}` 是 parallel hub。
- ADR-022 保存 augmentation sibling derivation 与 per-fold augmentation ownership；ADR-023
  固定 LayerMode、联合 ScopeState、committed model-input graph 与持续 diagnostics 义务。
- 编译、研究子图冻结和 per-fold task construction 通过 sequential hub 形成各自 data-changing
  mainline；DiagnosticPack 通过同一种 Hub 机制组织 read-only Metric chain。
- MetricFormula 是只读统计 Action。MetricResult 若作为终点就是 Diagnostics evidence；若被
  Component 消费，就是 policy evidence，推进主干的仍是 Component。

### Revisit Condition

只有当出现无法用稳定 keyed parallel children、owner 内有序 sequential children 或根
ComputationID 表达、却仍需成为下游正式依赖的关系，才重新审查 Hub 对象族；仅仅希望减少类名或
简化显示不构成重审理由。完整补充见
[ADR-029](../adr/029-metric-pack-and-domain-scoped-computation-composition.md)。
