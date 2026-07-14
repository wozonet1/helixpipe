# HelixPipe Design Principles

> 本文件记录跨 ADR 反复出现的设计原则。它不替代 `glossary.md`、ADR 或
> `project_structure.md`；它的作用是帮助维护者和 agent 理解为什么 HelixPipe
> 经常选择更严格的语义边界，而不是只追求短期实现方便。

---

## 1. Boundary Design Should Make Misuse Uninteresting

**Rule:** 通过正确拆分对象、责任和坐标，让错误的跨边界查询、复用或聚合自然失去统计意义。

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

- ADR-013: `AuditFact` 使用 `context + subject_selector + event + metadata`。
- ADR-016: event spec 是 component-scoped，用户自定义 grouping 只属于 projection 层。
- ADR-015: task/fold-local view 不回写 physical graph facts。

---

## 2. Rich Facts, Thin Projections

**Rule:** 底层事实应尽量丰富、可查询；中层 summary 和 report 应保持薄 projection。

### What It Means In HelixPipe

`AuditStepSummary` 和 `AuditComponentSummary` 是当前可用的审计接口，但长期不应承载所有
语义自由度。复杂业务证据应进入 `AuditFact.event.detail`，未稳定信息才进入
`AuditFact.metadata`。`DropEvent`、counts、samples、tables 和 report 都应逐步被理解为
facts 的 materialized views。

更进一步说，summary 不应长期作为流程内原生对象定义 audit 语义。Pipeline、step 和
component 的核心职责是产生领域数据、artifacts 和 record-level `AuditFact`；summary
应被理解为流程外、框架内的自动化 view recipe / projection 结果，类似 SQL view 或
materialized query result。这样事实层保持扁平、稳定、可重放，用户和框架通过 View API
决定如何观察、聚合和展示这些事实。

### Common Wrong Move

- 为每个 step 在 summary 顶层新增专属字段。
- 把稳定业务证据塞进自由 metadata，导致 View API 无法可靠查询。
- 把 report renderer 里的展示需求反向塑造成事实层 schema。
- 让 component / step 自己拥有不可替换的 summary 语义，而不是只写 facts 并交给
  View API projection。

### Current Examples

- Molecule property filtering 的 failed criteria 应成为 event detail，而不是 summary 顶层字段。
- `drop_reason_counts` 是常用 projection，不是唯一事实来源。
- 旧 `AuditStepSummary` / `AuditComponentSummary` 是待废除的过渡 projection 结构，
  不是未来事实层，也不是长期兼容 API。

---

## 3. Component Owns The Auditable Action

**Rule:** 复用完整 auditable action，谨慎复用 action 内部的 policy helper。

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
- 在 task graph 阶段把 fold-local visibility 决策回写成 physical graph validity。
- 把 graph artifact metadata 当成 record-level audit fact。

### Current Examples

- ADR-015: PhysicalGraph 是 factual base，TaskGraph 表达 protocol / fold-conditioned view。
- ADR-013: `subject_selector` 不另起 `AuditSubject` schema。

---

## 5. Framework-Level Query Freedom, Not Step-Local Schema Freedom

**Rule:** 用户自由度应来自框架级 selector、event selector 和 projection，而不是每个 step 自己设计厚重中层结构。

### What It Means In HelixPipe

Step 和 component 可以声明自己的 events、metadata 和 samples，但这些信息应进入受控事实层或
projection。View API 可以提供 recipes、helper 和未来 DSL；component 不应通过自定义 summary
schema 来创造只有自己能解释的中层对象。

框架级查询自由也必须有明确边界。Selector 负责对已登记字段和主体条件表达与、或、非；
View 负责绑定研究子图、fold、使用阶段和返回类型，并执行有类型的并集、交集与差集。
Registry（注册表）和 Ontology（本体系统）提供字段、类型、值域和层级语义，但取反仍然必须
绑定明确的数据全集。普通用户应优先通过模板、preset 和报告使用这些能力，高级用户才需要
直接编写 DSL（声明式查询语言）。

### Common Wrong Move

- 每个 step 自己发明一套 query/report 字段。
- 让普通用户直接面对底层 selector DSL，而没有 recipes。
- 把用户自定义 grouping 固化进基础 event 结构，而不是作为 projection 层配置。
- 允许没有基础研究子图或 Registry / Ontology 版本的全局取反查询。
- 让外部 preset 或便利布尔开关一直流入 component，由不同调用方各自解释。

### Current Examples

- `fact_selector = context selector + subject selector + event selector`。
- 普通用户入口应是 dropped records、warnings、leakage blocks、fold assignments 等 recipes。
- ADR-019: `GraphViewDefinition` 是绑定明确全集的全局有条件读定义；Selector 字段逻辑和
  View 集合组合共享统一的后端编译边界。

---

## 6. Compatibility And Compensation Are Not Core Semantics

**Rule:** 兼容层、用户自定义 grouping 和跨边界聚合可以存在，但不应反向定义核心事实模型。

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

**Rule:** 先定义领域对象的身份、范围、来源和可见性，再决定它以表、索引、差异记录还是
checkpoint 的形式储存或执行。

### What It Means In HelixPipe

Physical Graph、Augmented Graph、研究子图、fold View、GraphViewDefinition 和 FoldPlan
首先是逻辑上可区分、可重建的实验产物。它们不要求分别对应固定的 Python class、DataFrame 或数据库
表，也不因为采用虚拟查询、完整物化或基础 checkpoint 加差异记录而改变上层语义。

GraphViewDefinition 可以在需要时执行，也可以为了性能保存结果；FoldPlan 可以包含确定性
查询定义或引用已经物化的成员索引。无论选择哪种后端形式，系统都必须保留输入产物身份、生成规则、
Registry / Ontology 版本和必要的来源链路，使同一实验语义能够被重放和比较。

### Common Wrong Move

- 因为当前使用 DataFrame，就把图状态身份等同于某个内存变量或列布局。
- 因为某个 View 被物化成表，就把它重新解释为新的全局物理事实。
- 通过删除物理图数据表达 fold 局部不可见、采样未选中或模型阶段差异。
- 让不同后端自行猜测关系身份、取反全集或 View 组合语义。

### Current Examples

- ADR-015: Physical Graph 保存共享事实底座，task / fold 局部决定不回写全局有效性。
- ADR-019: View 定义与后端执行分离；图状态逻辑身份不绑定表、DataFrame 或 checkpoint 形式。

---

## 8. Convenience Declarations Compile Into Immutable Plans / 便利声明必须编译为不可变计划

**Rule:** 用户可以使用模板、preset、YAML 和便利开关，但框架执行前必须把它们展开为
不可变、可检查、可解释和可重放的核心计划。

### What It Means In HelixPipe

外部实验协议是面向用户的声明接口，不是内部 component 长期共同解释的隐式配置。CV preset、
默认 pipeline 和少量布尔开关应先经过规范化、冲突检查和 dry-run（只预览、不提交），再生成
明确的 GraphViewDefinition 与 FoldPlan。后续 component 消费展开后的计划，不重新解释
CV 名称或原始 YAML。

不可变不表示计划之间不能演进。用户确认预览、选择候选研究子图或派生下一阶段 View 时，
框架应生成新的计划或 View，并保留来源关系，而不是原地修改旧对象。静态打印解释规则；需要
实际数量、重叠、样例和约束结果时，应显式执行只读报告查询。

### Common Wrong Move

- 只把 `cv2 = true` 一直传到 exporter 或训练组件，而不展开它的实体和背景可见性语义。
- 让同一个可变 context 从训练阶段原地变成验证或测试阶段，导致旧状态不可重放。
- dry-run 只回显用户输入，不展示模板、默认值和 Ontology 展开后的实际计划。
- 让 component 同时解释用户 YAML、执行 View 查询并自行决定未声明的实验规则。

### Current Examples

- ADR-019: 外部实验协议通过 dry-run 生成不可变 GraphViewDefinition 与 FoldPlan；FoldPlan
  只命名并约束这些全局条件读定义。
- ADR-018: 候选研究子图报告可以先交给用户选择；确认后生成新的冻结研究子图，而不原地
  修改物理图或候选 View。
- GraphViewDefinition 的组合返回新对象；组件读取 View 后产生新的领域产物，View 本身不隐式写入。

---

## 9. New Abstractions Must Preserve Experimental Semantics / 新抽象必须保存实验语义

**Rule:** 每个新增抽象都必须说明它保存了哪一种 HelixPipe 实验语义；如果它只是在重新实现
成熟外部工具已经提供的机械能力，应优先直接复用、薄适配或编译到现有后端。

### What It Means In HelixPipe

HelixPipe 应拥有 canonical identity、图状态与查询全集、候选与冻结边界、fold / visibility /
leakage、策略与来源、checkpoint 身份、诊断坐标和 export projection 等实验语义。通用图算法、
过滤与连接、数据库执行、图布局、绘图和模型训练运行时通常应交给成熟库或后端。

外部库的能力仍可能需要一层 HelixPipe adapter 或编译边界。这层抽象即使代码很薄，只要它把
外部机械能力绑定到稳定的实体身份、关系类型、View 范围、可见性、来源或重放契约，就是必要
工作；反过来，包装层若没有增加这些语义，只是改名或转发通用操作，就不应扩张为新的核心抽象。

新增抽象在进入 core 前至少应能回答：

1. 去掉它会丢失哪一种 HelixPipe 实验语义？
2. 外部图算法、SQL / DataFrame、可视化或训练库是否已经提供相同的机械能力？
3. 如果已经提供，本层是否增加了稳定的身份、类型、范围、可见性、来源、验证或重放契约？
4. 如果没有增加，是否可以改为直接调用、薄适配或后端编译，而不建立新的核心对象？

### Common Wrong Move

- 在 core 内重新实现通用连通分量、集合运算、查询优化、图布局或训练运行时。
- 因为调用了成熟库，就把 fold、leakage、图状态身份或 provenance 的解释权也交给该库。
- 把没有增加实验语义的转发包装误认为领域抽象。
- 因为 adapter 代码很薄，就绕过它，让每个 metric、exporter 或 UI 各自猜测 HelixPipe 语义。

### Current Examples

- Diagnostics 可以复用 NetworkX 等图算法，但应在 HelixPipe 选定的图状态、关系范围和诊断坐标上执行，并返回统一的诊断结果。
- View 可以编译到 SQL / DataFrame 后端；HelixPipe 定义查询全集、主体身份、可见性与组合语义，而不重新实现数据库。
- Exporter 可以生成 DGL / PyG 可消费的对象；HelixPipe 保存实验 View 与来源契约，而不重新实现模型训练运行时。
- Cytoscape 等工具可以消费 View、执行机械集合操作和可视化；它们不拥有研究子图、fold 或增强实验条件的语义。
