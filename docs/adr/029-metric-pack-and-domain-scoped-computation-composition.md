### **ADR-029: 确立 Metric、DiagnosticPack 与领域内 Computation 组合边界**

**状态：** 部分由 ADR-032 取代；由 ADR-030、ADR-031 与 ADR-034 补充
（Partially superseded by ADR-032; amended by ADR-030, ADR-031, and ADR-034）

**后续补充：** 本文的 Metric / Pack / Hub / Result 边界保持有效。
[ADR-030](030-pack-projection-and-comparison-boundary.md) 进一步固定 Pack Projection 与双 Pack
Comparison 的只读边界，并把可计算 Comparison / Delta 明确延后。

**后续补充：** [ADR-031](031-positive-graph-view-factory-expansion-and-pack-boundary.md) 确认
Factory 只存在于 Pack authoring / expansion 阶段；规范 Pack 保存展开后的 Metric / Hub DAG 并
绑定唯一 root GraphViewComputation。该 root View 已经固定 GraphWorldEnvelope；Pack 内 derived
Views 只能 preserving / narrowing，MetricComputation 只直接依赖 bound GraphView。本文 Metric、
Pack、Hub、Result 与公共 checkpoint 根边界继续有效。

**后续局部取代：**
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 保留 Metric
最小有效统计单位、DiagnosticPack 公共 checkpoint、MetricComputationID 内部复用与 Hub 责任；
取代 Pack 的完整 ancestry 只能是纯 Metric / Hub DAG，以及 Metric 之间通过上游 Result-shaped
变量继续计算的回答。当前完整 ancestry 可以包含 Metric -> GraphView -> Metric，Hub 仍只组织
正式 Metric evidence。

**后续补充：**
[ADR-034](034-result-rooted-replay-and-partition-mapped-formula-application.md) 保留 Metric 是最小
有效统计证据、MetricComputationID、Pack checkpoint 与 Hub allowed-content 边界；新增静态声明的
partition-mapped Formula application。该 application 整体形成一个 Metric computation 和动态 keyed
MetricResult，运行后 groups 不形成动态 MetricComputations、GraphViewComputations 或 Hub children。

**决策形成日期：** 2026-07-22

**正式记录日期：** 2026-07-22

**Awareness basis：**

- Semantic authority:
  - computation-aware 主导 Computation、Hub、Result、复用与 checkpoint 边界；
  - graph-aware 主导 Metric 作为匿名形式图统计证据的有效单位；
  - author-aware 主导 FormulaDescription 与 DiagnosticPack 的公共声明和默认使用入口。
- Supporting: experiment-aware 决定一次 Pack 为什么组合这些 Metrics，以及它们在本次实验中的
  解释坐标；它不改变通用 Formula 或 Hub 的机械语义。
- Recorded as: decision-time reasoning；本 ADR 收敛 Formula、Metric、Pack、Hub 与 Result 之间的
  cross-awareness 边界，各 awareness 仍保留自己的原生主导权。

**修订关系：**

- 部分修订 ADR-019 / ADR-024 中“Pack 外部下游直接依赖 MetricComputationID”的宽泛表述：
  MetricComputationID 继续作为 Pack 内 DAG、复用与下钻坐标；Pack 外部依赖绑定到
  DiagnosticPackComputationID。
- 部分修订 ADR-020 对 `SequentialComputationHub` 的根定义：Hub 表示一个组合边界内部的有序
  因果依赖；“数据世界主干”只是它在 Pipeline 中的具体解释，不是 Hub 自身的通用语义。
- 补充 ADR-028 的 Formula / binding 决定：MetricFormula 是 Metric 内部的抽象 Action，不新增
  FormulaComputation；FormulaDescription 与 MetricFormula 共同组成 RegisteredFormula；
  DiagnosticPack 是默认公共执行与 checkpoint 边界。
- 补充 ADR-026 的 author-aware 公共语言：DiagnosticPack 通过统一 Computation DAG 形成根级组合，
  不是只展开配置而不进入计算身份的 convenience preset。

#### **背景 (Context)**

ADR-028 已经把 MetricFormula 固定为不绑定具体 GraphView 的抽象表达式 Action，并把具体
GraphView、匿名集合、上游 Metric、参数和行为条件留给 bound MetricComputation。这个边界解决了
Formula 怎样保持可复用，却仍留下三个容易混淆的问题：

1. Formula 的一次执行是否还需要一个独立 `FormulaComputation`，以及 Metric 究竟是单次 Formula
   执行还是一组计算的根；
2. MetricComputationID 既是内部依赖节点，是否也应成为用户默认执行、保存、summary 和跨工作流
   引用的最小单位；
3. `SequentialComputationHub` 是否天然表示数据处理主干，从而不能组织只读 diagnostics 的有序
   Metric 依赖。

Component / Pipeline 已经提供了一个决定性参照：Component 拥有原子业务动作和内部 ComputationID，
Pipeline 才是语义自洽、可被外部独立消费的根级组合与 checkpoint。Component 的内部身份对于
DAG、失效和复用是必要的，但不要求每个用户或下游 Pipeline 脱离 Pipeline 上下文直接调用它。

Metric 面对同样的双层需求。一个 Metric 必须能独立说明“产生了哪一份有效统计证据”，同时真实
diagnostics 通常要把多个 Metrics 放在共同 GraphView、LayerMode、scope、fold 或比较条件下解释。
若默认把裸 Metric 暴露为公共执行和引用边界，调用者必须自行重建这些上下文，summary、保存和
下钻也会围绕脱离实验坐标的结果碎片展开。反过来，若 Metric 没有内部 ComputationID，不同 Pack
又无法复用相同的昂贵计算。

Hub 的旧表述也把通用依赖机制与一种应用混在了一起。Pipeline 内的 Sequential Hub 确实记录
Data World Derivations，所以表现为“主干”；DiagnosticPack 内的有序 Metric 链仍然只读，但同样
需要保存因果顺序、压缩 ancestry 和区分顺序依赖与无序 siblings。数据世界是否推进应由
Component / Pipeline 的 terminal effect 决定，而不应由 Hub 类型赋予。

最后，RegisteredFormula 虽然已经把人类说明与计算 identity 分开，却仍把两者统称为包装
metadata。为了让 Formula 在定义端承担解释责任、又让计算端与呈现端各自只使用所需部分，需要
明确命名 FormulaDescription，并保持它与 MetricFormula 在注册时共同发布。

#### **决策 (Decision)**

##### **1. Metric 是最小有效统计证据单元，Formula 是其内部 Action**

`Metric` 表示能够独立回答一个统计问题、产生一份有效统计证据的最小语义单位。它与 Component
在 computation-aware 结构上相似，但职责不同：

```text
Component
  = 最小 auditable data-changing action

Metric
  = 最小 independently meaningful read-only statistic
```

MetricFormula 仍然是匿名结构上的纯抽象表达式 Action。把 Formula、Data producer bindings、参数、
thin Context / ComputationHub 与行为条件绑定后，直接形成 MetricComputation：

```text
MetricComputation
  = Data producer bindings
  + normalized MetricFormula Action
  + thin Context / ComputationHub
  + normalized parameters
  + behavior-affecting conditions
```

不在 Formula 与 MetricComputation 之间新增 `FormulaComputation`。Formula 的局部表达式、局部变量
和 GraphOperators 都属于同一次 Metric Action；只有产生独立有效统计证据的计算才成为另一个
MetricComputation。

Metric 可以在同一个 Pack 内显式依赖上游 MetricComputationIDs。该依赖是 Computation DAG 的真实
边，不是在自定义 Formula 内隐藏执行，也不让 Result 成为依赖节点。

##### **2. DiagnosticPack 是 diagnostics 的根级组合与公共 checkpoint**

DiagnosticPack 在 diagnostics 一侧承担 Pipeline 在数据处理一侧承担的根级组合责任：

```text
Pipeline
  = Component / ComputationHub DAG 的根级组合 Computation

DiagnosticPack
  = Metric / ComputationHub DAG 的根级组合 Computation
```

Pack 的 authoring 结构可以组织一个或多个 Metrics；单 Metric Pack 完全合法。建立 Pack identity
前，应把不影响真实依赖的命名、展示分组和嵌套规范化为 Metric / ComputationHub DAG。Pack 根
Computation 形成语义自洽、可被外部独立执行、引用、恢复和读取的 diagnostics checkpoint。

默认公共便利服务只面向 Pack：运行、summary、projection、report、查询和重放都从
DiagnosticPackComputationID 开始。用户若只需要少数 Metrics，应声明一个包含这些 Metrics 的新
Pack，而不是绕过上下文直接执行裸 Metric。

Pack 外部的逻辑依赖引用 DiagnosticPackComputationID，不把内部 MetricComputationID 或
MetricResult 提升为第二套公共依赖节点。需要某项具体 evidence 的外部消费者，通过 Pack 已声明
的内部 Metric / return coordinate 读取；该坐标属于 Pack 的读取契约，不取得独立科研依赖身份。

##### **3. MetricComputationID 是 Pack 内身份与复用边界**

Pack 是最小公共引用单位，不表示 Metric 失去内部 Computation identity。每个 MetricComputationID
继续用于：

- 建立 Pack 内 Metric dependency DAG；
- 计算失效范围和检查依赖环；
- 查询 provenance 与 Pack 内 evidence coordinate；
- 在执行前识别可整体跳过的相同计算；
- 在多个 Packs 中复用相同的规范计算。

外层 Pack membership、Pack 名称、summary 配置和展示顺序不反向进入 child Metric identity。两个
Packs 若绑定相同 Formula、GraphView / universe producer、显式变量 producers、参数、行为条件和
真实因果依赖，就可以共享同一个 MetricComputationID 及其内部物化。若一个 Metric 确实读取前序
Metric 或依赖其因果 Context，该前序依赖进入自身身份；只有保留相同有效前缀时才能复用。

因此当前边界是：

```text
DiagnosticPackComputationID
  = 公共执行、引用与 checkpoint 边界

MetricComputationID
  = Pack 内计算、失效、复用与下钻边界
```

##### **4. SequentialComputationHub 的根语义是 owner 内有序因果依赖**

`SequentialComputationHub` 表示一个根级组合边界内部具有因果顺序的 children；顺序进入 Hub
identity。它不执行 Action、不产生 Result，也不自行决定数据世界是否改变。

同一种 Hub 机制在不同根级组合中接受不同职责域的 children：

| 根级组合 | Sequential Hub 的执行 children | 该顺序的领域解释 |
| --- | --- | --- |
| Pipeline | ComponentComputations / nested Hubs | data-changing actions 的因果派生链 |
| DiagnosticPack | MetricComputations / nested Hubs | read-only statistics 的因果计算链 |

Pipeline Hub 不把 Metric 放入自己的 children；Component 若使用 diagnostics evidence，应把
DiagnosticPackComputationID 作为明确 policy evidence dependency。DiagnosticPack Hub 也不把
Component 或 GraphView 放入自己的 children；Metric 把 graph-producing Pipeline / Component 或
GraphViewComputationID 作为 Data producer dependency。

不同 Pipelines 或 Packs 不共享内部 Sequential Hub。跨根级组合依赖指向对方根 ComputationID，
不展开或接管其内部 Hub。因而“主干”仍可描述 Pipeline 中的 authoritative data-world chain，但
不再是 SequentialComputationHub 的通用定义。

`ParallelComputationHub` 的既有语义不变：它用稳定 keyed mapping 组织互不依赖、合并兼容的
children，成员展示顺序不进入身份。仅仅为了报告排列 Metrics，不能把无因果关系的 children
放进 Sequential Hub。

##### **5. FormulaDescription 与 MetricFormula 共同组成 RegisteredFormula**

`FormulaDescription` 是 author-aware 的人类解释契约。它为 Formula 整体、显式输入、参数、
`universe` 空位和有序返回位置提供公共名称、说明或文字模板，但不进入数学计算 identity。

```text
RegisteredFormula
  = MetricFormula
  + FormulaDescription
```

定义和注册端以 RegisteredFormula 为共同发布单位，保证 Formula 不脱离自身说明成为公共能力；
计算端只使用 MetricFormula 与具体 bindings；呈现端使用 FormulaDescription、实际绑定名称与结果
坐标，不重新执行或解释 Formula。相同 MetricFormula 可以与不同 FormulaDescriptions 组成多个
RegisteredFormulas。

##### **6. Pack 保证 evidence 与 universe 可恢复，物理拆分不改变边界**

Pack checkpoint 必须保证其全部 Metric evidence 可读取或确定性恢复。MetricResult 可以保存或
引用主体级值、集合、Mapping、Partition 和其他 Formula 返回证据；Pack 通过内部 Metric coordinate
组织这些结果。

MetricResult 不重复复制上游 GraphView、其他 Metric outputs 或完整 universe。本次统计总体由
MetricComputation DAG 中绑定的 GraphViewComputationID 和其他 producers 唯一确定：

```text
DiagnosticPackComputationID
  -> MetricComputationID
       -> GraphViewComputationID
            -> recoverable GraphViewResult / universe
```

因此“保存 Metric”要求锁定并能恢复其 universe，不要求为每个 Metric 复制一份完整图。Pack result
必须保留足以解析这条 ancestry 的读取与 checkpoint 契约。

默认不把单个 MetricResult 暴露为独立公共 artifact 或 checkpoint。后端可以为了跨 Pack 复用、
分页或性能，按 Metric 单独缓存、持久化或共享物理载荷；这些都是 Pack 内部 materialization
策略，不产生新的公共依赖身份，也不改变 Pack 是最小公共恢复单位的语义。

##### **7. 第一版不支持 Formula 调用 Formula**

第一版只支持 Formula 内部局部表达式、GraphOperators，以及 Pack 内显式 MetricComputation
dependencies。Formula 调用 Formula 不进入当前契约。

这不会阻塞当前指标：有独立统计意义的中间结果应成为 Metric；纯机械图能力进入 GraphOperator；
一次 Formula 内的局部复用保持为局部表达式。只有真实指标持续出现“跨多个 Formulas 重复、但
本身不构成独立有效 Metric”的纯子表达式时，才重新讨论 Formula composition。届时子 Formula
仍应属于同一次 Action identity，不自动产生独立 Computation 或 Result。

#### **不变量 (Invariants)**

1. Metric 是最小有效统计证据单元；MetricFormula 是其内部抽象 Action，不存在独立
   FormulaComputation 本体。
2. DiagnosticPack 是默认公共执行、依赖、checkpoint 与读取边界；裸 Metric 不是默认公共入口。
3. MetricComputationID 继续作为 Pack 内 DAG、失效、复用和下钻坐标，但 Pack 外部依赖指向
   DiagnosticPackComputationID。
4. ComputationHub 只记录依赖；Sequential Hub 的根语义是 owner 内有序因果关系，不赋予 child
   data-changing mainline 权力。
5. Pipeline 与 DiagnosticPack 可以复用同一 Hub 对象族，但不能在同一个内部 Hub 混放 Component
   与 Metric responsibilities。
6. RegisteredFormula 共同发布 MetricFormula 与 FormulaDescription；只有前者参与计算 identity。
7. Pack 必须使 Metric evidence 及其 bound universe 可恢复，但 MetricResult 不重复复制上游 DAG
   已经唯一确定的总体与依赖信息。
8. 物理上的 per-Metric 缓存或持久化不产生新的公共 artifact identity。

#### **拒绝的路径 (Rejected Alternatives)**

- **在 Formula 与 Metric 之间新增 FormulaComputation：** Formula 是 Metric 的 Action；增加一层
  不能保护新的统计责任或 checkpoint，只会形成第二个原子计算术语。
- **把裸 Metric 作为默认公共执行与引用单位：** 调用者必须自行重建 Pack 的图世界、顺序和实验
  上下文，默认 summary 与保存也会围绕脱离完整 diagnostics 坐标的结果碎片展开。
- **让 Pack membership 进入所有 child Metric identities：** 相同 Formula 与 producers 仅因被不同
  Packs 采用就失去复用，违背 child 不反向依赖外层组合的原则。
- **把 Sequential Hub 定义成 data-changing mainline：** 这把 Pipeline 中的 terminal effect 错写
  为通用依赖机制，迫使只读 Metric 链发明第二套顺序 Hub。
- **让 Pipeline 与 DiagnosticPack 共用一个混合 Hub：** Component 与 Metric 的职责和 terminal
  effect 会被抹平，外部根级 checkpoint 也无法封装各自内部上下文。
- **为每个 MetricResult 复制完整 universe：** DAG 已经通过 GraphViewComputationID 唯一确定总体；
  重复保存既浪费空间，也可能形成两份互相冲突的范围来源。
- **把内部 per-Metric 物化提升为公共 ResultRef：** 物理缓存、迁移和删除会反向改变科研依赖身份，
  重新引入 ADR-020 已拒绝的 Result-level DAG。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 真实外部消费者必须脱离任何 Pack 独立执行或依赖 Metric，而且声明单 Metric Pack 无法提供等价
  上下文、复现与读取能力；
- 多个真实 Formula 持续共享一段不具独立统计意义、也不适合成为 GraphOperator 的纯子表达式，
  Formula composition 能显著降低错误而不产生第二套 Computation 身份；
- 某类合法因果依赖必须在同一个 Hub 中混合 Component 与 Metric responsibilities，且无法通过
  根 ComputationID 与明确 evidence dependency 表达；
- Pack 无法在不把单 MetricResult 提升为公共依赖节点的情况下提供必要恢复与复用，并且物理
  内部缓存不能解决该问题。

#### **明确延后 (Deferred)**

- DiagnosticPack、Pack result、FormulaDescription、Metric coordinate 与 evidence reference 的
  最终 class、field、schema 和 API；
- Pack authoring、registry、preset、规范化 plan 与执行 facade；
- MetricResult 的 eager / lazy materialization、缓存、分页和共享物理布局；
- 单 Metric 或中间 evidence 的可选调试保留策略；
- Projection、Comparison / Delta、alignment 与跨 identity-space 的具体语义和接口；
- Formula composition、递归、内联、版本与完整类型系统。

#### **关联文档**

- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/adr/026-author-aware-public-language-and-extension-boundary.md`
- `docs/adr/028-metric-formula-registration-and-runtime-binding.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/design_principles.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
- `docs/current_focus.md`
- `docs/notes/design/metric_execution.md`
