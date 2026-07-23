### **ADR-030: 确立 Pack Projection、双 Pack Comparison 与可计算 Delta 延后边界**

**状态：** 部分由 ADR-032 取代；由 ADR-031 补充
（Partially superseded by ADR-032; amended by ADR-031）

**后续补充：** [ADR-031](031-positive-graph-view-factory-expansion-and-pack-boundary.md) 将 Pack 内
Metric / return coordinate 收窄为 `MetricComputationID + Formula ordered return position` 的读取
定位；Factory 枚举路径与呈现位置不进入该坐标或自动配对。本文并列 Comparison、歧义不猜测、
单边缺席与可计算 Delta 延后的根决定继续有效。

**后续局部取代：**
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md) 保留并列
Comparison、两侧独立下钻、自动 alignment 与可计算 Delta 延后；取代 Projection 完全不能进行
任何标准结果运算的回答。当前 Projection 可以调用已注册的 Result Algebra 读取既有 evidence，
但不能产生新的图算法、科研分母、主体对应或 MetricResult。

**决策形成日期：** 2026-07-22

**正式记录日期：** 2026-07-22

**Awareness basis：**

- Semantic authority:
  - experiment-aware 主导两个 Pack 为什么可比较、比较的是哪一个实验轴，以及结果能够支持什么
    解释；
  - author-aware 主导 Pack、FormulaDescription 与 ComparisonProjection 的公共说明和读取契约；
  - computation-aware 主导 Projection 不产生新 Computation / Result，以及现有 Pack evidence 的
    依赖与恢复边界。
- Supporting: graph-aware 保证每侧 Metric evidence 仍绑定明确 GraphView、统计总体与主体类型；
  它不从返回类型推导科研差异运算。
- Recorded as: decision-time reasoning；本 ADR 固定的是现阶段只读比较边界，不提前定义未来
  可计算 Delta 的 Formula、alignment 或结果结构。

**修订关系：**

- 部分取代 ADR-015 中“GraphViewDelta 可以复用一套通用底层机制自动比较多类结构与属性变化”
  的回答：当前只接受两个 Pack 的并列 ComparisonProjection；可计算 Delta 延后。
- 部分修订 ADR-027 中把 full-to-DTI-only Graph delta 列为当前必备 comparison evidence 的回答：
  配对 branch / LayerMode / scope 与其他比较条件仍必须明确，但当前框架不自动计算统一 Delta。
- 补充 ADR-019 的只读 Projection 边界、ADR-028 的 MetricFormula identity，以及 ADR-029 的
  DiagnosticPack 公共读取边界。

#### **背景 (Context)**

ADR-028 与 ADR-029 已经确定：MetricFormula 是匿名形式结构上的抽象计算 Action；Metric 是最小
有效统计证据单位；DiagnosticPack 才是默认公共执行、checkpoint、summary、projection 与查询
边界。一个 Pack 可以在明确 GraphView、LayerMode、scope 和其他实验坐标上保存多项丰富
MetricResults，并允许从 summary 下钻到每侧主体级证据。

进入 base / augmented、ligand-context / DTI-only、candidate 或 fold 比较后，一个诱人的方向是：
只要两个 Metric 使用相同 Formula，或者返回相同基础结构类型，框架就自动生成数值差、集合差、
逐主体 Mapping 差或统一 GraphViewDelta。

这个方向没有唯一科研语义。两个 `Mapping[Subject, Scalar]` 可以逐主体相减、比较排序、比较分布，
也可能因为主体对应、分母或缺失语义不同而不能逐主体计算。两个集合是否应计算新增 / 删除，也
取决于 identity space、对象等价规则和 comparison purpose。返回类型只能说明机械结构，不能替
Formula 作者和实验作者决定差异运算。

数据处理 Pipeline 的 delta 相对容易成立，是因为 owning Component 已经拥有具体 Action、record
identity 与 action-specific delta contract；这也不等于所有 Component 共享一种通用 delta。任意
用户 Formula 的结果没有同样的统一变化语义。成熟图工具可以提供集合并交差、图距离或增量计算，
但仍要求对象匹配、输入假设和具体差异定义，不能替 HelixPipe 推断实验解释。

因此，第一版需要先提供不会伪造新证据的并列比较能力，并把可计算 Delta 留给未来显式声明。

#### **决策 (Decision)**

##### **1. Projection 只读取 Pack evidence，不产生新的统计事实**

Projection 从 Pack result 进入 Pack 已声明的 Metric / return coordinate，结合
FormulaDescription、实际 binding 的易读名称和本次实验说明呈现已有证据。它可以提供 summary、
table、排序、分页或其他读取形态，但不能重新执行或解释 Formula，也不能暗中改变总体、
分母、主体对应或 missing 语义。

Projection 不建立新的 ComputationID、MetricResult 或事实层。若某项读取需要产生此前不存在的
统计证据，它应成为 Pack 内显式 Metric，而不是隐藏在 renderer 或客户端中。

##### **2. ComparisonProjection 是两个 Pack 的 experiment-aware 元 Projection**

当前 Comparison 的含义是：在已经声明的实验比较坐标上，把两个 Pack results 中可配对
的 Metric evidence 并列呈现。

```text
ComparisonProjection
  = left Pack result
  + right Pack result
  + experiment comparison coordinate
  + deterministic Metric pairing
```

ComparisonProjection 不执行 Formula，不生成新的 MetricResult / DeltaResult，不建立新的
ComputationID，也不把两个 Packs 的主体级 evidence 合并为第三份联合证据。它只组织和标注两边
已经存在的 observation results。

##### **3. 自动配对采用严格 Formula identity，不猜测数学等价**

两个 Metric 自动并列为同一项，至少要求：

- 两个 Packs 已被声明为本次 experiment comparison 的左右坐标；
- 对应 Pack metric coordinate 使用相同 `MetricFormulaID`；
- 实际规范化参数相同；
- 该对应关系在两侧唯一，没有同一 Formula 多次应用造成的歧义。

`MetricFormulaID` 来自规范化 Formula 表达式、输入 / 有序返回签名、GraphOperator 语义版本和其他
会改变计算结果的规则；它不包含 FormulaDescription、Pack 名称、GraphView binding 或具体 hash
算法。不同 mode / scope 的 MetricComputationIDs 可以不同，但其 MetricFormulaID 保持相同。

Formula identity 相同是自动比较的严格兼容门槛，不表示框架断言两侧统计总体相同。实际
GraphView、LayerMode、scope、universe 与其他 bindings 必须分别呈现，由 experiment comparison
coordinate 说明为什么这两个 Packs 值得并列。若两个 Formula 看起来等价但 identity 不同，框架
不自动配对；未来可以由用户显式声明，但不属于当前能力。

##### **4. 单边 Metric 忠实单独呈现，缺席不取得结果语义**

ComparisonProjection 按两个 Packs 的 Metric 并集组织读取结果：

- 两侧满足自动配对条件时，并列呈现；
- 只有左侧或右侧存在时，在对应一侧单独呈现；
- Formula 重复、参数不同或对应关系有歧义时，不自动匹配，分别呈现。

“另一个 Pack 没有这项 Metric”只表示另一侧没有声明或产生该 evidence，不能被改写为零值、空集、
`undefined`、`not-applicable` 或某种 Delta。

##### **5. Comparison 下钻保持左右 evidence 独立**

并列结果可以分别下钻回各自 Pack：

```text
matched comparison item
  ├── left Pack -> left Metric / return coordinate -> left evidence
  └── right Pack -> right Metric / return coordinate -> right evidence
```

当前 ComparisonProjection 不按 subject join 两边 Mapping，不自动对齐 identity spaces，也不产生
逐主体 added / removed / changed 集合。每侧 evidence 仍由自己的 MetricComputation DAG、bound
GraphView 与 universe 解释。

##### **6. 可计算 Comparison / Delta 明确延后**

当前不把并列 Comparison 称为已经计算的 Delta，也不建立 `GraphViewDelta`、`DeltaMetric` 或
`DeltaResult` 的当前对象契约。

未来若需要真正可计算、可下钻的差异，用户必须显式声明至少以下科研语义：比较的主体定义、
对象对应 / alignment、实际运算、分母、一侧缺失时的解释，以及要保留的 evidence 粒度。框架可以
在明确声明后复用 Formula、GraphOperator、identity mapping 和后端机械能力，但不能仅根据
Formula 返回类型自动补写这些选择。未来能力采用普通 Metric、专用 comparison Formula 或其他
对象族，当前不作决定。

#### **不变量 (Invariants)**

1. Projection 与 ComparisonProjection 只读取已有 Pack evidence，不形成新事实或 Computation。
2. 自动 Metric 配对必须使用稳定 Formula identity、相同参数和无歧义 Pack coordinate；显示名称
   相同不构成配对依据。
3. 单边缺席只表示 Pack 没有该 evidence，不自动获得 zero / empty / undefined / not-applicable
   语义。
4. Comparison 下钻保持左右 evidence 独立；当前不隐藏 subject alignment、join 或差异运算。
5. Formula 返回类型不能唯一决定科研 Delta；可计算 Comparison / Delta 必须由用户显式声明。
6. Experiment-aware 拥有比较目的与坐标，Formula 与 graph backend 不替代研究者判断。

#### **拒绝的路径 (Rejected Alternatives)**

- **根据返回类型自动生成 Delta：** 相同 Mapping / Set / Partition 类型可以对应多种合理比较，
  类型信息不足以决定逐主体运算、分母和缺失语义。
- **把两个 Pack 的同名 Metric 自动配对：** 名称属于 authoring / presentation metadata，不能证明
  Formula、参数或实验角色相同。
- **在 ComparisonProjection 中隐藏 identity alignment：** 这会把新的科研假设伪装成呈现行为，
  并产生无法从任一 Pack evidence 重建的第三份结果。
- **把单边缺席解释成零或空集：** “没有执行 / 没有声明”与“执行后得到零 / 空”是不同事实。
- **把并列展示命名为 Delta：** Delta 暗示变化已经被计算，会让读者误以为框架拥有实际差异
  Formula 和主体对应证据。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查当前延后边界：

- 真实实验持续需要逐主体或成员级差异，且用户能够明确声明对象对应、运算、missing policy 与
  evidence contract；
- 多类 Formula 反复共享同一种差异代数，并能证明它不是偶然的结果类型相似；
- 两个 Packs 的独立下钻无法支持必要科研判断，必须形成新的联合证据；
- 外部机械库提供了可复用的 alignment / delta 能力，但 HelixPipe 仍能显式保留实验身份、总体、
  方向、类型和科研解释契约。

#### **明确延后 (Deferred)**

- Projection、ComparisonProjection、comparison coordinate 与 evidence reference 的最终 class、
  field、schema 和 API；
- summary、table、plot、Notebook、CLI、Web、MCP 与可视化布局；
- 跨 identity-space alignment、subject join、missing policy 与 relation equivalence；
- 用户定义可计算 Comparison / Delta 的 Formula、注册、执行和结果协议；
- 数学等价 Formula 的显式声明或兼容迁移机制。

#### **关联文档**

- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/adr/027-ligand-context-committed-scope-and-paired-graph-worlds.md`
- `docs/adr/028-metric-formula-registration-and-runtime-binding.md`
- `docs/adr/029-metric-pack-and-domain-scoped-computation-composition.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
- `docs/current_focus.md`
- `docs/notes/design/graph_diagnostics.md`
- `docs/notes/design/metric_execution.md`
