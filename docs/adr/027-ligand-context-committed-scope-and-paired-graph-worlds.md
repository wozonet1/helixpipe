### **ADR-027: 确立 ligand-context committed scope 与配对图世界**

**状态：** 已被 ADR-030 与 ADR-031 部分取代
（Partially superseded by ADR-030 and ADR-031）

**2026-07-23 后续修订：** [ADR-031](031-positive-graph-view-factory-expansion-and-pack-boundary.md)
保留本文的一次共同 compilation、唯一 PhysicalGraph、共同核心 DTI population、2×2 正交实验轴、
upstream augmentation、配对 Policy 与纯 DTI control。本文“先建立 ligand-context / DTI-only
committed scopes，再在每个 branch 内嵌套 LayerModes”的不对称架构解释不再是当前答案。
Population condition 与 relation-layer condition 现在共同形成 sibling `GraphWorldEnvelope`；
GraphScopeDefinition 在各 Envelope 内选择，Scope Transition 只比较共享同一规范 Envelope 的
Views。`GraphScopeDefinition` 术语与当前类型化表达边界见
[ADR-032](032-experiment-expression-tree-graph-anchoring-and-computation-lowering.md)；以下正文保留
当时形成 2×2 科研设计的历史推导。

**Comparison 后续修订：** 本文的 2×2 配对坐标、共享 Policy 与 comparison conditions 保持有效。
[ADR-030](030-pack-projection-and-comparison-boundary.md) 将当前自动 comparison 能力收紧为两个
DiagnosticPacks 的并列 ComparisonProjection；本文把 full-to-DTI-only Graph delta 列为当前必备
evidence 的表述不再要求框架自动计算统一 Delta。可计算 Delta 继续延后。

**决策形成日期：** 2026-07-19

**正式记录日期：** 2026-07-19

**Awareness basis：**

- Semantic authority: experiment-aware
- Supporting: biology-aware、graph-aware、computation-aware
- Recorded as: decision-time reasoning

**修订：**

- 补充 ADR-023 / ADR-024：Scope Transition 不只发生在同一 FrozenResearchGraph 内；在单一
  PhysicalGraph 的 canonical facts 已经成立后，也可以由 bound GraphView 形成 preserving /
  narrowing Query Scope Transition，再由 owning Pipeline 采纳为配对实验的 Committed Scope
  Transition。
- 保留 ADR-022 / ADR-023 的 augmentation sibling worlds 与 LayerMode 边界；ligand-context
  presence 是先于 augmentation 的独立实验轴，不进入 LayerMode。

#### **背景 (Context)**

当前 DTI 条件性增益实验不仅需要比较无增强与有增强，还需要判断额外 ligand context 本身提供了
什么。若分别从头运行“纯 DTI 数据”和“DTI + ligand 数据”两套编译流程，identity resolution、
ontology routing、relation resolution、候选选择或其他 Policy 差异都可能进入最终结果，图之间的
delta 也缺少共同 producer 坐标。

反过来，若 ligand 与 drug 数据先采用相同 Policy 完成 canonical compilation，再在唯一权威
PhysicalGraph 上建立配对实验分支，就可以让两个分支共享相同事实解释和 identity space：

```text
DTI + ligand sources
  -> shared canonical compilation
  -> one authoritative PhysicalGraph
       ├── ligand-context committed branch
       └── DTI-only committed branch
```

DTI-only branch 排除 ligand-only entities，并排除因这些实体被排除而不能继续满足端点闭合的
relations。若同一 entity 同时被记录为 drug 与 ligand，它仍是核心 DTI 研究对象，不能因为 ligand
身份而被排除。两个 committed branches 随后各自进入候选、freeze、base / augmentation 与 fold
实验。

这个设计仍有一个更严格的验证问题：DTI-only branch 是否与“除 source availability 外采用相同
Policy、但只提供 DTI 数据并从头 compile”的结果保持实验语义等价。只有回答这个问题，才能说明
ligand source 虽然参加了共享 compilation，却没有暗中改变核心 DTI 图。

#### **决策 (Decision)**

##### **1. 每次共同 compilation 只产生一个 PhysicalGraph 事实权威**

Ligand、drug 与其他声明来源先按相同 identity、ontology、normalization、resolution 和 score
Policy 完成 biology-aware compilation。通过合法性判断的 canonical entities 与 relations 共同形成
唯一权威 PhysicalGraph。

后续 DTI-only 选择不把已成立的 ligand facts 改写为无效事实，也不产生第二套 PhysicalGraph
truth。它表达“当前实验不使用哪些有效 facts”，因此属于 experiment population selection，
而不是 biology-aware record fate；未进入 DTI-only branch 的 facts 不写成 drop AuditFact。

##### **2. Ligand-context presence 由配对 committed scopes 表达**

同一个 PhysicalGraph producer 上建立两个端点闭合的 bound GraphViews：

```text
ligand-context branch
  -> 保留共同 PhysicalGraph 的完整实验总体
  -> preserving Query Scope Transition

DTI-only branch
  -> 保留核心 DTI entities / relations
  -> 排除 ligand-only entities
  -> 排除所有端点已被排除的 relations
  -> narrowing Query Scope Transition
```

View 本身保持只读。只有 owning Pipeline 正式采纳相应 ScopeState，并把它作为后续候选、freeze、
augmentation 与 fold 的权威实验总体时，才建立 sibling Committed Scope Transitions。

`drug` 相对于 `ligand-only` 的保留优先级属于这组配对 scope 的 experiment selection Policy：
同时具有 drug 与 ligand 身份的 entity 按 drug 研究对象保留。PhysicalGraph 仍保存其完整事实类型
与 provenance；实验 priority 不反向删除 biology-aware facts。任何会影响两个分支成员或下游
行为的 Policy computation 都必须应用同一保留优先级。

##### **3. Ligand-context 与 augmentation 是正交实验轴**

两个 committed branches 分别建立自己的候选、FrozenResearchGraph 与后续 LayerMode 条件：

```text
                       base        augmented
DTI-only               A           B
ligand-context         C           D
```

这四个图条件分别支持：

- `C` 相对 `A`：无增强条件下 ligand context 的差异；
- `D` 相对 `B`：有增强条件下 ligand context 的差异；
- `B` 相对 `A`、`D` 相对 `C`：两个 ligand-context 条件内的 augmentation 差异；
- 两组 augmentation delta 的差异：ligand context 与 augmentation 的交互证据。

该结构不把四个结果压成自动科研 verdict。HelixPipe 保存配对坐标、Graph delta 与 Metric
evidence，研究者仍负责解释这些差异是否支持具体主张。

两个 ligand-context branches 必须共享同一核心 DTI entity / target population、实验 assignment
与其他比较条件。各分支内部的 base / augmented 条件继续遵守 ADR-022 / ADR-023：共享该分支的
FrozenResearchGraph frozen membership，只通过 LayerMode 改变 augmentation relation layers。

##### **4. 纯 DTI 从头 compilation 是 DTI-only branch 的跨编译等价对照**

除 source availability 这一声明变量外，纯 DTI control 与共同 compilation 使用相同的展开后
Policy、ontology、priority、算法版本与行为条件：

```text
pure_dti
  = compile(DTI sources only)

forked_dti_only
  = commit(
      DTI-only GraphView(
        compile(DTI + ligand sources)
      )
    )
```

二者不要求 Result payload、Audit、type/source provenance 或物理存储逐字节相同，但必须满足：

1. 每个核心 DTI entity 都能通过 canonical identity 或稳定 canonical mapping 一一对应，不能多出
   或缺少核心研究对象；
2. 映射后的核心 DTI relations 在端点、relation type、canonical direction、membership 和所有
   会影响下游实验的语义值上对应；
3. 允许的额外 type/source 双来源标记、provenance 与 Audit evidence 只能增加解释信息，不能改变
   后续 Policy、scope、augmentation、Metric 或 exporter 的行为。

同一 PhysicalGraph 内还必须满足更强的精确关系：

```text
full branch 在 core DTI universe 上的端点闭合投影
  = forked DTI-only branch
```

若纯 DTI control 与 forked DTI-only 无法达到上述实验语义等价，ligand source 已经影响核心 DTI
编译语义；在解释 ligand-context 增益前必须先定位并披露该耦合。

##### **5. 配对实验的 Policy 在执行前绑定，运行中不得回写**

影响这组配对比较的 Policy 必须从共享初始 config、ontology、版本、seed 与其他声明条件确定，并在
相关 Computation 执行前完成绑定。执行过程只能机械应用已经绑定的 Policy：

- 中间 Metric、delta、branch result 或模型结果不能回写并修改同一个 bound Policy；
- 若需要数据驱动选择，其规则与允许读取的 evidence 必须事先声明，并对可比较分支对称应用；
- 新声明形成新的下游 Policy / Computation identity，不能改写已经执行的上游身份和 provenance。

DTI-only branch 建立后，后续 Policy、augmentation 与其他 Computation 不得重新引入被排除的
ligand entities / relations，也不得通过只存在于 ligand-context 的属性、type/source 标记或
provenance 间接改变 DTI-only branch 的行为。允许保留的额外 provenance 必须是非行为性的。

##### **6. Diagnostics 负责验证配对关系，不替代科研判断**

每个 committed branch、FrozenResearchGraph、LayerMode 和后续 committed scope 继续遵守持续
graph-aware diagnostics 义务。跨分支 comparison 至少需要：

- entity / relation 对应与端点闭合 evidence；
- full-to-DTI-only 的 Graph delta；
- pure DTI control 与 forked DTI-only 的语义等价 evidence；
- 在明确 branch、LayerMode、scope 和 comparison reference 上绑定的规模、组成、连通、度数与
  后续适用 Metrics。

MetricFormula 仍只消费 bound GraphView 的匿名形式总体；`drug`、`ligand`、source 与具体 identity
选择停在 GraphView / experiment comparison 侧，不进入通用连通或其他图公式。

#### **不变量 (Invariants)**

1. 同一次共同 compilation 只有一个保存全部有效 canonical facts 的权威 PhysicalGraph。
2. Ligand-context 与 DTI-only 是从同一 PhysicalGraph producer 建立的 sibling committed scopes；
   前者 preserving，后者 narrowing。
3. DTI-only 排除 ligand-only entities 与失去端点闭合的 relations；同时具有 drug 与 ligand 身份
   的 entity 按 drug 研究对象保留。
4. Ligand-context presence 与 augmentation 是不同实验轴；LayerMode 不吸收 ligand-context
   membership。
5. 两个 branches 共享核心 DTI population、target assignment 与其他比较条件；每个 branch 内的
   base / augmented 条件共享自己的 FrozenResearchGraph。
6. Pure DTI control 与 forked DTI-only 必须达到核心 entities / relations 的实验语义等价；额外
   provenance 不得影响行为。
7. 配对比较的 bound Policies 不可被运行结果回写；DTI-only 后续计算不得重新引入或间接使用被
   排除的 ligand context。
8. 每个新 graph world 与 Committed Scope Transition 都必须完成适用 diagnostics。

#### **拒绝的路径 (Rejected Alternatives)**

- **把 ligand-context 与 DTI-only 分别作为默认的独立完整编译运行：** 两条 lineage 缺少共同
  producer，identity、Policy 和候选差异会与 ligand-context 因子混合，delta 也更难解释。纯 DTI
  从头 compilation 保留为等价验证 control，而不是主要四格实验的唯一构造方式。
- **从共同 compilation 产生两份彼此竞争的 PhysicalGraph truth：** DTI-only 排除的是本实验不
  使用的有效 facts，不是重新判断 ligand facts 无效；两份事实权威会混淆 biology-aware factual
  validity 与 experiment-aware population selection。
- **把 ligand-context presence 放入 LayerMode：** LayerMode 只控制 FrozenResearchGraph 上允许
  读取的 relation layers；ligand-context branch 已经改变 canonical entity / base-relation scope。
- **只比较节点数或边数来声明等价：** 相同数量不能证明 entity、relation、方向与实验语义对应。
- **运行后依据 Metric 或模型结果修改既有 Policy：** 会让比较条件依赖待解释结果，破坏
  Computation identity、对称性与可重放性。
- **用全局 ontology 覆盖删除 dual-role entity 的 ligand 事实：** 实验 scope priority 只决定当前
  branch 是否保留 entity，不应反向删除 PhysicalGraph 中已经成立的事实类型和 provenance。

#### **后果 (Consequences)**

**正面影响：**

- Ligand-context 与 augmentation 可以在稳定 2×2 坐标上进行配对 delta / Metric 比较；
- 共同 compilation 使核心 canonical identities、relations 与 provenance 可以直接对齐；
- 纯 DTI control 提供比内部 projection equality 更严格的污染检查；
- PhysicalGraph factual authority、experiment scope 与 LayerMode 各自保持单一职责。

**负面影响/权衡：**

- 每个 ligand-context branch 需要自己的 candidate / freeze / augmentation lineage，同时必须保持
  核心 population 和 assignment 对齐；
- 双来源 type / provenance 必须区分解释性差异与会改变行为的差异；
- 若 ligand source 参与了核心 DTI identity 或 relation resolution，跨编译等价可能失败并限制
  ligand-context 实验的可归因范围。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 科研问题明确要求比较“从未接入 ligand source”的完整流程效应，而不是共享 compilation 后的
  downstream ligand-context availability；
- 核心 DTI identity / relation resolution 必须依赖 ligand source，无法通过 ontology priority 与
  stable mapping 达到跨编译语义等价；
- 某类必要 augmentation 天然依赖被排除 ligand context，无法在不改变实验因子的情况下形成四个
  合法条件；
- 两个 ligand-context branches 无法共享核心 population、target assignment 或其他必要比较坐标。

#### **明确延后 (Deferred)**

- DTI-only GraphView、comparison plan、等价 evidence 与 Policy 的最终 class、field、schema 和 API；
- 具体 ligand / drug ontology 字段、priority 配置语法和 source adapter；
- candidate、freeze、augmentation 与 fold 的具体执行编排；
- 默认 Metric preset、阈值、report 和可视化；
- 纯 DTI control 的自动化验证实现。

#### **关联文档**

- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/022-frozen-research-graph-augmentation-branches.md`
- `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
- `docs/notes/design/graph_diagnostics.md`
