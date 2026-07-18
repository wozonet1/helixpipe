### **ADR-022: 冻结研究图内的增强层与 sibling visibility branches**

**状态：** 部分由 ADR-023 取代 (Partially superseded by ADR-023)

**决策形成日期：** 2026-07-17

**正式补录日期：** 2026-07-18

**Awareness basis：**

- Governing: experiment-aware
- Supporting: graph-aware、computation-aware
- Recorded as: decision-time reasoning

**修订：** ADR-015 的独立 `AugmentedGraph` 资产假设，以及 ADR-018 的冻结研究图后增强顺序

**后续状态：** 本文关于 FrozenResearchGraph 保存 task-independent augmentation layers、
augmentation sibling derivation、fold-specific augmentation ownership 和 frozen membership
只能保持或收紧的决定继续有效。[ADR-023](023-layer-modes-scope-transitions-and-task-projections.md)
取代 freeze 后 `base-visible / augmented-visible visibility branches` 的顶层术语与
Definition 归属：当前由绑定时的 `LayerMode` 声明允许读取的关系层组合，
GraphViewDefinition 只保存与模式解耦的查询公式；本文旧称 `Scope Relation` 的概念当前命名为
`Committed Scope Transition`，只读 View 自身的范围变化则由 ADR-023 命名为
`Query Scope Transition`。

#### **背景 (Context)**

ADR-015 最初把 `PhysicalGraph -> AugmentedGraph -> TaskGraph` 作为主要 graph view 分层；
ADR-018 随后确定研究子图必须先生成候选、检查增强条件、选择并冻结。进一步讨论发现，如果增强
只在冻结之后才成为一个独立通用 Pipeline，会产生不协调：

1. 候选研究子图的选择本来就必须观察 task-independent augmentation 条件；冻结产物若不保存或
   稳定引用这些增强层，就不能完整重放当时的选择依据。
2. 无增强与有增强实验需要共享同一研究子图和 fold；若增强被建模为线性主干上的就地扩张，
   两个实验条件会变成前后状态，而不是可公平比较的同源分支。
3. 某些增强完全独立于 task/fold，另一些增强受 split、holdout 或 leakage 约束。把它们都放进
   一个全局 Augmentation Pipeline 会抹平这一差异。
4. Pipeline 边界应对应自洽 checkpoint 产物，而不是因为出现一个算法名称就自动成立。

因此，需要同时固定增强事实保存位置、读取可见性和 per-fold 增强的所有权。

#### **决策 (Decision)**

##### **1. FrozenResearchGraph 是候选选择后的自洽图世界**

研究子图选择和 freeze 发生在 fold split 之前。冻结产物固定：

- 上游 PhysicalGraph producer；
- 研究成员范围，即选定的 canonical entities / nodes 与 canonical base relations / edges
  （`frozen membership`），以及选择依据；
- 候选生成与选择所需的 policy、seed 和报告引用；
- 候选选择时已经需要观察的 task-independent augmentation layers；
- 恢复这些 base facts 与 augmentation layers 所需的 manifest / provenance。

增强层可以通过共享存储、逻辑 delta 或可重放 computation 恢复，不要求物理复制一份完整图。

##### **2. Augmentation 是同源 sibling 上的数据世界派生**

Task-independent augmentation facts 的生成首先具有以下逻辑 lineage：

```text
candidate base world
  ├── base lineage：继续引用 base producer
  └── augmented lineage：
        AugmentationComponent(base producer)
          -> augmentation layer / delta
```

`Sibling Fork` 只描述两个 lineage 共享同一个输入 producer，不是需要执行或产生 Result 的动作。
Base lineage 不需要复制一次原图；augmented lineage 则由 owning Component 产生新的
Data World Derivation。物理上可以只保存共享 base 与 augmentation delta。

由于候选研究子图的选择已经需要观察 task-independent augmentation 条件，选定的 canonical
entities 与 canonical base relations 形成 FrozenResearchGraph 的 frozen membership；相应
augmentation layers 也由该 FrozenResearchGraph 稳定保存或引用。Freeze 后，无增强和有增强
实验从同一个 FrozenResearchGraph producer 建立 visibility branches：

```text
FrozenResearchGraph
  ├── base-visible QueryView
  └── augmented-visible QueryView
```

`GraphViewDefinition` 决定当前 branch 可以读取哪些 base relations、augmentation layers、features
和其他资产。`GraphViewComputation` 再按 ADR-019/020 绑定具体 FrozenResearchGraph producer 和
当前 Sequential Context Hub。

“增强层已经计算并保存”不等于“所有实验都能读取”。这些 freeze 后的 QueryViews 只改变
visibility，不再执行一次 augmentation，也不产生新的 Data World Derivation。

##### **3. Scope Relation 只比较 frozen membership 的保持或收紧**

本 ADR 中的 scope 严格指当前 lineage 承诺从同一 FrozenResearchGraph 的 frozen membership
继续使用哪些 canonical entities 与 canonical base relations。它不包含 augmentation layer 是否
可见，也不等于当前物理载荷中 derived facts 的数量。输入、输出数据世界之间的 Scope Relation
只能是：

```text
scope(output) = scope(input)   -> preserve
scope(output) ⊂ scope(input)   -> narrow（输出只保留输入中的一部分）
```

Sample、split、mask、role assignment 或 pruning 只有在 owning Component / Pipeline 把结果固定为
新的下游数据世界时，才形成 Scope Narrowing。QueryView 临时隐藏对象不改变后续共同 scope。
同一 branch 不能扩大 scope；需要重新使用更多 frozen members 时，必须从仍包含这些对象的更早
producer 建立 sibling lineage。

Augmentation 增加 derived edges / features，但 base 与 augmented siblings 共享同一个
FrozenResearchGraph 和 frozen membership，因此它是数据内容派生和 visibility 差异，不是 scope
扩张。每个 sibling lineage 后续再分别遵守 preserve / narrow 关系。

##### **4. Fold-specific augmentation 属于 per-fold TaskGraph Pipeline**

依赖 split、fold、holdout、cold-start、temporal 或 leakage policy 的增强边，不成为
FrozenResearchGraph 的通用 augmentation layer。它们由对应 per-fold TaskGraph Pipeline 作为
task-local Data World Derivation 产生：fold base lineage 继续引用合法 base world，augmented
sibling 由 owning Component 生成 task-local delta，并只对合法 QueryViews 可见。两者仍共享该
fold 已经从 FrozenResearchGraph frozen membership 中确定的成员子集。

因此，HelixPipe 不要求一个独立的通用 Augmentation Pipeline：

- task-independent augmentation 随 FrozenResearchGraph 的自洽产物保存；
- base / augmented 对比由 sibling QueryViews 表达；
- task-dependent augmentation 归 per-fold Pipeline。

若未来出现自身形成独立、可跨多个研究图消费且需要完整 checkpoint 的增强产物，仍可以建立专门
Pipeline，但那是由产物闭合性决定的例外，不是所有 augmentation 的默认结构。

##### **5. 增强事实、范围选择与 Audit 分层**

生成或实质改变 augmentation facts 的 Data World Derivation 由 owning Component 负责；该
Component 可以 author 对应 AuditFact。正常的 base / augmented visibility、研究子图成员选择和
fold masking 不表示 source record 无效，进入 manifest、provenance 和 Metrics，不写成 drop
AuditFact。

#### **不变量 (Invariants)**

1. 所有正式 folds 共享同一个 FrozenResearchGraph。
2. 无增强与有增强条件共享同一 FrozenResearchGraph frozen membership；augmentation 改变
   derived content，freeze 后的 QueryViews 只改变 visibility。
3. task-independent 与 fold-specific augmentation 不混入同一所有权边界。
4. 同一可比 lineage 的 Scope Relation 只能是 preserve 或 narrow；QueryView 不产生 Scope
   Narrowing。
5. 是否需要 Pipeline 由 checkpoint 产物闭合性决定，不由算法名称决定。

#### **拒绝的路径 (Rejected Alternatives)**

- **冻结后再建立统一线性 Augmentation Pipeline：** 候选选择已经依赖增强条件，冻结产物会缺少
  自己选择依据的一部分；base/augmented 也会被误建模为前后状态。
- **把所有 augmentation 都写进 FrozenResearchGraph：** fold-specific 或 leakage-constrained
  增强会绕过 task protocol。
- **把 augmentation 内容增加解释为 scope 扩张：** 混淆 derived content、visibility 与共同
  frozen membership，也使此前排除对象是否可以回流变得无法判断。
- **为每个 visibility branch 复制全量图：** 把语义分支错误绑定到物理存储，失去 lazy View 和
  共享存储能力。

#### **后果 (Consequences)**

**正面影响：**

- 候选选择、冻结、增强对比和 fold 实验使用同一个可重放图世界。
- 无增强 / 有增强比较不再混入 frozen membership 的变化。
- 后端可以共享 base data 和 augmentation layers，只物化必要 delta。
- task-independent 与 leakage-constrained 增强的责任边界清楚。

**负面影响/权衡：**

- FrozenResearchGraph manifest 必须能够区分 base facts、augmentation layers 和 visibility。
- 实现需要验证 sibling branches 在 View、Metric、checkpoint 和 exporter 中保持同一比较坐标。
- 个别特殊增强是否形成独立 Pipeline，需要按产物闭合性逐案判断。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 某类 task-independent augmentation 无法随 FrozenResearchGraph 稳定恢复或引用；
- 某类 augmentation 必须引入不属于 FrozenResearchGraph frozen membership 的新 research
  subjects，导致 Data World Derivation、Scope Relation 与 visibility 无法继续分层；
- 某类正式实验必须在同一 lineage 中重新引入此前排除的 base facts，且 sibling fork 无法表达；
- 独立 Augmentation Pipeline 被多个研究流程稳定复用，并形成无法归入 FrozenResearchGraph 或
  per-fold Pipeline 的自洽 checkpoint 产物。

#### **关联文档**

- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/architecture/design_principles.md`
- `docs/glossary.md`
- `docs/architecture/decision_map.md`
