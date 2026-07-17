### **ADR-015: 确立 data-centric graph view 语义边界**

**状态：** 已接受 (Accepted)

**日期：** 2026-07-02

**修订：** 2026-07-17。`AugmentedGraph` 不再暗示独立线性 Pipeline；task-independent
augmentation layers 随 FrozenResearchGraph 保存，base / augmented 由 sibling QueryViews 控制；
repair/prune 只有通过 owning Component 才能推进主干，artifact manifest 不建立第二套依赖身份。

#### **背景 (Context)**

HelixPipe 的近期设计已经从“把数据处理成模型输入”推进到“构造、审计和解释模型实际使用的数据图条件”。在这个过程中，`PhysicalGraph`、`AugmentedGraph`、`TaskGraph`、diagnostics、repair / pruning、seed 和 exporter 的边界容易发生混淆：

1. **graph layer 容易被误解为线性阶段**：`biology-aware`、`graph-aware`、`experiment-aware` 不是互斥阶段，而是从 record processing 起就同时存在、逐步落实的约束层。
2. **physical graph 容易被过度修剪**：如果把 full physical graph 当作直接训练图，就会把 protocol / fold-specific 的 graph-health policy 提前写入全局事实底座。
3. **augmentation 容易绕过实验协议**：相似边、共表达边等增强边可以全局生成候选，但只要会进入模型可见图，就必须服从 split、fold、holdout 和 leakage policy。
4. **task graph 容易污染事实图**：fold、mask、negative label、usage role 和 evaluation scope 属于实验视图，不应改变 physical facts 的有效性。
5. **artifact metadata 容易重复造统计口径**：如果每个 artifact manifest 自己扫描和解释图结构，diagnostics、repair、delta 和 export 之间会出现口径漂移。

因此，需要把 `docs/glossary.md` 中已经稳定下来的 graph view 术语收束为一条架构决策：HelixPipe 的 data-centric 核心对象不是单个固定训练图，而是一组有 provenance、diagnostics、protocol 和 fold 语义的 graph views。

#### **决策 (Decision)**

我们将采用 **data-centric graph view semantics** 作为 HelixPipe 后续图资产、诊断、修复和实验视图设计的边界规则。

这条决策的长期范式锚点不是某个具体 GNN 架构，而是“异构关系结构作为学习实验对象和
计算资源”这一更稳定的事实。Message passing GNN 是当前最自然的消费端，但 Graph
Transformer、GraphRAG、多模态 graph foundation model 或 foundation model + graph
adapter 只要真实使用图结构，也仍然需要明确 label edge、context edge、augmentation
edge、fold visibility、leakage boundary、entity / relation eligibility 和 task view
legality。因此，本 ADR 的 graph view 分层服务的是关系型学习的结构性约束，而不是某个
短期模型接口。

##### **1. 约束层不是互斥阶段**

HelixPipe 的数据主线按依赖关系递进：

```text
biology-aware record grounding
  -> graph-aware graph construction and diagnostics
  -> experiment-aware fold/view construction
```

但这三层不是互斥模块。`biology-aware`、`graph-aware` 和 `experiment-aware` 从一开始就是共同
约束，只是在不同阶段显性落实为不同 artifact、component-authored AuditFacts 及其 projection、
diagnostics snapshot 或 task view。

##### **2. Physical Graph 是 record-grounded 的事实底座**

`PhysicalGraph` 表示经过 Processor、IDMapper、RelationRecord 过滤、EdgeOntology 路由和基础 score 处理后的可信物理底图。

它的职责是作为后续 diagnostics、augmentation candidate generation、task graph construction 和 export 的共享事实底座，而不是直接承载每个实验协议下最优的训练图。

因此：

- 无效 entity、无法 canonicalize 的 identity、无法路由的 relation、无效 score 等质量或语义丢弃，应发生在 physical graph finalization 之前。
- finalized physical graph 中的 node / edge 后续不应再被解释为 invalid。
- global physical graph 的 graph-health pruning 应保守，只处理所有协议都共享的明显无效或不可用对象。
- protocol / fold-specific 的图健康控制应通过 view、mask、repair plan 和 repair reason 表达，而不是改写全局 physical graph。

##### **3. Augmentation layer 表达派生图事实，visibility branch 表达是否可见**

研究子图候选选择必须检查 augmentation 条件，因此 task-independent 派生边、相似性边、辅助边
或算法生成边随 FrozenResearchGraph 的自洽产物保存。`AugmentedGraph` 可以继续作为
augmented-visible QueryView / diagnostics target 的便捷名称，但不要求独立 Pipeline 或 checkpoint。

增强边必须保留 provenance，例如 `source_dataset`、`derived_by`、`normalization_strategy` 或 policy id。相似性边、共表达边等增强边是 entity-semantic derived edges，不应伪装成原始 relation record。

增强关系需要区分：

- **task-independent augmentation layers**：在研究子图候选选择和冻结时计算、保存和诊断。
- **base / augmented visibility branches**：从同一 FrozenResearchGraph 分叉，由
  `GraphViewDefinition` 决定是否可读增强 facts。
- **fold-specific augmentation delta**：只要增强边依赖当前 split、fold、holdout 或 leakage policy，
  就留在对应 FoldTaskGraph Pipeline 内。

Augmentation layer 不负责表达 train / test role、fold、negative label、mask 或 evaluation scope。
这些属于 `TaskGraph`。

##### **4. Task Graph 表达实验视图，不改写事实有效性**

`TaskGraph` 表示面向具体任务、split 或 fold 的实验图视图，例如 train graph、test labels、negative samples、cold-start entity set、evaluation scope、pool scope、mask 和 usage role。

它的职责是说明同一批 graph / relation facts 在当前实验协议中如何被使用，而不是重新判断这些 facts 是否有效。

因此：

- task graph 可以 split、mask、sample、assign role、generate label 或 export view。
- task graph 不应从 physical graph 中删除事实，也不应把 fold-local 决策回写为 global physical graph 的语义。
- task graph 从同一 FrozenResearchGraph 的 base / augmented layers 构造 fold-visible QueryViews；
  leakage-constrained augmentation 由该 fold 自身的 Pipeline 产生。

##### **5. GraphViewSnapshot / GraphViewDelta 是跨视图比较接口**

只要 physical graph、global augmentation candidates、fold augmented view、pruned view 或 task graph 能投影为统一 graph view schema，就可以生成 `GraphViewSnapshot`。

`GraphViewDelta` 应尽量复用同一套底层比较机制，比较 node、edge、source、degree、component、hub、mask、role change、blocked edge 和 repair reason 等变化。

解释模板可以随比较对象不同而变化，例如：

- `PhysicalGraph -> GlobalAugmentationCandidates`
- `GlobalAugmentationCandidates -> FoldAugmentedView`
- `FoldAugmentedView before pruning -> after pruning`
- `FoldAugmentedView fold_i -> fold_j`
- `PhysicalGraph -> final fold view`

底层 delta 机制通用，解释层保留场景语义。

##### **6. MetricResult 是结构计算值的 SSOT，Diagnostics 是终止观察工作流**

Physical graph、global augmentation candidates、protocol / fold-conditioned view 和 repair plan 都应被视为 graph artifacts。

Graph artifact manifest 主要记录执行后读取和 lineage 信息，例如 producing ComputationID、
artifact role、schema version、payload bindings、upstream ancestry 和 audit segment / ledger
reference。producer manifest 不反向保存执行后才产生的 Diagnostics ComputationIDs。下游
diagnostics/report/run index 可以引用 producer；逻辑依赖仍保持从下游指向 producer
ComputationID 或 ComputationHubID。

节点/边规模、degree、component、hub、source contribution、edge type 分布等计算值，应以对应
`MetricResult` 为单一事实来源。以 QueryView / Metric 为主体并最终停在观察结果的工作流可以把
这些值组织为 `DiagnosticsSnapshot`。

`RepairPolicy` / `PrunePolicy` 若要根据这些计算改变主干，应消费明确的 MetricComputation 作为
policy evidence，再由 owning Component 产出可追踪的 `RepairPlan`。这段闭环不是最终 Diagnostics；
Metric 仍保持只读，主干变化只由 Component 负责。

推荐闭环是：

```text
GraphArtifact
  -> policy MetricComputation
  -> Repair / Prune Component (owns policy + execution)
  -> new mainline GraphArtifact + RepairPlan evidence
  -> QueryView
  -> terminal Diagnostics / GraphViewDelta
```

##### **7. Seed usage 必须声明用途**

随机种子不应只作为裸 `seed` 记录。Computation config、manifest 或 diagnostics metadata 应逐步区分：

- 用于设计、调试、diagnostics 观察或 policy tuning 的 seed。
- 用于 policy 冻结后的最终评估 seed。

允许根据固定 seed 的 graph diagnostics 调整 graph construction policy，但这些 seeds 参与了策略设计这一事实必须记录。最终科研结论应在 policy 冻结后，通过未参与调参或另行声明的 evaluation seeds 重新评估。

#### **非目标 (Non-Goals)**

本 ADR 不要求立即实现完整 graph view API、声明式 query DSL、policy learning、meta-analysis 数据集或完整 repair/prune 框架。

本 ADR 也不把 `docs/research_positioning.md` 中的长期研究愿景转化为短期工程承诺。`research_positioning.md` 说明 HelixPipe 的生态位和方向；稳定工程概念仍以 `docs/glossary.md`、`docs/project_structure.md` 和本 ADR 为准。

#### **后果 (Consequences)**

**正面影响：**

- graph view 的事实层、增强层和实验层边界更清晰，减少 physical graph、augmented graph 和 task graph 的语义漂移。
- diagnostics、repair、artifact manifest 和 delta comparison 可以围绕同一套 graph view 语义演进，减少重复统计口径。
- exporter 保持训练运行适配角色，不拥有 split、negative sampling、leakage policy 或 graph repair 的实验设计语义。
- seed / policy metadata 进入可审计范围，降低 policy tuning 与最终评估混淆的风险。

**负面影响/权衡：**

- 需要在后续实现中持续区分 global artifact、candidate asset、fold-visible view 和 exported training view，短期命名和 manifest 字段会更严格。
- 一些 graph-health pruning 不能简单写成全局过滤步骤，而需要额外表达 protocol / fold-conditioned view、mask 或 repair plan。
- MetricResult 成为 artifact 结构计算值的 SSOT，会提高 metric identity、result schema 与 provenance
  契约的稳定性要求；Diagnostics 仍是终止观察工作流。

#### **关联文档**

- `docs/glossary.md`
- `docs/research_positioning.md`
- `docs/project_structure.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
