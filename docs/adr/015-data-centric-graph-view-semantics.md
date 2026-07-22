### **ADR-015: 确立 data-centric graph view 语义边界**

**状态：** 已被 ADR-019、ADR-020、ADR-022、ADR-025、ADR-030 部分取代
(Partially superseded)

**日期：** 2026-07-02

**Awareness basis：**

- Governing: graph-aware
- Supporting: biology-aware、experiment-aware
- Recorded as: decision-time reasoning；本文已显式使用三种 awareness，只是它们的当前包含关系
  后来由 ADR-025 重新解释；本标签保留当时术语。

**仍然有效：**

- awareness / constraint layers 不是互斥阶段；
- PhysicalGraph 是 record-grounded 事实底座，TaskGraph 不改写全局事实有效性；
- graph view comparison 和 seed usage 需要保留实验语义。

**已不再有效：**

- `AugmentedGraph` 默认是独立线性 graph artifact / Pipeline；
- `DiagnosticsSnapshot` 是所有结构计算值的单一事实来源；
- artifact manifest、repair loop 和图视图使用独立于 Computation DAG 的身份。
- biology-aware、graph-aware、experiment-aware 没有动机包含关系，且从 record processing 起
  作为同一类约束共同成立；
- graph-aware 的根角色主要是 canonical graph 后的结构安全与检查线。
- `GraphViewDelta` 可以用一套通用底层机制自动推导 node、edge、属性和 Metric 结果变化。

当前 Metric / View / Component 边界见 ADR-019，Computation / Result / manifest 身份见 ADR-020，
FrozenResearchGraph 内的 augmentation sibling branches 见 ADR-022；当前 awareness 动机根、
语义主导权与关系模型见 ADR-025；当前 Pack Projection、双 Pack Comparison 与可计算 Delta 延后
边界见 ADR-030。以下正文保留原始决定。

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

##### **1. 约束层不是互斥阶段**

HelixPipe 的数据主线按依赖关系递进：

```text
biology-aware record grounding
  -> graph-aware graph construction and diagnostics
  -> experiment-aware fold/view construction
```

但这三层不是互斥模块。`biology-aware`、`graph-aware` 和 `experiment-aware` 从一开始就是共同约束，只是在不同阶段显性落实为不同 artifact、audit summary、diagnostics snapshot 或 task view。

##### **2. Physical Graph 是 record-grounded 的事实底座**

`PhysicalGraph` 表示经过 Processor、IDMapper、RelationRecord 过滤、EdgeOntology 路由和基础 score 处理后的可信物理底图。

它的职责是作为后续 diagnostics、augmentation candidate generation、task graph construction 和 export 的共享事实底座，而不是直接承载每个实验协议下最优的训练图。

因此：

- 无效 entity、无法 canonicalize 的 identity、无法路由的 relation、无效 score 等质量或语义丢弃，应发生在 physical graph finalization 之前。
- finalized physical graph 中的 node / edge 后续不应再被解释为 invalid。
- global physical graph 的 graph-health pruning 应保守，只处理所有协议都共享的明显无效或不可用对象。
- protocol / fold-specific 的图健康控制应通过 view、mask、repair plan 和 repair reason 表达，而不是改写全局 physical graph。

##### **3. Augmented Graph 表达派生图事实，不表达实验角色**

`AugmentedGraph` 表示在 finalized physical graph 上加入派生边、相似性边、辅助边或算法生成边后的建模图资产。

增强边必须保留 provenance，例如 `source_dataset`、`derived_by`、`normalization_strategy` 或 policy id。相似性边、共表达边等增强边是 entity-semantic derived edges，不应伪装成原始 relation record。

增强关系需要区分：

- **global augmentation candidates**：可以全局计算、缓存和诊断，用于观察增强候选对图结构的潜在影响。
- **protocol / fold-visible materialization**：只要增强边会进入训练图、message passing 或模型可见世界，就必须服从当前 split、fold、holdout 和 leakage policy。

`AugmentedGraph` 不负责表达 train / test role、fold、negative label、mask 或 evaluation scope。这些属于 `TaskGraph`。

##### **4. Task Graph 表达实验视图，不改写事实有效性**

`TaskGraph` 表示面向具体任务、split 或 fold 的实验图视图，例如 train graph、test labels、negative samples、cold-start entity set、evaluation scope、pool scope、mask 和 usage role。

它的职责是说明同一批 graph / relation facts 在当前实验协议中如何被使用，而不是重新判断这些 facts 是否有效。

因此：

- task graph 可以 split、mask、sample、assign role、generate label 或 export view。
- task graph 不应从 physical graph 中删除事实，也不应把 fold-local 决策回写为 global physical graph 的语义。
- task graph 可以消费 global augmentation candidates，但不应默认消费一个无条件 materialized 的全局 augmented graph。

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

##### **6. Diagnostics 是 graph artifact metadata 的 SSOT**

Physical graph、global augmentation candidates、protocol / fold-conditioned view 和 repair plan 都应被视为 graph artifacts。

Graph artifact manifest 主要记录索引和 lineage，例如 artifact id、artifact type、schema version、input artifact ids、config hash、policy hash、diagnostics snapshot id、repair plan id 和 audit trail id。

节点/边规模、degree、component、hub、source contribution、edge type 分布等统计信息，应以 `DiagnosticsSnapshot` 为单一事实来源。`RepairPolicy` / `PrunePolicy` 应消费 diagnostics view，并产出可追踪的 `RepairPlan`。

推荐闭环是：

```text
GraphArtifact
  -> DiagnosticsSnapshot
  -> RepairPolicy / PrunePolicy
  -> RepairPlan
  -> GraphViewArtifact
  -> GraphViewDelta
```

##### **7. Seed usage 必须声明用途**

随机种子不应只作为裸 `seed` 记录。manifest、audit 或 diagnostics metadata 应逐步区分：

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
- diagnostics 从报告展示层上升为 artifact metadata 的 SSOT，会提高 diagnostics schema 的稳定性要求。

#### **关联文档**

- `docs/glossary.md`
- `docs/research_positioning.md`
- `docs/project_structure.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/022-frozen-research-graph-augmentation-branches.md`
