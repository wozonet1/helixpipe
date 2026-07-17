### **ADR-014: 确立 protocol-aware fold view 与 leakage audit 语义**

**状态：** 已接受；component 分解部分已被 ADR-019 取代

**日期：** 2026-07-02

> **后续修订（2026-07-13）：** 本 ADR 关于 HelixPipe 拥有 protocol / fold / leakage
> 语义、fold 是 View 维度、当前不可见不等于物理事实无效的结论继续有效。第 2、3 节中
> `TaskRecordPartitioner -> EvaluableLabelSplitter -> BackgroundLeakageFilter` 的拆分记录
> 了当时实现，不再作为未来 component 边界。ADR-019 将 fold 角色与可见性收束为一个完整
> 动作，由 per-fold PipelineComputation 绑定不可变 `GraphViewDefinition`；FoldPlan 只在这些
> children 成立后以 keyed parallel hub 组织它们。
>
> **2026-07-17 补充：** fold-hidden FrozenResearchGraph facts 属于 task visibility，不产生 drop
> AuditFact；原因进入 per-fold manifest / provenance / Metrics。

#### **背景 (Context)**

DTI benchmark 中，模型分数不只取决于模型结构，也取决于模型在当前 protocol / fold 下实际看见了什么数据图世界。

早期 split 逻辑容易被理解为普通 train / test 切分。但在 cold-start、background edges、negative sampling、augmentation 和 leakage policy 同时存在时，task graph construction 实际上是在构造 protocol-conditioned graph view。

如果不明确这一层语义，后续会出现几类问题：

1. baseline 仓库重新生成 fold 或 negative samples，导致评估协议漂移。
2. fold 被误建模为 component，导致 audit 责任来源和 view dimension 混淆。
3. background edges 在 cold-start 下绕过 holdout policy，形成隐性 leakage。
4. augmentation candidates 被无条件 materialize 到训练图，让 test-side structure 泄漏进 message passing graph。
5. task graph 修改 physical facts，把 fold-local 决策误写成全局图事实。

因此，需要把 protocol-aware fold view 作为 task graph 的核心语义，并把 leakage policy 纳入 audit。

#### **决策 (Decision)**

HelixPipe 将把 task graph split 视为 protocol-aware graph view construction，而不是普通数据切分脚本。

##### **1. HelixPipe 拥有评估协议与 fold identity**

HelixPipe 负责 DTI benchmark 的研究对象与评估协议，包括：

- split protocol
- fold identity
- cold-start entity scope
- evaluation scope
- pool scope
- negative sampling policy
- background edge visibility
- leakage strictness
- node ID mapping
- split manifest / provenance

Baseline repo 或 baseline adapter 只消费 HelixPipe 导出的 fold、graph、label 和 manifest。Baseline 侧不应重新定义 split、negative sampling、leakage policy 或 node mapping。

##### **2. Fold 是 view dimension，不是 component**

同一个 step 可以为多个 fold 产出平行 view。Fold 不代表执行责任来源，因此不应建模为 `component`。

Fold 信息应进入 step metadata，例如：

```text
view_kind = fold
view_id = fold_1
fold_idx = 1
fold_count = 5
split_protocol = cold
```

在当时实现中，Component 责任来源包括：

- `TaskRecordPartitioner`
- `EvaluableLabelSplitter`
- `BackgroundLeakageFilter`
- future `NegativeSampler`

这份列表只描述当时实现。长期查询仍应支持按 fold 和实际责任动作下钻，但不要求保留这三个
component 边界。

##### **3. SplitRecordsStep 是 fold view 的局部编排器**

`split_records` step 回答的是：“当前 sampled relation records 如何形成一个 protocol-conditioned fold view？”

以下链条记录当时实现，已被 ADR-019 的 `GraphViewDefinition` / FoldPlan 设计取代：

它可以由多个紧密互补的 component 组成：

```text
TaskRecordPartitioner
  -> EvaluableLabelSplitter
  -> BackgroundLeakageFilter
```

这些对象在当时实现中存在顺序依赖。未来不再要求它们作为三个完整 component 逐层修改
数据；统一动作可以通过相互约束的只读 View 生成答案角色与各阶段模型可见图。

##### **4. Background leakage filtering 是实验可见图控制**

Background edges 不是简单的训练集补充。它们会进入 train graph 或 message passing context，因此在 cold-start protocol 下必须服从 leakage policy。

当 strict cold-start 要求隐藏 cold-start entities 时，任何连接 cold-start entity 的 background edge
都不应进入 train-visible QueryView。被阻断、masked 或 assigned 到其他用途的关系仍是有效的
FrozenResearchGraph fact，不产生 drop AuditFact。其 visibility reason 应进入 per-fold
PipelineResult manifest / provenance，并可由只读 Metric / Diagnostics 查询，例如：

```text
leaky_background_edge
```

`leaky_background_edge` 在这里是 task visibility reason，不是 compilation drop reason。只有 source
record 在 biology -> graph compilation 中未能成为 PhysicalGraph fact 时，才由 Component-authored
AuditFact 解释其缺席。

##### **5. Seed 应记录为 fold view 条件**

当前 step 可以记录 `random_seed`，但长期应区分 seed usage，例如：

- design / debugging / policy tuning seed
- final evaluation seed

在 task graph audit 和 manifest 中，seed 不只是随机数；它是 fold view construction 的实验条件之一。

#### **非目标 (Non-Goals)**

本 ADR 不要求立即实现所有 CV protocol、augmentation materialization、negative sampler audit、fold-to-fold delta 或 graph repair policy。Physical / Augmented / Task Graph 的总边界由 `ADR-015` 记录；本文只固定 task graph split 中已经出现的 protocol / fold / leakage audit 语义。

当前目标是固定 task graph split 的语义边界：HelixPipe 拥有 protocol / fold / leakage policy，fold 是 view dimension，leakage filter 是 task view visibility 控制。

#### **后果 (Consequences)**

**正面影响：**

- DTI benchmark 的 split / fold / leakage 语义集中在 HelixPipe，减少 baseline adapter 漂移。
- Fold view 可以被 manifest / provenance、diagnostics 和未来 `GraphViewDelta` 查询统一识别。
- Background leakage policy 成为可解释实验条件，而不是隐藏在 split 脚本中的过滤细节。
- 当前 fold view 中“不可见不等于无效”的规则被固定为 task visibility 语义，并与 `ADR-015`
  的 graph-view 总边界保持一致。

**负面影响/权衡：**

- Task graph split 比普通 train/test split 更复杂，需要保留 view metadata、provenance 和可查询
  Metric evidence。
- Baseline 适配需要遵守外部 fold 输入契约，不能简单复用 baseline 原始内部 split。
- Augmentation 进入模型可见图前需要额外 materialization policy，短期会增加实现步骤。

#### **关联文档**

- `docs/glossary.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/project_structure.md`
- `docs/baseline_export_principles.md`
- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/015-data-centric-graph-view-semantics.md`
