### **ADR-014: 确立 protocol-aware fold view 与 leakage audit 语义**

**状态：** 已被 ADR-019、ADR-021 部分取代 (Partially superseded)

**日期：** 2026-07-02

**Awareness basis：**

- Governing: experiment-aware
- Supporting: graph-aware
- Recorded as: decision-time reasoning；当时以 protocol-aware fold view 表达该实验关注。

**仍然有效：**

- HelixPipe 拥有 protocol、fold identity、negative sampling 与 leakage policy；
- fold 是实验 View 的维度，不是一个独立 Component；
- 当前 fold 不可见不表示 PhysicalGraph fact 无效。

**已不再有效：**

- `TaskRecordPartitioner -> EvaluableLabelSplitter -> BackgroundLeakageFilter` 是未来固定的
  Component / Step 边界；
- fold-hidden edge 通过 drop audit 表达；
- Step summary 是 fold view 的稳定结果。

当前 fold View、FoldPlan 和 visibility action 见 ADR-019；正常 visibility 与 data-change
AuditFact 的边界见 ADR-021。本文只把 `GraphViewDelta` 列为未来可能能力，并未决定自动 Delta
契约；后来形成的双 Pack Comparison 与可计算 Delta 延后边界由 ADR-030 独立拥有，不构成对本文
已接受答案的取代。以下正文保留当时实现模型。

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

Component 继续表示责任来源，例如：

- `TaskRecordPartitioner`
- `EvaluableLabelSplitter`
- `BackgroundLeakageFilter`
- future `NegativeSampler`

这样 `AuditTrail` 未来可以同时支持 per-fold 查询、cross-fold 比较和 component-level drilldown。

##### **3. SplitRecordsStep 是 fold view 的局部编排器**

`split_records` step 回答的是：“当前 sampled relation records 如何形成一个 protocol-conditioned fold view？”

它可以由多个紧密互补的 component 组成：

```text
TaskRecordPartitioner
  -> EvaluableLabelSplitter
  -> BackgroundLeakageFilter
```

这些 component 存在顺序依赖，但共同回答同一个审计问题，因此属于同一个 step。Step 顶层 summary 表达 fold view overview；component summaries 保留内部细节。

##### **4. Background leakage filtering 是实验可见图控制**

Background edges 不是简单的训练集补充。它们会进入 train graph 或 message passing context，因此在 cold-start protocol 下必须服从 leakage policy。

当 strict cold-start 要求隐藏 cold-start entities 时，任何连接 cold-start entity 的 background edge 都不应进入 train graph。被阻断的边应以稳定 reason code 审计，例如：

```text
leaky_background_edge
```

这类 drop 不表示 physical graph 中的 relation fact 无效；它只表示该 fact 在当前 fold view 中不可见。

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
- Fold view 可以被 audit、diagnostics 和未来 `GraphViewDelta` 查询统一识别。
- Background leakage policy 成为可解释实验条件，而不是隐藏在 split 脚本中的过滤细节。
- 当前 fold view 中“不可见不等于无效”的规则被固定为 leakage audit 语义，并与 `ADR-015` 的 graph-view 总边界保持一致。

**负面影响/权衡：**

- Task graph split 比普通 train/test split 更复杂，需要保留 view metadata 和 component summaries。
- Baseline 适配需要遵守外部 fold 输入契约，不能简单复用 baseline 原始内部 split。
- Augmentation 进入模型可见图前需要额外 materialization policy，短期会增加实现步骤。

#### **关联文档**

- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/adr/023-layer-modes-scope-transitions-and-task-projections.md`
- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
