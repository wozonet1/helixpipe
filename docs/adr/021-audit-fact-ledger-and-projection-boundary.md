### **ADR-021: 以 AuditFact / AuditLedger 取代流程内 summary 层级**

**状态：** 已接受 (Accepted)

**决策形成日期：** 2026-07-06

**正式补录日期：** 2026-07-18

**Current awareness mapping：**

- Governing: biology-aware
- Supporting: computation-aware
- Mapping note: 2026-07-17 retrospective index；biology-aware 的明确上浮规则晚于
  2026-07-06 的 Fact / Ledger 决定，本映射不改写当时的推导。

**取代：** ADR-013 的 `AuditTrail -> AuditStepSummary -> AuditComponentSummary` 核心模型。

**对更早 ADR 的修订关系：** 本文同时部分取代 ADR-012 的 Component / Step summary 返回契约、
ADR-014 的 fold-hidden edge drop audit、ADR-016 的 `AuditComponentSummary` 动作表达，以及
ADR-018 中把正常候选选择记录为 data-change Audit 的回答。

#### **背景 (Context)**

ADR-013 最初把审计组织为 run-level `AuditTrail`、step-level summary 和 component-level
summary。该模型解决了早期审计信息散落的问题，但真实实现暴露出几个更基础的矛盾：

1. Summary 同时承担事实、展示和流程返回值，导致修改报告口径时也像是在修改数据事实。
2. Step summary 必须理解多个 Component 的中间流量，顺序动作的 count 又不能机械相加，因而
   每个 Step 都需要维护特制 builder。
3. 用户需要按 record、entity、relation、component、condition 和来源下钻；聚合 summary 无法
   作为这些查询的完整底座。
4. 如果 Step 或 Pipeline 在流程中保存自己的稳定 summary，Audit 会形成与实际数据结果平行的
   第二套状态树。
5. Diagnostics 需要读取审计证据，但不应为了展示而反向修改 data compilation 的审计状态。

因此，问题不是给旧 summary 增加更多字段，而是把“数据处理事实”和“用户如何观察这些事实”
分成两个方向。

#### **决策 (Decision)**

##### **1. AuditFact 是 Component author 的 record-level 责任事实**

会改变或解释 source record 命运的 owning Component，在执行过程中 author `AuditFact`。
Fact 至少保留：

```text
context
subject_selector
event
metadata
```

- `context` 提供 data layer、pipeline step、component 和必要 run 坐标，但不持有运行状态。
- `subject_selector` 定位被处理的 entity record 或 relation record。
- `event` 保存稳定的 event type、component-scoped event / condition code 和结构化 detail。
- `metadata` 只承载尚未稳定成公共字段的局部信息。

Component 可以调用机械 Capability，但 Capability 不因返回错误码或计算证据而自动成为 Audit
责任单元。完整 Component 解释机械证据，并决定哪些事实进入自己的返回结果。

##### **2. AuditLedger 是 append-only 的 run-level fact 容器**

Root run orchestrator 拥有共享 `AuditLedger`；独立运行的 Pipeline 在没有外部 Ledger 时可以创建
local ledger。Component 不持有或直接修改 Ledger，而是把 facts 随本次 Component result 返回。
Pipeline 拥有既定 append points 和自己的 audit segment。

这使事实写入保持单向：

```text
Component execution
  -> component-authored AuditFacts
  -> Pipeline append point
  -> AuditLedger
```

Step 只组织局部执行，不拥有独立 Ledger、稳定 audit result 或事实来源。

##### **3. Counts、samples、overview 和 report 都是只读 projection**

`AuditStepSummary`、`AuditComponentSummary` 和 `DropEvent` 不再是当前事实模型。常见的 input /
output / dropped counts、reason groups、samples、step overview 和 report sections，应从
`AuditLedger` facts 加必要 run metadata 查询得到。

Projection recipe 可以靠近领域语义，例如 entity eligibility overview，但它只能读取 facts：

- 不改变 Pipeline 控制流；
- 不追加或修改 AuditFact；
- 不成为第二份事实来源；
- 不要求 Step 拥有稳定 ResultBundle。

顺序 Component 的中间流量不能机械求和。Overview 应基于明确的 pipeline entrance / exit
语义或领域查询规则计算。

##### **4. Audit 与 Diagnostics 保持单向关系**

Audit 解释 biology -> graph compilation 中，Component 为什么没有让某个 source record 成为
canonical graph fact，或为什么对它进行了实质改变。

正常 research-scope selection、fold visibility、mask、role assignment 和未选择候选不表示
source record 或 PhysicalGraph fact 无效。这些证据进入 manifest、provenance、MetricResult 或
Diagnostics，而不写成 data-change AuditFact。

Diagnostics 可以读取 `AuditLedger` 和 projection，但终止于观察结果的 Diagnostics 不追加
data-change facts。若 Metric evidence 被 Component 消费并推进主干，fact authoring 责任仍属于
该 Component。

##### **5. Audit 语义与 Computation 复用语义分层**

本 ADR 决定 Audit 的事实模型和所有权。ADR-020 决定 Computation、ResultBundle、checkpoint 和
复用边界。

ComponentResultBundle 可以随 producing ComponentComputationID 整体复用，其中包括本次 data、
Audit segment、provenance 和必要统计。下游依赖仍引用 producer ComputationID，而不是
AuditFact、Ledger row、summary 或 ResultRef。

按单条 Fact 内容做复用不能在执行前跳过 Component，只能在执行后减少部分存储；它还会丢失
本次 input、policy 和因果位置。因此 AuditFact 不是独立计算复用块。

#### **不变量 (Invariants)**

1. 只有 owning data-affecting Component author data-change AuditFact。
2. Component 不持有 AuditLedger；Pipeline / run orchestrator 管理 append lifecycle。
3. Summary、count、sample 和 report 不成为第二事实来源。
4. 正常研究范围与 fold 可见性不伪装成 record invalidity。
5. Diagnostics 只读消费 Audit；它不通过写 AuditFact 推进主干。

#### **拒绝的路径 (Rejected Alternatives)**

- **继续扩展 AuditStepSummary / AuditComponentSummary：** 无法同时满足 record-level 下钻和
  展示口径演化，还会保留流程内第二状态树。
- **让 Step 根据 rejected side table 代替 Component author facts：** Step 缺少局部 policy
  解释权，会把真正的责任来源移到编排层。
- **让 Diagnostics 写 data-change facts：** 形成观察层反向改变编译事实的循环。
- **按 Fact 内容做细粒度计算复用：** 必须先执行才能比较，不能减少主要计算。

#### **后果 (Consequences)**

**正面影响：**

- 底层事实足够细，overview 和 report 可以按用户需要重新投影。
- Component、Step、Pipeline、Audit 和 Diagnostics 的所有权不再重叠。
- Audit 可以随 Component result 整体 checkpoint 和复用，又不成为下游依赖节点。

**负面影响/权衡：**

- 实现必须为 data-affecting Components 补齐稳定 event / condition / detail 契约。
- 常用 overview 需要框架查询或 projection recipe，不能依赖旧 summary builder。
- Ledger 查询和索引需要在真实数据规模下继续验证。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- record-level facts 无法表达某类必要的审计责任；
- 某类合法审计事实没有 owning Component，且不能通过调整 Component 边界解决；
- 实际查询证明 projection 无法在不恢复流程内 summary 状态的情况下满足性能要求。

#### **关联文档**

- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/architecture/design_principles.md`
- `docs/glossary.md`
- `docs/architecture/decision_map.md`
