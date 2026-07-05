# HelixPipe 当前执行计划

> 更新时间：2026-07-02。本文记录 `audit-view` worktree 在当前阶段最值得推进的执行路线。
> 目标不是扩写长期愿景，而是在 2026-07-10 前做出一个小而硬的 audit-view / graph-view
> 语义样板。

---

## 当前上下文

- 分支：`audit-view`
- 工作区：`/e/zhucj/helixpipe_all/audit-view`
- 当前主线：从 entity validation component 化，推进到最小 audit-view API 的需求成型。
- 近期基线：
  - `split_records` 已经用 component summary + step overview projection 表达 fold 视图。
  - `validate_entities` 已经成为 physical graph 编译中的 auditable DTI step。
  - `AuditStepSummary.warnings` 已作为 step 编排 / dispatch / contract 问题的通用兜底字段。
  - molecule filtering 正在拆成 policy helper、criteria evaluator、component audit 三层。

---

## 当前判断

当前不要把目标写成完整 graph-view diagnostics 产品化。更合适的目标是：

> 用 `validate_entities` 和 `split_records` 两个真实 step，证明 HelixPipe 可以解释
> records 在数据编译过程中为什么被保留、丢弃、遮蔽或警告，并能把 component-level
> facts 投影成 step-level view。

这意味着接下来一周的重点不是铺开更多 pipeline，而是把一个可审计 view 的最小闭环打实：

- component summary 是事实来源。
- step summary 是面向用户的 overview projection。
- warning 是 step 编排 / dispatch / contract 异常，不是常规 drop 通道。
- capability 可以返回机械计算证据，但不掌握业务语义，也不是 audit 基本单元。
- view API 应从真实查询需求中长出来，暂不抽完整 DSL。

---

## 已完成基线

### 1. Task graph split audit 样板

状态：已完成。

结论：

- `split_records` 已经把 task graph split 语义拆到 component 层。
- step-level count 不再机械求和 component 中间流量，而是表达 fold view 的 overview。
- component summaries 保留 partition、label split、background leakage filter 的责任细节。

后续价值：

- 它是第一个 step overview projection 样板。
- 后续 view API 需要支持用户从 step overview 下钻到 component facts。

### 2. Entity validation component 化

状态：已完成主体结构，仍需细化 drop reason。

结论：

- `MoleculeEntityValidator` / `ProteinEntityValidator` 作为 entity validation component
  的两个内部 validator 是可接受的。
- `validate_entities` step 读取 graph ontology category，而不是维护手写 entity type 名单。
- 缺少 molecule 或 protein category 应 fail fast。
- 未知 entity type 通过 `AuditStepSummary.warnings` 记录为 contract / dispatch warning，
  不伪装成 component drop。

后续价值：

- 它是第二个真实 step，可用来验证 component summary、step warning、drop reason
  和 view 查询之间的边界。

### 3. Audit ownership 与语义边界

状态：已记录。

结论：

- component 是最小 audit 责任单元。
- step 是本地 pipeline orchestrator，并产出默认 overview projection。
- pipeline 拥有 `AuditTrail` append 点。
- audit context 只是坐标 helper，不持有运行状态。
- graph-view 语义已经在 ADR 中明确：task graph 不回写 physical facts，protocol /
  fold-conditioned visibility 应通过 task view / mask / reason 表达。

---

## 2026-07-10 前主目标

做出一个最小但真实的 audit-view 样板，使用户可以追问：

- 哪些 records 被 drop？
- 为什么被 drop？
- drop 属于哪个 component？
- step overview 如何投影 component facts？
- 哪些问题是 step warning，而不是业务 drop？

### M1. 细化 `validate_entities` drop reason

任务量：M

内容：

- 保持 capability 不理解 `FilteringConfig` 和业务语义。
- 将 molecule filtering 拆为：
  - policy helper：`FilteringConfig -> row-level criteria`
  - evaluator capability：`properties + criteria -> passed / failed criteria`
  - entity validation component：把 evaluator 证据翻译进 component audit。
- 将具体失败条件上浮到 audit summary，例如：
  - `MW_below_min`
  - `MW_above_max`
  - `LogP_below_min`
  - `LogP_above_max`
  - `HBD_above_max`
  - `HBA_above_max`
  - `QED_below_min`
  - `SA_Score_above_max`
  - `is_pains`
- 明确 sample records / metadata / failed condition counts 的放置方式。

验收：

- molecule property filter 不再只给粗粒度 drop。
- component summary 可以说明具体失败 criteria。
- processor / component 可以在各自语义位置构造 criteria，但底层 capability 只有唯一
  criteria evaluator。
- 目标测试通过。

### M2. 提炼最小 view API 需求形状

任务量：M

内容：

- 从 `validate_entities` 和 `split_records` 两个 step 反推查询需求。
- 不先做完整声明式 DSL。
- 优先支持少量明确查询：
  - by step
  - by component
  - by drop reason
  - warnings
  - sample records
  - step overview counts
- 明确 view API 读取的是 audit summaries / warning / metadata，而不是重新执行 pipeline。

验收：

- 能写出一个小的 API 草案或 helper 轮廓。
- 每个查询都能对应到现有真实 summary 字段。
- 没有为了单个 step 设计不可迁移的特殊结构。

### M3. 做出最小 Audit View 原型

任务量：M-L

内容：

- 提供一个轻量查询层，用于从 audit trail / step summary / component summary 中取出：
  - step overview
  - component facts
  - drop reason counts
  - warning records
  - sample records
- 先服务本地 diagnostics / review，不急着做用户界面或 dashboard。
- 让 `validate_entities` 与 `split_records` 都能通过同一套 view 方式解释。

验收：

- 至少两个真实 step 能被同一套 view 查询解释。
- view API 不改变 pipeline 执行语义。
- view API 不替代 component summary，也不把 warning 当作常规 drop。
- 目标测试通过。

---

## 当前优先级

### P0. 完成并审查 criteria / evaluator 重构

状态：进行中。

内容：

- 审查 `components/molecule_property_filtering/molecule_property_filterer_policy.py`
  的边界：它可以理解
  `FilteringConfig`，但不是 capability。
- 审查 `molecular_properties.py` 的边界：它只计算 property facts，不理解
  source policy 或 criteria schema。
- 审查 `criteria_evaluator.py` 的边界：它只机械评价 field / operator / value，
  不理解 molecule property schema。
- 审查 `components/molecule_property_filtering/molecule_property_filterer.py`
  的边界：filter component 负责 source-aware policy 组合和 audit 语义解释。
- 审查测试是否覆盖 failed criteria、source filtering config 自动发现、processor
  criteria 构造入口。

验收：

- `docs/review_ledger.md` 中对应文件被审完。
- 目标测试和格式检查通过。
- 提交时的 commit message 说明为什么采用 criteria-based evaluator，而不是让 capability
  读取 `FilteringConfig`。

### P1. 将 failed criteria 接入 component audit

状态：待开始。

内容：

- 设计 `AuditComponentSummary` 中 drop reason / sample records 的短期落点，同时把
  failed criteria 视为未来 `AuditFact.event.detail` 的结构化证据。
- 对 molecule property filtering 先使用 component-scoped event 语义：
  `event_type=dropped`、`event_code=molecule_property_criteria_failed`、
  `condition_code=<criterion_code>`。
- 避免把大量 record 明细塞进顶层 summary。
- 保留足够 sample，使 review 和未来 view API 能解释具体失败条件。
- 不把 failed criteria 作为自由 metadata 黑箱；未稳定字段才进入 `AuditFact.metadata`
  或当前 summary metadata。

验收：

- `validate_entities` 的 molecule filtering drop reason 可审计。
- sample 策略与现有 component summary 机制一致。
- 不引入新的全局 event ontology 或 event 表；event code 保持 component-scoped。

### P1. 从真实查询提炼 view helper

状态：待开始。

内容：

- 用 `validate_entities` 和 `split_records` 写出最小查询需求。
- 先做 helper / prototype，不急着命名为最终 `AuditView`。
- 将查询边界写进 review ledger 或 ADR 草案。

验收：

- 能回答 by step / by component / by reason / warning / sample records。
- 代码调用形状足够清楚，可以判断是否值得抽正式 API。

### P1. 固定 selector 作为 biological subject language

状态：设计已接受，代码迁移待开始。

内容：

- selector 是全框架 biological subject language，不再长期理解为 store-facing config。
- 目标命名为 `EntitySelector` / `RelationSelector`，去掉 `Config` 后缀；不额外引入
  `EntitySubjectSelector` / `RelationSubjectSelector` wrapper。
- `SubjectSelector` 只是类型含义：`EntitySelector | RelationSelector`。
- `EntitySelector` v0 保持小而结构化：`auth_ids`、`entity_types`、`categories`、
  `sources`。`LogicID` 属于 IDMapper / graph / training backend，不进入 selector 核心。
- `RelationSelector` v0 由 `source`、`target`、`relation_types`、`sources` 和
  `directed: bool = False` 表达；不以 relation record id、row id 或 graph edge id 为核心身份。
- `sources` v0 默认 any-match；exact/all source matching 等 operator 后续按真实需求扩展。

验收：

- 文档明确 selector 与 `LogicID` / graph id / row id 的关系：selector 表达 biological
  subject，backend 负责转换。
- selector 迁移作为 property/evaluator 收口后的独立代码改动，不混入当前未提交实现 diff。
- 后续 `AuditFact.subject_selector` 可以直接使用 `EntitySelector | RelationSelector`。

### P2. 文档 SSOT 轻量整理

状态：待开始。

内容：

- `glossary.md` 保留稳定术语和语义边界。
- `project_structure.md` 保留模块放置和所有权。
- `current_week_plan.md` 只记录短期执行路线。
- `review_ledger.md` 只记录当前 diff 审查和停车场。

验收：

- 同一条规则不需要在多个文档里同步维护。
- 新读者能区分长期定位、术语、当前计划和审查状态。

---

## 当前不做

- 不做完整 graph-view diagnostics 产品化。
- 不做完整声明式 query DSL。
- 不做 dashboard / report 层。
- 不一次性 component 化所有 pipeline。
- 不把 capability 变成 audit 基本单元。
- 不把 step warning 当成常规 drop 通道。
- 不把 task / fold-local visibility 决策回写为 physical graph facts。
- 不为 exporter 引入数据变更审计责任。

---

## 7 月 10 日验收标准

- 至少一个真实 component 能输出具体 drop condition counts。
- 至少一个 step 能同时展示 component drops 和 step warnings。
- 至少两个真实 step 验证 step overview projection 不是单例特化。
- 有一个最小 view helper / API 草案能查询 step、component、reason、warning 和 samples。
- `docs/review_ledger.md` 能清楚标记哪些文件已审、哪些问题仍在停车场。
- 目标测试通过。

---

## 7 月 10 日之后

后续再逐步推进：

- protocol-aware graph-view diagnostics。
- global physical facts 与 protocol / fold-conditioned task view 的查询区分。
- graph artifact、seed usage、delta 的 view API。
- diagnostics artifact 与 baseline exporter 的连接。
- Python 版本基线从 3.9 升级到 3.10 / 3.11 的可行性评估。

---

## 验证命令

当前 audit-view 主线的目标回归命令：

```text
env PYTHONPATH=src /e/zhucj/envs/nasnet-gnn/bin/python -m pytest tests/data_processing/services/test_entity_validator.py tests/data_processing/services/test_molecules_by_properties.py tests/data_processing/services/test_id_validation_service.py tests/diagnostics/test_audit.py tests/pipelines/test_main_pipeline.py
```

最近结果：

```text
36 passed, 23 warnings
```

配套格式检查：

```text
/e/zhucj/envs/nasnet-gnn/bin/python -m ruff check <changed files>
/e/zhucj/envs/nasnet-gnn/bin/python -m ruff format --check <changed files>
```
