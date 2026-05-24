# HelixPipe 当前周执行计划

> 时间范围：2026-05-23 起的一周左右。本文不是长期路线图，而是把当前最值得推进的一周工作拆成可执行任务。

---

## 本周目标

本周目标上调为：把 DTI reference workflow 的 physical graph 编译与 diagnostics alpha 做成一个可信闭环。

核心产物：

- 当前 diagnostics / performance / docs 改动被清晰拆分提交，便于审核和回滚。
- physical graph diagnostics 形成稳定的 Markdown + JSON + plots 输出。
- 真实数据 cache-hit 后的 physical diagnostics 路径明显提速。
- 至少迁移或准备迁移 1-2 个高价值 physical graph diagnostics 指标。
- audit / pack / warning metric 的方向有清楚草案，但不在本周强行实现完整系统。

---

## 任务量标记

```text
XS  30 分钟以内
S   1-2 小时
M   半天
L   1 天左右
XL  2 天以上，本周尽量不做
```

---

## 明日优先计划

### 1. 审核并拆分当前改动

任务量：S-M

内容：

- 审核当前 `git diff`。
- 将当前改动拆成 2-3 个清晰 commit：
  - diagnostics 展示层：plot artifact、renderer、plot_utils、配置。
  - docs：metrics backlog、report summary 暂缓、文档入口更新。
  - performance fixes：StringDB lazy ID map、disabled filtering 跳过 RDKit properties。
- 每个 commit 尽量只包含一类意图。

验收：

- `git status` 中没有混杂的未提交核心改动。
- 相关测试通过。

### 2. diagnostics 输出目录层级化

任务量：S-M

目标结构：

```text
analysis_outputs/diagnostics/
  <data_structure>/
    <data_params>/
      <relations>/
        <stage>/
          <filename_prefix>_<stage>.md
          <filename_prefix>_<stage>.json
          assets/
          tables/
```

内容：

- 将当前 `<dataset>-<params>` 的扁平目录改成层级目录。
- 短期至少支持 `assets/`。
- `tables/` 可以先作为后续 full table sidecar 的预留位置。

验收：

- 真实 diagnostics 报告写入层级目录。
- Markdown 中图片相对路径仍然正确。

### 3. JSON table preview 控制

状态：已完成基础实现

内容：

- 默认 JSON 不再写完整大表，只写 preview。
- 已增加配置：

```yaml
diagnostics:
  output:
    table_preview_rows: 20
    json_include_full_tables: false
```

- Markdown 和 JSON 默认都只展示 preview。
- full table sidecar 本周可以先不实现。

验收：

- 测试已覆盖 preview 行数。
- 真实数据 diagnostics JSON 不再膨胀到几十 MB，这一点后续真实跑时再复核。

### 4. 轻量 overview（可选）

任务量：S

内容：

- 只在 renderer 层临时提取少量关键字段形成 overview。
- 不新增正式 report-level summary dataclass。
- 可以展示：
  - nodes
  - relation records
  - largest component ratio
  - warnings count

验收：

- Markdown 顶部能快速看到图规模和风险概况。
- 不阻塞未来 audit / pack / warning metric 的正式 summary 设计。

---

## P0：必须完成

### 1. 固化当前成果

任务量：M

内容：

- 当前 diagnostics、性能修复和文档改动拆 commit。
- 跑核心测试：

```text
python -m pytest tests/diagnostics/test_diagnostics_core.py tests/configs/test_diagnostics_config.py tests/pipelines/test_main_pipeline.py
python -m pytest tests/data_processing/services/test_entity_validator.py
```

验收：

- 测试通过。
- commit 边界清楚。

### 2. diagnostics 展示层收尾

任务量：M-L

内容：

- 输出目录层级化。
- Markdown + JSON + assets 路径稳定。
- JSON 默认 table preview。
- Markdown 中 plots 可读、路径可移植。
- 记录 reference artifacts，例如 `nodes.csv`、`pure_physical_edges.parquet` 的路径；短期只引用，不复制。

验收：

- 对真实 physical graph 生成一份可读报告。
- JSON 体积可控。
- 报告路径和图片路径符合预期。

### 3. cache-hit physical diagnostics 性能验证

任务量：S-M

内容：

- 用真实数据 cache-hit 路径跑到 physical diagnostics。
- 验证性能修复效果：
  - StringDB cache hit 不再加载 aliases ID map。
  - 禁用 molecule filtering 时不再跑 RDKit property calculation。
- 记录剩余主要耗时点。

目标：

- cache-hit 后 physical diagnostics 路径尽量从约 5 分钟降到 1-2 分钟级别。

验收：

- 有一份真实日志或时间记录。
- 如果仍然很慢，明确下一个瓶颈。

---

## P1：应该完成

### 4. 迁移 1-2 个高价值 diagnostics 指标

任务量：M-L

优先从 `docs/diagnostics_metrics_backlog.md` 中选择：

- `Source Entropy Bias`
- `Multiplex Redundancy`

暂不优先：

- `Relation Degree Health`：很有价值，但比前两个稍复杂。
- `Forman-Ricci Bottleneck`：保留 experimental，不进默认 pack。
- `CTDR`：等 task graph diagnostics。

验收：

- 至少一个新 metric 有单元测试。
- Markdown/JSON/plot 输出符合现有 `MetricResult` 结构。

### 5. audit 草案

任务量：S-M

内容：

- 不实现完整 audit sidecar。
- 设计最小接口草案：
  - `AuditStepSummary`
  - `AuditComponentSummary`
  - `AuditTrail`
  - `DropReasonSpec` / `DropEvent`
- 明确 `data_stage / pipeline_step / component` 的命名边界。
- 明确每个 pipeline step 怎么返回 audit。
- 明确 audit、metrics、warning metrics、packs 如何在 report 中合流。
- 明确 RR 不默认作为独立 diagnostics target：
  - `RelationRecord / Entity` 是输入事实层，主要由 audit 解释编译过程。
  - `PhysicalGraph` 是 finalized 图资产，是核心 diagnostics target。
  - `AugmentedGraph` 是加入派生/辅助边后的建模图资产，可选 diagnostics。
  - `TaskGraph` 是任务视图，主要诊断 split、fold、label 和 leakage。
- 明确 physical graph 不变量：进入 finalized physical graph 的事实边不应再被后续 step 判定 invalid 或 drop。
- 明确主流程临时表不强制携带全局 `status` 字段；`drop_reason` 主要存在于 rejected side table，由 audit collector 聚合为 summary。
- 明确 `drop_reason` 使用稳定机器码，并预留核心/用户注册机制。

验收：

- 文档或接口草案能说明后续如何把 processor、validator、filter、edge routing、task split 接入 audit。
- 不把当前 renderer-level overview 误认为正式 summary 抽象。

### 6. README / 最小运行说明

任务量：S-M

内容：

- 给 DTI reference workflow 增加最小运行说明。
- 标明如何开启 diagnostics。
- 标明输出目录在哪里。
- 标明当前 alpha 限制。

验收：

- 新 agent 或新用户读 README 后能跑一次小型 pipeline。

---

## P2：有余力再做

### 7. reference artifacts 与 table sidecar 设计

任务量：S-M

内容：

- 设计 diagnostics report 如何引用：
  - `nodes.csv`
  - `pure_physical_edges.parquet`
  - 未来 `valid_entities.parquet`
- 设计 full tables sidecar：

```text
tables/
  relation_record_degree_summary_degree_by_node.parquet
  source_dataset_distribution_source_dataset_counts.parquet
```

验收：

- 默认不复制正式 pipeline artifacts，只记录引用路径。
- full table sidecar 是否实现可以推迟。

### 8. `known_issues.md` 增加任务量标记

任务量：S

内容：

- 给每个 known issue 补 `任务量` 和 `建议阶段`。
- 保持 `known_issues.md` 是问题池，不变成执行计划。

验收：

- 看 `known_issues.md` 能知道每个问题大概是 S/M/L/XL。

---

## 本周明确不做

- 不做完整 `EdgeResolver` 实现。
- 不做 `InteractionStore -> RelationRecordStore` 大重命名。
- 不做完整 `record_id` 生命周期实现。
- 不做完整 audit sidecar / full rejected dump 实现。
- 不做完整 augmented graph / task graph diagnostics。
- 不做完整插件系统。
- 不做 pandas -> Polars/Arrow 底层替换。
- 不做独立模型训练包。
- 不做大规模 tests 目录重排。
- 不过度美化报告或引入 dashboard。

这些都重要，但本周如果展开，会冲掉 physical graph diagnostics alpha 的稳定性。

---

## 推荐顺序

1. 审核当前 diff，拆分 commit。
2. 跑核心测试，确认当前成果可恢复。
3. 改 diagnostics 输出目录为层级结构。
4. 控制 JSON table preview。
5. 真实跑一次 cache-hit physical diagnostics，记录性能。
6. 根据真实报告体验修展示细节。
7. 迁移 `Source Entropy Bias` 或 `Multiplex Redundancy`。
8. 草拟 audit / pack / warning metric 的接口和数据流。
9. 补最小运行说明。

---

## 本周完成定义

如果一周结束时满足下面条件，就算本周成功：

- 当前改动被清晰拆分提交。
- mini_dti pipeline smoke test 通过。
- 真实 DTI physical graph 能生成 Markdown + JSON + plots 报告。
- JSON 体积可控，不默认塞完整大表。
- cache-hit physical diagnostics 路径明显快于当前约 5 分钟状态，或至少明确剩余瓶颈。
- 至少一个高价值 diagnostics 指标进入 backlog 实现或测试。
- audit / pack / warning metric 的下一步设计不再模糊。

如果 `record_id`、`EdgeResolver` 和完整 audit 没有实现，也不算失败。它们是 Alpha 阶段结构性任务，不是本周必须完成的内容。
