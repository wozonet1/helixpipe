# HelixPipe 当前周执行计划

> 时间范围：2026-05-23 起的一周左右。本文不是长期路线图，而是把当前最值得推进的一周工作拆成可执行任务。

---

## 本周目标

本周目标不是继续扩大架构范围，而是把当前 DTI reference workflow 和 diagnostics alpha 向“可信可运行”推进一步。

核心产物：

- `tests/fixtures/mini_dti/` 对应的 pipeline smoke test 稳定。
- diagnostics MVP 有清楚的输入、输出和指标边界，并为后续 audit/pack/check 分层留好接口。
- 当前文档体系可作为后续 agent 的可靠上下文。
- 若时间允许，修掉 1-2 个低风险但会阻塞稳定运行的问题。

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

## P0：必须完成

### 1. 跑通并固定 mini_dti pipeline smoke test

任务量：S-M

内容：

- 确认 `tests/fixtures/mini_dti/` 已经只保留测试输入，不包含 generated processed outputs。
- 跑通 `tests/pipelines/test_main_pipeline.py`。
- 如果失败，只修和 fixture、路径、配置契约直接相关的问题。

验收：

```text
conda run -n nasnet-gnn python -m pytest tests/pipelines/test_main_pipeline.py
```

通过。

### 2. diagnostics MVP 的最小设计落地

任务量：L

内容：

- 明确 diagnostics 当前优先使用 pipeline-native 输入：`IDMapper` + 当前 filtered relation store；在完整 `EdgeResolver` 出现前，不假装已经拥有完整 `ResolvedEdge` 视图。
- 定义最小结构：
  - `DiagnosticContext`
  - `MetricResult`
  - `DiagnosticReport`
- 保留后续扩展点：
  - `DiagnosticAudit`
  - `DiagnosticPack`
  - `DiagnosticCheck`
- 先实现最基础的 metrics：
  - node count
  - relation record count
  - node type distribution
  - BaseRelation distribution
  - source_dataset distribution
  - degree summary
  - connected components / LCC summary

验收：

- 能对 mini_dti pipeline 输出生成一份 Markdown 或 JSON 报告。
- metrics 函数能被单元测试直接调用，不依赖手动脚本状态。

### 3. diagnostics 与当前三阶段边模型对齐

任务量：S-M

内容：

- 当前不实现完整 `EdgeResolver`。
- diagnostics 文档和代码注释明确：
  - RelationRecord 层只做轻量输入质量统计。
  - ResolvedEdge 层做主要 physical graph 统计。
  - TaskEdge 层未来做 split/leakage 统计。
- 当前 MVP 先做 finalized nodes + filtered relation records 的 native diagnostics；等 `EdgeResolver` 抽出后，再补完整 ResolvedEdge diagnostics。

验收：

- 不在 diagnostics 里重复实现一套复杂 GraphBuilder。
- 文档、函数名和报告标题不再混用 interaction / edge / relation record。

---

## P1：应该完成

### 4. 修复 `prepare_physical_graph()` 返回契约

任务量：M

内容：

- 当前 `prepare_physical_graph()` 可能在空图/无有效 entity 时提前返回 `None`，但调用方按 tuple 解包。
- 短期可以选择：
  - 明确抛出异常；
  - 或返回结构化状态对象；
  - 或让 `process_data()` 显式处理 `None`。

建议本周采用最小修复：让调用方不会在边界输入下出现不清晰的 unpack error。

验收：

- 增加一个空输入或无有效 entity 的小测试。
- 错误信息能说明是无有效节点/无有效 relation record，而不是 Python 解包错误。

### 5. 修复 Parquet checkpoint 的混合 ID 类型问题

任务量：M

内容：

- `InteractionStore.dump_to_parquet()` 在 DTI + PPI 混合时可能因为 ID 列同时有 int/string 而失败。
- 短期方案：
  - dump 前将 source/target ID 列稳定序列化为 string；
  - load 时暂时按 string 恢复，或明确这是 checkpoint serialization。

注意：

- 不要在本周顺手重构整个 ID 类型系统。
- 如果无损恢复成本过高，先文档化 checkpoint 契约。

验收：

- 增加包含 int molecule ID + string protein ID 的 Parquet dump/load 测试。
- 不破坏现有 `InteractionStore` 测试。

### 6. 文档入口收尾

任务量：S

内容：

- 确认 `docs/README.md`、`glossary.md`、`project_structure.md`、`roadmap.md`、`known_issues.md` 之间引用一致。
- 确认历史文件都在 `docs/archive/`。
- 确认本文件加入 docs 入口。

验收：

- 新 agent 只读 `docs/README.md` 就能知道先读哪些文档。

---

## P2：有余力再做

### 7. 轻量 RelationRecord 输入质量统计

任务量：M

内容：

- 在 diagnostics MVP 中增加 RelationRecord summary，但不做拓扑分析。
- 指标包括：
  - records by source_dataset
  - records by BaseRelation
  - raw_score missing rate
  - invalid/missing source_id 或 target_id 计数

验收：

- 报告中能看到“输入 relation records 编译前质量”小节。
- 不阻塞 ResolvedEdge 主报告。

### 8. validate/filter 阶段 kept/dropped summary 设计

任务量：S-M

内容：

- 不实现完整审计系统，但先设计最小 `DiagnosticAudit` / `DropEvent` 字段。
- 明确主数据流只保留 kept data；被 processor、validator、filter 或 routing 丢弃的数据进入 summary/sample/full dump sidecar。
- 记录 basic pack 的默认职责：input_count、kept_count、dropped_count、drop_reason_counts。

验收：

- 文档或接口草案能说明后续如何把 processor、validator、filter 接入 audit。
- 不把失败 record 长期混入主 `InteractionStore` / graph builder 路径。

### 9. `known_issues.md` 增加任务量标记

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
- 不做 pandas -> Polars/Arrow 底层替换。
- 不做独立模型训练包。
- 不做大规模插件系统。
- 不做完整 audit sidecar / full rejected dump 实现。

这些都重要，但本周如果展开，会冲掉 diagnostics MVP 和 DTI reference workflow 的稳定性。

---

## 推荐顺序

1. 先跑 `tests/pipelines/test_main_pipeline.py`，确认当前状态。
2. 做 diagnostics MVP 骨架和最小报告。
3. 修 `prepare_physical_graph()` 返回契约。
4. 修 Parquet checkpoint 混合 ID。
5. 补 RelationRecord 轻量统计。
6. 草拟 validate/filter kept/dropped summary 接口。
7. 最后更新 `known_issues.md` 的任务量标记。

---

## 本周完成定义

如果一周结束时满足下面条件，就算本周成功：

- mini_dti pipeline smoke test 通过。
- diagnostics 可以生成一份可读报告。
- 至少一个 P1 稳定性问题被修复并有测试。
- docs 入口和术语体系保持一致。

如果 diagnostics MVP 完成，即使 `record_id` 和 `EdgeResolver` 没有实现，也不算失败。它们是 Alpha 阶段的结构性任务，不是本周必须完成的内容。
