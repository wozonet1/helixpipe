# HelixPipe 当前执行计划

> 更新时间：2026-07-01。本文只记录当前 `diagnostics` 分支在 `37587f2` 之后最值得继续推进的结构审查和修复事项。旧的 5 月 diagnostics alpha 周计划已经过时，不再作为当前入口。

---

## 当前上下文

- 分支：`diagnostics`
- 工作区：`/e/zhucj/helixpipe_all/feat`
- 审查边界：`37587f2 Stabilize audit around task graph split semantics` 相对 `111a0fe Reduce type-check noise before audit follow-up`
- 目标：稳定 task graph split audit 的结构边界，避免 pipeline、service、audit context 和 docs 之间发生责任漂移。

---

## 已审查结论

### 1. legacy pipeline re-export

状态：已决定删除。

结论：

- 顶层旧入口 `pipelines/feature_pipeline.py`、`pipelines/physical_graph_pipeline.py`、`pipelines/task_graph_pipeline.py`、`pipelines/diagnostics_pipeline.py` 已删除。
- 旧 `pipelines/compilation/task_graph_pipeline.py` 和 `pipelines/compilation/task_graph_audit.py` 兼容入口已删除。
- 新测试已经优先走 `helixpipe.pipelines.compilation.task_graph` 子包路径。

后续动作：

- 因为仓库还处于内部开发阶段，不保留这些 legacy re-export。
- 保留新包的 `pipelines/compilation/__init__.py` 和 `pipelines/diagnostics/__init__.py` 作为正常汇聚入口。
- 后续新增代码必须使用新分层路径。

### 2. legacy `DataSplitter`

状态：已删除。

问题：

- 新结构已经把 split 语义拆到 `TaskRecordPartitioner`、`EvaluableLabelSplitter`、`BackgroundLeakageFilter`，并由 `SplitRecordsStep` 编排。
- 旧 `DataSplitter` 曾保留完整 split、background leakage policy、默认 scope 填充和 audit summary 构造。
- 因为仓库仍处于内部开发阶段，已直接删除旧实现，避免同一语义双实现继续漂移。

建议方向：

- 不再保留 legacy facade。
- 已删除对应 legacy 测试和导出。
- 新的 task graph pipeline 语义应以 `SplitRecordsStep` 和三个 component 为准。

### 3. audit context

状态：边界健康，但 step count 需要修。

结论：

- `AuditPipelineContext` / `AuditStepContext` / `AuditComponentContext` 目前只是不可变坐标 helper。
- 它们不持有 `AuditTrail`，不管理生命周期，也不保存运行状态。
- 这个边界符合当前设计：context 负责填充 `data_layer -> pipeline_step -> component` 坐标，不替代业务判断。

问题：

- `split_records` 当前 step-level `input_count` / `output_count` 直接把 component summaries 求和。
- 对顺序相关组件来说，这会把中间流量当成 step 总流量，用户层语义偏重。
- 当前测试也固化了这种求和值，需要一起调整。

建议方向：

- 为 `split_records` 写 domain-specific count override。
- step-level count 表达 fold 视图的主语义，例如 sampled input、final train/test view、dropped background。
- component summaries 保留中间细节。

### 4. docs 重复

状态：低风险，但需要收敛 SSOT。

结论：

- `docs/project_structure.md` 适合写模块放置、所有权和边界。
- `docs/glossary.md` 适合写术语定义和稳定语义。
- 两者现在有合理重复，但部分规则细节已经双写，例如 component 是否可顺序依赖、默认配置归属、step builder/count 规则。

建议方向：

- 暂不大改文档体系。
- 后续把术语和规则细节收敛到 `glossary.md`。
- `project_structure.md` 保留结构归属说明，并引用 glossary 中的术语，不再重复维护细则。

---

## 推进节奏

当前不要一次性摊开完整 audit framework。推荐节奏是先把 task graph 的 `split_records` 做成样板，再用第二个真实 step 验证抽象，最后才抽正式 API。

1. 先修 `split_records` 的 step overview count。
   - 不马上引入完整 `AuditView` 类。
   - 顶层 summary 先表达最常用的用户视角：sampled input、final train/test view、dropped background。
   - component summaries 保留内部流量和责任来源。
2. 抽一个极薄的 projection helper。
   - 只服务当前 `split_records` 需求。
   - 目标是让 step builder 看起来像简单的 `SELECT` / projection，而不是引入复杂 DSL。
3. 文档固化 step / component / view 规则。
   - component summary 是事实来源。
   - step summary 顶层是默认面向用户的 overview view。
   - 特殊 step 应显式声明 overview projection。
   - 未来 `AuditView` API 会把这些 projection 抽成可复用查询。
4. 继续 component-step 化下一个会 drop 或改变研究对象集合的阶段。
   - 优先候选：physical graph 编译中的 entity validation 或 relation record filtering。
   - 如果 `EdgeResolver` 尚未成型，不强行做完整 edge resolution audit。
5. 等至少两个真实 step 出现不同 projection 需求后，再抽正式 `AuditView` / query API。

暂不推进：

- 完整声明式 query DSL。
- 全局 AuditEvent 明细表。
- 一次性 component-step 化所有 pipeline stage。
- diagnostics report 的复杂 executive summary。

---

## 当前优先级

### 已完成. 修正 `split_records` step-level count 语义

任务量：S-M

内容：

- 修改 `build_split_records_audit_summary(...)`，为 `split_records` 明确传入 step-level count override。
- 保留 component summaries 的原始细节。
- 更新 `tests/pipelines/test_task_graph_audit.py`，不要继续把 component 中间流量求和当成 step 总数。

验收：

- `split_records` step summary 的顶层 count 读起来像一个 fold 视图的 summary。
- component summary 仍能展开解释 partition、label split、background leakage filter。
- 目标测试通过。

### 已完成. 删除 legacy `DataSplitter` 与旧 re-export

任务量：S-M

内容：

- 删除 `src/helixpipe/data_processing/services/splitter.py`。
- 删除 `DataSplitter` 的 package 导出和 legacy tests。
- 删除旧 top-level pipeline re-export 文件和旧 `compilation/task_graph_*` re-export 文件。
- 更新当前问题池，不再把 `DataSplitter` 配置突变作为 active issue。

验收：

- 新 task graph pipeline 的语义来源唯一。
- 内部引用面不再出现 active `DataSplitter` 导入。
- 目标测试通过。

### P2. 文档 SSOT 轻量整理

任务量：S

内容：

- `glossary.md` 保留 audit / component / step / fold view 的详细语义。
- `project_structure.md` 只保留模块职责、路径和所有权。
- 删掉两边最容易漂移的重复规则。

验收：

- 新读者能从 `project_structure.md` 知道代码放哪。
- 新读者能从 `glossary.md` 知道术语是什么意思。
- 同一条规则不需要在两个文件里同步维护。

---

## 当前不做

- 不保留旧 top-level pipeline re-export。
- 不大规模重命名 `NodeProfile` / `node_type` / `nodes_by_type`。
- 不在这轮引入完整 audit query/view 系统。
- 不把 diagnostics run metadata 混入 data compilation `AuditTrail`。
- 不做完整 task graph diagnostics 或 baseline exporter 改造。

---

## 验证命令

当前已用 `nasnet-gnn` 环境验证过：

```text
/e/zhucj/envs/nasnet-gnn/bin/python -m pytest tests/data_processing/services/test_split_components.py tests/diagnostics/test_audit.py tests/pipelines/test_task_graph_audit.py tests/pipelines/test_main_pipeline.py
```

结果：

```text
14 passed
```

后续每次修改 P0/P1 后，至少重新跑上面的目标测试。
