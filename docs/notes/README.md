# HelixPipe 工作笔记与参考索引

本目录保存尚未成为正式架构契约的设计工作记录，以及支持设计讨论的论文、软件库和其他
外部证据索引。

## 权威边界

- `docs/` 根目录中的 living docs 表达当前需要持续遵守的完整架构、术语和计划。
- `docs/adr/` 保存重要决定形成时面对的问题、推导和取舍。
- `docs/notes/design/` 保存仍在推进、尚未固定或明确延后的设计。
- `docs/notes/references/` 保存外部证据与项目启发，不自动构成 HelixPipe 设计结论。
- `docs/archive/` 保存已经退出活跃工作的历史快照；Git 历史继续保存所有已提交版本。

## Design notes

Design note 可以记录已确认的局部骨架、仍待讨论的问题和未来接口线索，但不是正式 API 或
完整当前架构。使用时遵守：

1. 明确标注哪些内容已确认、哪些只是工作方向、哪些已经延后；
2. 可以随着讨论被重写、拆分、合并或删除；
3. 稳定结论应进入 owning living doc；需要保存完整问题、推导和取舍时再形成 ADR；
4. 正式记录完成后，删除 note 中重复的顶层架构正文，只保留仍然独有的工作线索；
5. 不从 design note 直接生成实现契约、完整类层次或通用 DSL。

## Reference notes

Reference note 用于减少重复搜索，并应尽量区分：

1. 外部论文、官方文档或软件实际支持的结论；
2. 结合 HelixPipe 当前架构作出的项目推断；
3. 数据、任务、模型、版本和适用范围限制。

Reference note 不是正式文献综述、依赖选择或指标契约。某项证据只有经过设计讨论并进入 owning
living doc 或 ADR 后，才成为需要持续遵守的项目决定。

## 当前内容

```text
design/
  graph_diagnostics.md
  metric_execution.md
  diagnostics_metrics_backlog.md

references/
  graph_diagnostics_literature.md
  graph_diagnostics_libraries.md
```
