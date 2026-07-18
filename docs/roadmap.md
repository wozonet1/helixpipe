# HelixPipe Future Capability Roadmap

> 本文件只记录尚未进入当前执行主线、但与长期定位一致的未来能力和依赖顺序。当前正在做什么
> 见 [`current_focus.md`](current_focus.md)；当前实现尚未满足的已接受要求见
> [`implementation_gaps.md`](implementation_gaps.md)。

## 维护边界

Roadmap 回答：

```text
未来希望形成哪些成组能力，它们之间有什么先后依赖？
```

它不记录当前 diff、短期个人时间安排、具体 bug、已完成 checkpoint 或单个类的迁移步骤。某项
能力进入当前主线后，执行状态转入 `current_focus.md`；若其设计已经接受但实现仍有局部缺口，
具体证据转入 `implementation_gaps.md`。

## Horizon 1：从 DTI reference 扩展为可接入框架

目标是让外部研究者能在不修改 core 语义的前提下接入新的科研异构数据。

未来能力包括：

- 稳定的 source Processor 接入契约与 reference templates；
- 可注册的 entity enrichment、validation、normalization 与 relation-resolution 扩展点；
- DTI 之外的小型 reference recipe，用于验证 ontology、identity、provenance 和 task 语义没有
  被写死；
- 由统一实验 artifact 派生的 exporter family，适配 pair models、PyG / DGL 与外部 baseline，
  但不把 split、sampling 或模型图裁剪交还给 adapter；
- 面向真实 workload 的资源规模预算、来源贡献和入口控制证据。

完成这一 horizon 的用户结果是：

```text
写 Processor / provider + 写配置 + 选择实验和导出能力
  -> 获得可检查、可复现的异构图实验产物
```

## Horizon 2：可编程实验 View 与后端可移植性

目标是让同一实验语义可以跨数据世界、任务和执行后端复用。

未来能力包括：

- task recipe / preset，把高层科研意图编译为显式、可审查的底层定义；
- feature / embedding provenance 与实验条件声明；
- schema-derived、metapath 或 model-context Views；
- 对表式查询、索引、稀疏图计算和 checkpoint backend 的稳定协议；
- 在不改变 Computation identity 的前提下替换内存、Parquet、DuckDB 或其他执行后端；
- 更完整的 artifact lineage、跨 fold 查询和结果下钻。

便利入口不能成为第二套语义。Recipe、preset 和 backend 只负责表达或执行已经确定的实验条件。

## Horizon 3：证据驱动的图实验比较

目标是让图诊断不仅描述单个图，还能支持成组实验的比较与科研解释。

未来能力包括：

- 从 PhysicalGraph、FrozenResearchGraph sibling conditions、committed model-input graph、
  sampling population 到 model-context subgraph 的渐进诊断覆盖；
- 同一 Scope、LayerMode、fold 与 protocol 坐标上的结构比较；
- graph conditions、augmentation policy 与模型行为的联合分析；
- 可保存、可查询的 diagnostics presets、comparison definitions 与报告证据；
- 对跨 fold 稳定性、shortcut、false-negative risk 和模型上下文结构的专题诊断；
- 在真实研究积累后，支持 graph-condition-to-performance 的 meta-analysis。

HelixPipe 仍只提供证据、比较坐标和可追溯条件，不把相关性自动升级为普适因果结论。

## 依赖顺序

未来能力应遵守以下顺序：

1. 先稳定当前事实、实验和 Computation identity；
2. 再稳定可扩展输入、任务和 exporter 边界；
3. 再验证 backend portability 与更高层 recipe；
4. 最后基于足够多的真实实验发展跨运行比较和 meta-analysis。

不能因为长期需要插件、SQL 或报告系统，就在当前缺少真实调用方时提前固定完整框架。

## 长期非目标

- 不把模型训练运行时作为 HelixPipe core；
- 不追求覆盖所有图数据库、知识图谱和生物信息生态；
- 不以“看起来通用”为理由牺牲 reference workflow 的可运行性；
- 不在真实规模证据出现前重写底层数据引擎；
- 不建立替代研究者判断的统一 graph-health score；
- 不让 exporter、backend 或 UI 重新拥有实验语义。
