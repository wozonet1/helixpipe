# Baseline Exporter v1 内部正确性实施报告

> 历史原型记录（含未合入 main 的 C8、C9），开始日期为 2026-08-20。
> 范围：当前内部正确性修复清单中已获准直接修复的原编号
> 1、2、3、4、6、7、9、10、11、13。第 5、8、12、14 的最终设计不在本批次冻结。
> 当前问题状态与真实重跑准入条件已迁至
> [`baseline_exporter_v1_internal_correctness_register.md`](baseline_exporter_v1_internal_correctness_register.md)；
> 本文件只保留实施事实与验证证据。

## 记录规则

本文只随实现记录四类事实：实际修改与验证结果、超出预期的复杂点、为了 v1 使用的临时边界、
以及实现中新暴露但尚未解决的问题。它不是新的架构 owner，也不把临时文件名、class 或 manifest
结构提升为公共契约。

## 实施日志

### 2026-08-20：第一轮代码核对

- 十项问题实际集中在三条相互依赖的正确性链：feature identity、fold GraphView 完整实体域、
  task labels / committed graph coverage。按单个编号逐项打补丁会重复建立映射和检查。
- 当前特征矩阵按“所有 molecule rows + 所有 protein rows”拼接，但 metadata 只保存模型名和维度；
  `slice_embeddings()` 又把 LogicID 当作矩阵行号。这证实第 2、3 项应由同一份显式 row binding 修复。
- 当前 `train_graph_store` 同时包含 evaluable train records 与 background records；主 NASNet committed
  DTI graph 不应覆盖或改写现有多关系实验图。本批次将额外物化明确命名的 committed DTI companion，
  保留旧 mixed graph 供既有流程使用。
- `training.negative_sampling_ratio` 已存在，但当前生成器忽略该值，只对 test 做固定 1:1 采样。
  本批次可以机械地让 train / test 都使用既有配置值；sampling pool 的科研策略仍不在这里重定义。

## 当前临时边界

- 新增的 run completion manifest、committed DTI companion 与 entity-universe companion 都是 v1
  内部完整性载体，不是最终 `PipelineResult` 或公共 Result coordinate schema。
- 本批次只要求 train-positive DTI relations 在 committed companion 中逐条覆盖；不借机实现完整
  通用 `EdgeResolver`。

## 验证记录

- 定向单测：
  `test_graph_context.py + test_label_generator.py + test_graph_builder.py`，14 passed。
- 单折端到端：
  `TestMainPipeline::test_end_to_end_pipeline_with_brenda`，1 passed；该测试同时执行新的
  manifest hash、显式 label、committed train-positive coverage、完整 entity universe 与所有相关
  QA 检查。
- 测试均使用 `/e/zhucj/envs/nasnet-gnn/bin/python`。
- 非联网完整测试集：108 passed，其中包含 materialization success / failure 两项定向测试。
- Ruff 检查通过；Mypy 对本批次 8 个生产文件检查通过；`git diff --check` 通过。
- 对当前默认真实 workspace 执行只读 structure preflight，结果按预期 FAIL：旧目录缺少 completion
  manifest、五折 committed DTI companions 与 entity-universe companions，因此不会被新 QA 误认成
  已经完成的新 run。

## 已完成的实现事实

1. **Run 完整性：** producer 开始时撤销旧 completion manifest，在共同 processed root 上持有
   文件锁；全部预期文件存在后才发布带逐文件 SHA-256 的 completion manifest。失败时保留 failed
   state，旧文件即使仍在目录中也不能通过新的 QA。
2. **Feature identity：** metadata 现在保存 molecule / protein 的 LogicID row order 与可复算
   SHA-256；cache hit 必须同时匹配模型、维度、行数和 row identity。
3. **显式 feature binding：** `slice_embeddings()` 改为消费两个 LogicID -> row 映射；新增非连续、
   非偏移 LogicID 回归测试。
4. **完整实体域：** 每个 fold 额外物化 committed DTI graph 的 entity-universe companion；没有训练边
   的合法 task entities 仍保留在 universe 中。
5. **NASNet committed scope：** 保留旧 mixed graph，同时从 split producer 的 train-positive
   targets 直接形成 `committed_dti` companion；不由 exporter 过滤 mixed graph。
6. **显式 labels：** train / test 均写出 `{source, target, label}`，并使用已有
   `training.negative_sampling_ratio`；没有在本批次新增 sampling ratio policy。
7. **权威正例排除：** negative collision set 改取 sampling 之前的完整
   `pure_interaction_store`。
8. **唯一与足量：** negative sampler 使用集合保证唯一；先检查候选容量，无法满足声明数量时
   hard fail，不再 warning 后写出较短集合。
9. **Coverage gate：** ontology route 缺失、relation flag 禁用、局部映射丢端点、train-positive
   target 未进入 committed graph，都会在物化完成前失败。
10. **QA：** label leakage 只检查 `label == 1`；feature row fingerprint、所有 folds 的 target / graph
    ID、完整 entity universe、孤立节点以及 completion manifest hash 都进入检查。

## 实现中修复的既有测试问题

- `test_label_generator.py` 的 `from helper` 依赖 pytest 启动目录，改为稳定的 `tests.helper`。
- `test_graph_builder.py` 的 fixture 仍只提供旧 `entity_meta`，而实现已经读取 `node_ontology`；补齐
  当前 ontology fixture，并修正 mock 参数名。

## 新暴露问题

- `MaterializationRun` 当前使用 POSIX `fcntl` 文件锁，符合本项目现有 Linux 运行环境；如果未来
  明确支持 Windows，需要替换为跨平台锁实现。这属于机械平台兼容，不改变 run 完整性语义。
- v1 manifest 记录绝对 `artifact_root` 以便当前 QA 直接恢复文件；它不是可搬迁 release manifest。
  最终 Result storage binding / release 布局仍由后续上层设计决定。
- Train / test 独立负采样最初暴露出 overlap policy 未声明；后续检查又确认 CV2/CV3 的候选池没有
  服从 fold-local cold entity role。当前阻断及未决的跨 fold overlap policy 统一由内部正确性修复
  清单维护。
- 尚未重新生成默认真实 Provided results。当前聚合 feature 文件约 1.03 GB，旧 metadata 只有
  131 bytes 且没有 row identity；正确实现会主动拒绝该 cache，并从按 authoritative ID 保存的
  feature cache 重新组装。共享 feature cache 当前约 6.1 GB、约 799,484 个文件，因此真实重跑是
  一个需要单独观察 I/O 与耗时的执行步骤，不能作为普通秒级 smoke test 隐藏在本批次验证中。
