# Baseline Exporter Frame v1 快速交付计划

> 2026-12-21 适用范围更新。本阶段优先级见[科研计划](../research/auxiliary_relation_study.md)。
> 本文保留 2026-08-20 的 NASNet-DTI 专项交付方案。所列顺序和验收标准仅用于该适配任务。
> 研究中按需复用输入检查、映射与追溯要求。首轮对照无需先完成通用导出框架或 NASNet 适配。
>
> 适用范围：`urgent-adapter-prototype` worktree 的第一版可运行交付。
> 目标不是提前固定 HelixPipe 最终 exporter API，而是在现有实现上建立一套供受支持 baseline
> 共用的最小 exporter frame；NASNet-DTI 是第一个具体 exporter 与端到端验收切片。

论文优先的三数据集数据 release 路线见
[`论文 DTI benchmark 数据通道`](../design/paper_benchmark_data_lane.md)。该路线将本计划作为第一个
NASNet 验收切片，不扩大本计划的 v1 API 或语义范围。

## 1. 交付目标

建立统一承接 HelixPipe 实验语义、再投影为不同 baseline 原生格式的最小导出入口。第一版先使用
当前真实产物生成 NASNet-DTI 可读取的数据目录，并在 `/e/zhucj/envs/nasnet-gnn` 环境中完成：

1. legacy Reader mapping、Provided / Required Contract 检查与封闭 Projection 的最小实现；
2. 共用输入预检、manifest、映射与确定性导出能力；
3. NASNet-DTI `--validate-only` 验证和至少一个受控的小规模 smoke run；
4. 保存可复查的映射、manifest、校验结果与运行命令。

第一版成功的含义是“共用 frame 的边界成立，并由第一个真实 baseline 证明格式和实验语义都能被
追溯地跑通”，不是一次性实现所有 exporter，也不是获得可用于论文比较的正式指标。

## 2. 已接受边界

- HelixPipe 拥有 committed model-input graph、研究 scope、fold、cold-start、negative sampling、
  leakage policy、节点身份和 manifest 语义。
- Baseline exporter frame 为所有受支持 baseline 提供统一的**语义输入边界**；不同具体 exporter
  仍写出各模型需要的原生物理格式，不要求所有 baseline 直接读取同一种文件。
- 当前 artifact reader 只用 source-specific mapping 从历史物理布局恢复带证据的 Provided Contract，
  是过渡的 legacy materialization adapter；它不是长期 exporter contract。Core 检查规范结果
  不变量与 `Provided ⊨ Required`，具体 Writer 用封闭机械 Projection 写出目标格式。三者都不得
  自行重新决定实验语义。
- 具体 exporter 可以建立显式、可逆的 export-local ID 编码，但不得自行过滤 ligand、重新切
  fold、生成负样本或改变训练图。
- NASNet-DTI v1 只消费上游已经提交的 drug-protein 任务视图。Ligand context 可以存在于其他
  HelixPipe 图世界，但不能由 exporter 临时折叠成 NASNet 的 drug partition。
- 当前 CSV / NPY / Parquet 目录是过渡输入布局，不是未来稳定公共契约。第一版可以使用 legacy
  Reader mapping 形成 Provided Contract；长期由正式 Result access 直接提供同一 contract，legacy
  recovery 层应被替换或消失。
- Exporter 作者最终以 HelixPipe 规范结果词汇声明所需 committed results；涉及 entity、relation
  与属性的术语由 Ontology Registry 锚定。v1 不实现完整词汇、模板生成或 requirement registry，
  但不得把无类型字符串列名或 exporter-local schema 固化为长期接口。
- 本轮建立最小 exporter frame，但不固定最终公共字段、复杂继承体系、动态插件发现、通用 schema
  演进机制或最终 `PipelineResult` API。
- Exporter 写 manifest 和 artifact metadata，不把格式导出伪装成新的数据变更 Audit 事实。

依据入口：

- [ADR-017](../../adr/017-programmable-graph-experiment-compiler.md)：同一 task view 到不同模型生态
  的 export projection 是核心窄腰的一部分，具体模型 exporter 属于扩展面；
- [ADR-020](../../adr/020-computation-identity-dependency-hubs-and-reproducibility.md)：Result 的存储
  位置和后端可替换，不反向定义逻辑依赖；
- [ADR-023](../../adr/023-layer-modes-scope-transitions-and-task-projections.md)：exporter 只能消费
  committed graph 与命名任务集合，不得重新决定 scope、split 或 masking。
- [ADR-035](../../adr/035-canonical-result-vocabulary-and-processor-exporter-flow.md)：Processor、内部
  Pipelines 与 Exporter 共享规范结果词汇；当前 reader 只是 legacy materialization adapter。
- [ADR-036](../../adr/036-provided-required-contract-satisfaction-and-closed-export-projection.md)：
  `Provided ⊨ Required` 后才能执行 Writer 声明的封闭机械 Projection。

## 3. 首个 NASNet 纵向切片的输入事实与阻断项

首轮抽查对象：

```text
/e/zhucj/helixpipe_all/_data/workspaces/urgent-adapter-prototype/
  bindingdb/processed/gtopdb_brenda_stringdb_aux/exp_cold_start_test
```

该历史目录已被证明不能直接导出。具体证据、已完成修复、当前负采样阻断和真实重跑准入条件统一
记录在
[`Baseline Exporter v1 内部正确性修复清单`](baseline_exporter_v1_internal_correctness_register.md)。
本计划只把清单的 hard gates 作为进入 exporter 的前置条件。

### 3.1 NASNet 暂定验收需求（非正式 Required Contract）

下面的需求只用于约束 Checkpoint D 的最小上游正确性修复，防止后续讨论遗忘真实消费者需要什么。
它来自当前 NASNet 外部 fold 消费路径与 baseline policy 的第一轮检查，尚未冻结为正式 Writer
Required Contract，也不固定 DSL、字段、class、Result API 或物理文件格式。

上游修复后的每个 fold 暂时至少需要提供：

1. 一个已经 committed 的 NASNet model-input GraphView。它的完整 entity universe 包含该任务的
   drug / protein 节点，包括在严格 cold-start fold 中不出现在任何训练边上的孤立测试节点；它的
   relation universe 只包含该 fold 的 train-positive DTI relations。PPI、drug similarity、protein
   similarity、ligand 或其他异构关系若将来需要进入 NASNet，必须作为单独命名的 repaired / multi-
   relation diagnostic variant，而不是由主 baseline exporter 临时加入。
2. 一个 Feature artifact，明确 `indexed_by` 上述完整 entity universe，并带有足以证明逐行节点身份
   与顺序的证据；行数相同本身不足以证明对齐。
3. `train_targets` 与 `test_targets` 两个 relation-valued results。每条 relation 都与一个显式二分类
   label 一一对应，label domain 为 `{0, 1}`，所有端点都属于 committed GraphView 的 entity
   universe。Validation 可以不存在，但其 absent 状态必须由上游明确表达，Exporter 不得自行从
   train 中切分。
4. 足以区分 drug / protein 的规范实体类型信息，使 Writer 可以机械地产生 NASNet 所需的连续局部
   ID、drug / protein 分界和可逆映射；这些局部 ID 不成为新的科研身份。

Fold assignment、cold-start axis、negative-sampling policy 与 seed、权威正样本排除、leakage
policy、committed graph scope 和 provenance 仍由 root experiment / producer 结果保证。它们不是
Writer 重算或重新裁决的字段要求；正式 Contract 将在上游重新生成并验证真实产物后，再把这些
继承保证与模型自身的形式要求明确分开。

因此当前执行顺序是：先以这组暂定需求作为验收尺，完成最小上游修复；再重新生成并检查真实
Provided results；随后冻结纸面 NASNet Required / Projection Contract；最后实现只做机械投影的
Writer。这里不采用“先在坏产物上写死完整 Contract”，也不采用“完全脱离消费者需求修复上游”。

### 3.2 当前已确认的内部正确性修复清单

当前问题、状态与真实重跑准入条件统一由
[`Baseline Exporter v1 内部正确性修复清单`](baseline_exporter_v1_internal_correctness_register.md)
维护。本计划只保留 checkpoint 顺序，不再重复保存修复条目。

## 4. 执行顺序

### Checkpoint A：封闭路径根拆分（已完成）

`source_root / workspace_root / cache_root` 改动已经作为独立 checkpoint 完成：

- 审核配置覆盖、相对路径解析和默认兼容行为；
- 在 `nasnet-gnn` 环境运行定向测试；
- 确认真实 source 只读、workspace/cache 可写，且 adapter 不依赖 worktree 内符号链接；
- 与 adapter 代码分开提交，避免交付问题和路径迁移问题混在一个 diff 中。

完成标志：使用 `conf/global_paths/urgent_adapter.yaml` 能稳定定位 `_data/sources`、当前 workspace 和
共享 cache，现有定向测试通过。

### Checkpoint B：固定最小 exporter frame 边界

先只固定 contract 信息流，不提前确定完整公共 API：

```text
legacy Reader mapping -> Provided Contract
                              |
                              v
                    Provided ⊨ Required
                              |
                              v
                   closed Writer Projection
```

- **Legacy Reader mapping**：说明当前 CSV / NPY / Parquet 文件、列、数组轴和 key 怎样实现权威
  结果，并提供足以建立关系的实际证据；未来正式 Result access 可用时替换或删除这一层。
- **Contract checker**：检查规范结果自身不变量，并判断 Provided Contract 是否满足具体 Writer 的
  Required Contract；只做可解释的机械验证，不补写科研前提。
- **Writer Projection**：使用框架已知的封闭机械操作，把已满足 requirements 的规范结果投影为
  DrugBAN、MolTrans、NASNet、DeepDTA 等模型的原生格式，并验证输出 contract。

Contract 最小类型单位、表面语法与最终规范术语 API 仍然开放；第一版可以使用小型 typed value
与函数，不为形式完整建立通用求解器、多层 class hierarchy、完整 registry 或 ontology template
generator。v1 只实现 NASNet 需要的固定机械操作，不开放任意 Writer function 注册。完成标志是
mapping、satisfaction 与 projection 能被独立测试，而且任何一层都没有 scope、split、采样或
leakage 决策。

### Checkpoint C：建立只读 preflight 与冻结首个交付样本

先为一个明确的配置 / fold 集合生成机器可读 preflight 报告，不立即写 NASNet 文件。检查：

- `nodes.csv` 的 LogicID 唯一性、连续性和类型计数；
- `node_features.npy` 的行数、维度、dtype 与节点顺序依据；
- committed train graph、train / test labels 的列、端点、label 集合和 fold 完整性；
- train / test 正样本互斥、cold-start 约束和已知 leakage 条件；
- 输入文件路径、大小与 hash。

若现有产物失败，固定 recovery / contract failure report 并进入 Checkpoint D；不允许 Reader、
checker 或 Writer 猜测缺失语义。

### Checkpoint D：最小上游有效性修复

只处理
[`内部正确性修复清单`](baseline_exporter_v1_internal_correctness_register.md)
中仍标记为本次阻断的事项，不借机实现完整未来对象模型。Validation 只有在上游协议已经声明时
导出；否则明确记录 absent，不在 adapter 或 baseline 内隐式切分。

完成标志：清单中的真实重跑准入条件全部满足，重新生成的选定样本通过 Checkpoint C 全部 hard
gates。

### Checkpoint E：实现最小 frame 与首个 NASNet exporter

在 HelixPipe 的 `src/helixpipe/exporters/` 实现 Checkpoint B 确认的最小 contract flow：

```text
legacy mapping -> Provided Contract
                      -> satisfy NASNet Required Contract
                      -> NASNet closed Projection
```

- 共用输入只表达已经提交的节点、特征、训练图、命名 train / validation / test pairs、节点映射和
  provenance，不升级为新的 core object，也不补做上游实验决定。
- NASNet exporter 只知道 NASNet 文件名、列顺序、dense local ID 和 dtype 要求。
- 后续 DrugBAN、MolTrans、iGRLDTI、DeepDTA 等 exporter 复用同一规范 contract checker，但各自
  声明 Required / Projection Contract 并保留原生格式；具体落地顺序留待后续讨论。

每次导出必须写：

- HelixPipe LogicID / authoritative ID 到 export-local ID 的双向可恢复映射；
- 输入与输出文件 hash、行数、shape、fold、seed、scope / protocol 标识；
- `input_layout = legacy_task_files_v0` 与 `export_format = nasnet_dti_v1`；
- exporter 版本和实际执行命令。

v1 不增加动态注册表、插件发现或深层抽象基类。若 NASNet loader 的 eager loading 或 BindingDB
hard-coded counts 确实阻止标准外部输入，先用 validate-only 证明，再在 baseline 仓库做最小、
独立记录的兼容修复；不得把语义修复放进 baseline。

### Checkpoint F：验证与 smoke run

按从便宜到昂贵的顺序验证：

1. legacy mapping / Provided–Required satisfaction / NASNet Projection 的小 fixture 单元测试；
2. 同一输入导出两次，比较 manifest 内容和文件 hash，证明确定性；
3. 对导出目录运行 NASNet-DTI `--validate-only`；
4. 在 `/e/zhucj/envs/nasnet-gnn` 中执行一个限制 fold、epoch / estimator 与 pair 数量的小规模
   smoke run；
5. 检查日志，确认 baseline 没有重新 split、negative sample 或改变节点范围。

Smoke run 只证明运行链路成立。其指标必须标记为 `smoke-only / non-reportable`。

### Checkpoint G：冻结第一版交付

验证通过后，把一次已接受的导出冻结到：

```text
/e/zhucj/helixpipe_all/_data/releases/baseline-exporter-v1/nasnet/
```

release 至少包含导出 manifest、映射、preflight / validate 报告、smoke 命令与结果摘要。大体积中间
产物继续留在 `_data/workspaces/urgent-adapter-prototype`，不复制回 git worktree，也不删除源数据。

## 5. 验收标准

以下条件全部满足才算 v1 完成：

- [ ] 路径根拆分有独立测试与 checkpoint；
- [ ] legacy mapping、contract satisfaction 与具体 Projection 的责任可独立测试，公共层不包含
  实验决策；
- [ ] nodes 与 features 行数、顺序身份、维度一致，缓存错误不能静默通过；
- [ ] NASNet 节点总体来自上游 committed scope，exporter 中没有 ligand / relation 筛选逻辑；
- [ ] 每个导出 fold 的 train / test 都有显式 0/1 labels；validation 缺失时有明确声明；
- [ ] split、negative sampling、cold-start 与 leakage policy 均由 HelixPipe 上游拥有并可追溯；
- [ ] export-local ID 映射可逆，所有图边和 label 端点都在有效范围内；
- [ ] train graph 与上游 committed graph 在映射后等价，未重新引入 validation / test positives；
- [ ] 相同输入重复导出的稳定字段与文件 hash 一致；
- [ ] NASNet-DTI `--validate-only` 退出码为 0；
- [ ] 至少一个受控 smoke run 退出码为 0，并产生可读取的 fold 结果；
- [ ] release 目录保留 manifest、校验报告、命令、环境和 `smoke-only` 标识。

## 6. 停止条件与延后项

遇到以下情况时停止 Reader / contract checker / Writer，回到上游解决：

- 需要 exporter 猜测节点与特征如何对齐；
- 需要 exporter 决定哪些 ligand / relation 应被删除；
- 需要 exporter 或 NASNet 决定 split、negative sampling 或 leakage policy；
- 同一 fold 的 committed graph 和命名 label 集合不能被唯一定位；
- 为了跑通必须改变 NASNet 的模型语义，而不只是修复外部输入兼容性。

本轮明确延后：最终 `PipelineResult` / `ResultBundle` schema、最终公共字段、动态插件发现、复杂
继承 / 注册机制、一次性实现所有具体 exporter、完整正式 benchmark、ligand-aware NASNet 变体，
以及 diagnostics 架构主线的实现。

## 7. 预计改动面

第一版预计是中小工程量，但上游产物重跑可能是主要耗时：

- HelixPipe 上游正确性：以
  [`内部正确性修复清单`](baseline_exporter_v1_internal_correctness_register.md) 为准；
- HelixPipe exporter frame：legacy mapping、contract checker、closed Projection、manifest 和 CLI /
  entry point；
- 首个具体 exporter：NASNet 格式投影与真实产物验证；
- 测试：小 fixture 单测、一个真实产物集成验证；
- NASNet-DTI：原则上零改动，只有被 validate-only 证明的 loader 兼容问题才做小补丁。

优先顺序始终是：先让语义有效，再通过共用边界组装 / 验证，再做目标格式投影，最后执行 baseline
验证并冻结 release。
