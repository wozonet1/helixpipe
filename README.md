# HelixPipe

HelixPipe 是一个面向药物发现图实验的、配置驱动的数据与实验图编译项目。它试图把多源生物医学
关系记录、实体解析规则、研究范围、数据增强和实验划分，编译为可审计、可复现、可比较的图实验
产物。药物—靶点相互作用（DTI）是当前参考任务，但项目关注的是更一般的图实验有效性问题。

项目仍处于架构与实现同步迁移阶段。本文只介绍当前真实入口和稳定方向；完整语义以
[`docs/`](docs/README.md) 中的 living docs（持续维护的当前文档）和最新有效 ADR 为准。

## 项目要解决什么

图学习实验的输入并不只是一个固定的边表。以下选择都会改变实验实际看到的数据世界：

- 不同来源的实体和关系怎样解析为统一身份；
- 哪些有效事实进入本次研究范围；
- 是否启用某些任务无关的增强关系层；
- train/test、fold、负样本和模型可见子图怎样形成；
- 每次范围收紧后，图的结构是否仍适合当前科研问题；
- 上述选择能否被追溯、复现并与其他实验公平比较。

HelixPipe 的目标是让这些选择成为显式、可查询的实验语义，而不是散落在临时脚本和 exporter
中的隐含副作用。它报告诊断证据，但不以一个通用“图健康分数”替代研究者的科学判断。

## 当前实现与设计状态

当前仓库已经具有：

- 基于 Hydra 的配置组合与命令行 override；
- BindingDB、GtoPdb、BRENDA 和 STRING 的 source-facing Processors；
- 实体身份、关系存储、实体校验和图编译的现有实现；
- Audit 与 Diagnostics 的基础能力和小型 DTI 测试 fixtures；
- PhysicalGraph 与 TaskGraph 编译路径的迁移基础。

当前已经接受、但仍在逐步落实的架构方向包括：

- Computation 与 Result 分层，以及可复现的逻辑依赖身份；
- 可复用的只读 QueryView 与 Metric；
- PhysicalGraph、FrozenResearchGraph、LayerMode 和 per-fold TaskGraph 的实验边界；
- committed scope 收紧后的持续图诊断；
- exporter 只翻译已经确定的实验产物，不暗中拥有 split、负采样或图裁剪策略。

因此，不应把文档中的全部目标语义理解为已经完成的公共 API。当前具体缺口见
[`docs/implementation_gaps.md`](docs/implementation_gaps.md)。

## 目标语义主线

下面是当前设计所依据的整体数据流；其中研究子图、View、Metric 与 exporter 边界仍在迁移：

```text
多源原始记录
    ↓  audited canonicalization / validation / relation resolution
PhysicalGraph
    ↓  candidate selection / freeze
FrozenResearchGraph
    ↓  LayerMode + per-fold task projection
TaskGraph / committed model-input graph
    ↓  format-only translation
外部模型仓库或实验消费者
```

这里的 `PhysicalGraph` 表示经过审计编译后成立的图事实；`FrozenResearchGraph` 固定后续实验共同
使用的研究总体；`TaskGraph` 表示某个 fold、角色与泄漏约束下的任务图。首次阅读这些术语时，
可从 [`docs/glossary.md`](docs/glossary.md) 开始。

## 运行入口

项目要求 Python 3.9 或更高版本，依赖声明见 [`pyproject.toml`](pyproject.toml)。准备好依赖与
本地数据后，从仓库根目录运行：

```bash
PYTHONPATH=src python -m helixpipe.run --help
```

该命令会列出当前可组合的 Hydra 配置组和默认配置。实际运行可以使用命令行 override，例如：

```bash
PYTHONPATH=src python -m helixpipe.run \
  data_structure=bindingdb \
  dataset_collection=gtopdb_brenda_aux \
  relations=DPL_sim \
  data_params=exp_cold_start_test
```

默认配置入口是 [`conf/config.yaml`](conf/config.yaml)。真实运行会读取 `data/` 下的本地数据，
并按 Hydra 配置写入运行目录；运行前应检查数据路径、缓存路径、GPU 和并行参数是否适合当前环境。

## 文档入口

- [`docs/README.md`](docs/README.md)：文档导航与推荐阅读顺序；
- [`docs/current_focus.md`](docs/current_focus.md)：当前正在讨论和记录的设计主线；
- [`docs/research_positioning.md`](docs/research_positioning.md)：科研定位、生态位与长期愿景；
- [`docs/architecture/README.md`](docs/architecture/README.md)：当前权威架构文档；
- [`docs/glossary.md`](docs/glossary.md)：当前术语契约；
- [`docs/project_structure.md`](docs/project_structure.md)：代码放置规则；
- [`docs/implementation_gaps.md`](docs/implementation_gaps.md)：已接受范围内尚未闭合的实现差距。

## 当前边界

HelixPipe 当前不是：

- 模型训练框架或完整 benchmark runner；
- 图数据库或通用图查询产品；
- 已完成的 PyG / DGL 一键导出平台；
- 自动保证连通、无泄漏或科研有效性的黑盒工具；
- 已经固定公共 API 的成熟发布版本。

当前设计工作的重点，是研究子图选择、增强检查和 fold 验证所需的图诊断能力与可视证据，而不是
具体界面设计。
