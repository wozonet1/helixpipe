# HelixPipe 仓库布局与代码放置规则

> 本文件只回答“代码现在在哪里，以及新增代码应该放在哪里”。术语含义由
> [`glossary.md`](glossary.md) 定义，架构推导由
> [`architecture/awareness_model.md`](architecture/awareness_model.md)、
> [`architecture/design_principles.md`](architecture/design_principles.md) 和 ADR 拥有；当前工作状态见
> [`current_focus.md`](current_focus.md) 与 [`implementation_gaps.md`](implementation_gaps.md)。

## 顶层布局

```text
HelixPipe/
├── src/
│   ├── helixpipe/            # 领域主包
│   └── helixlib/             # 与 HelixPipe 领域无关的轻量基础设施
├── conf/                     # Hydra / YAML 用户声明
├── tests/                    # 测试与小型可追踪 fixtures
├── docs/                     # 当前文档、ADR、notes 与历史归档
├── data/                     # 本地真实数据，不进入 git
└── analysis_outputs/         # 生成的分析结果，不进入 git
```

根 `README.md` 介绍项目定位和使用入口；`docs/README.md` 负责文档导航。本文件不重复二者。

## `src/helixpipe/`

```text
helixpipe/
├── configs/                  # Python 配置 schema 与注册
├── domain/                   # 跨执行层复用的领域语义类型
├── data_processing/
│   ├── datasets/             # source-facing Processors
│   └── services/
│       ├── capabilities/     # 可复用机械能力
│       ├── components/       # 拥有完整动作责任的 Components
│       └── *.py              # 既有 Core Objects 与过渡模块
├── pipelines/
│   ├── compilation/          # 产生可 checkpoint 数据产物的 Pipelines
│   └── diagnostics/          # 终止于只读观察结果的 Pipelines
├── diagnostics/              # Metric、report、renderer 与诊断注册能力
├── features/                 # 特征抽取与相似性计算
├── analysis/scripts/         # 一次性分析、验证和迁移脚本
├── utils/                    # HelixPipe 内部通用机械辅助
├── run.py                    # 当前运行入口
└── typing.py                 # 包级共享 typing
```

### 放置规则

| 新增内容 | 放置位置 | 不应承担 |
|---|---|---|
| 外部数据源接入与 canonical record 转换 | `data_processing/datasets/` | 下游 split、模型协议或图诊断策略 |
| 无业务 ownership 的计算、格式检查或条件求值 | `data_processing/services/capabilities/` | 独立 author `AuditFact` 或决定数据命运 |
| 具有完整 policy + execution 责任的动作 | `data_processing/services/components/` | 持有 run-level `AuditLedger` |
| 跨组件共享且不依赖物理 backend 的领域类型 | `domain/` | 查询执行、I/O 或 Pipeline 编排 |
| 完整、可独立 checkpoint 的流程 | `pipelines/compilation/` | 暴露内部 Step 作为下游身份 |
| 只读诊断工作流 | `pipelines/diagnostics/` | 改变主干数据或追加 data-change `AuditFact` |
| 可复用 Metric、报告或渲染能力 | `diagnostics/` | 暗中重做 split、scope 或 exporter policy |
| 节点特征和相似性计算 | `features/` | 定义实验 split 或模型评估协议 |
| 临时分析或迁移入口 | `analysis/scripts/` | 成为其他模块依赖的长期核心逻辑 |
| HelixPipe 内部的领域无关辅助 | `utils/` | 成为未分类业务代码的收容目录 |

具体 `Capability`、`Component`、`Step`、`Pipeline`、`Core Object`、`Metric` 和 `Diagnostics`
含义以 [`glossary.md`](glossary.md) 为准。本表只把已经确定的 ownership 映射到目录。

### `data_processing/services/`

新业务动作优先进入 `components/`，新机械能力优先进入 `capabilities/`。复杂 policy 与 executor
需要拆文件时保持同一 action stem，例如：

```text
components/molecule_property_filtering/
├── molecule_property_filterer_policy.py
└── molecule_property_filterer.py
```

`IDMapper`、`InteractionStore`、`SelectorExecutor`、`StructureProvider` 等既有 Core Objects
暂时保留在 `services/` 根目录。除非任务明确包含 core-object relocation，不在顺手整理中移动。
新的业务文件不应继续无分类地加入该根目录。

`components/task_graph_split/` 反映当前实现，不定义未来固定动作边界。涉及 task assignment、
negative sampling 或 committed model-input graph 的迁移，应先遵守 ADR-019、ADR-020 和 ADR-023，
再决定具体组件布局。

### `pipelines/`

当前编译 Pipeline 按产物边界放置：

```text
pipelines/
├── main_pipeline.py
├── compilation/
│   ├── feature_pipeline.py
│   ├── physical_graph/
│   └── task_graph/
└── diagnostics/
```

Step builder 靠近拥有它的 Pipeline，例如
`pipelines/compilation/physical_graph/validate_entities_step.py`。跨场景复用优先下沉到
Component 或 Capability，不把 Step 移成无上下文 utility。

不要恢复已经删除的旧顶层 Pipeline 兼容模块。新增 Pipeline family 时，先确认它是否产生一个
语义自洽、可独立 checkpoint 的产物；否则应当是现有 Pipeline 内的 Step、Component 或只读
Diagnostics。

### `diagnostics/` 与 `analysis/scripts/`

可以被 Pipeline、Component policy 或不同实验反复调用的图计算进入 `diagnostics/`。只服务一次
数据调查、迁移或人工验证的入口留在 `analysis/scripts/`。当脚本逻辑开始被第二个调用方依赖时，
先把可复用部分迁入正式模块，再保留薄脚本入口。

### Exporter

仓库当前没有稳定的 `src/helixpipe/exporters/` 包。需要新增 exporter 时，目标位置是该独立目录，
并遵守 [ADR-023](adr/023-layer-modes-scope-transitions-and-task-projections.md)：exporter 只翻译
已经确定的 artifact 和 manifest，不拥有 split、negative sampling、scope、LayerMode 或模型
输入图裁剪。

## `src/helixlib/`

`helixlib` 只容纳跨项目可复用、与 HelixPipe 领域语义无关的基础设施，例如缓存、路径、配置加载、
错误类型和随机性辅助。依赖 graph schema、entity / relation ontology、Audit、Pipeline 或 DTI
语义的代码留在 `helixpipe`。

将代码移动到 `helixlib` 前，应能说明它在没有 HelixPipe 的项目中仍然成立；仅仅“被多个文件
调用”不足以成为跨项目库。

## `conf/` 与 `src/helixpipe/configs/`

```text
conf/                       # 用户可编辑的 YAML 实例、preset 与 override
src/helixpipe/configs/      # Python schema、类型约束和注册逻辑
```

`conf/` 当前按 data structure、data params、dataset collection、relations、training、validators、
diagnostics、analysis 和 experiment 组织。新增配置先放到拥有该用户问题的分组；不要为单个调用点
创建新的顶层配置域。

## `tests/`

测试目录尽量镜像被测源码：

```text
tests/
├── configs/
├── data_processing/
├── diagnostics/
├── pipelines/
├── utils/
├── live_api/                # 依赖外部服务的显式 live tests
├── fixtures/mini_dti/       # 小型、可追踪的端到端 fixture
└── fixture_scripts/         # fixture 的生成方式
```

普通测试不得隐式依赖网络或本地真实数据。外部 API 检查进入 `live_api/`；生成脚本不能成为每次
测试前的必需步骤。新增模块时，测试优先进入对应镜像目录，而不是继续堆积在 `tests/` 根目录。

## `docs/`

```text
docs/
├── README.md                # 文档导航
├── current_focus.md         # 当前主线与最近 checkpoint
├── architecture/
│   ├── README.md            # 权威架构文档导航
│   ├── awareness_model.md   # 架构推导根模型
│   ├── design_principles.md # 跨决定长期原则
│   └── decision_map.md      # 决定到 owning ADR 的短索引
├── glossary.md              # 当前术语契约
├── research_positioning.md  # 科研定位、生态位与长期愿景
├── implementation_gaps.md   # 当前接受范围内的实现差距
├── roadmap.md               # 未来方向
├── adr/                     # 有时间性的决策记录
├── notes/                   # 尚未固定的设计和外部证据
├── risks/                   # 专题风险备忘
└── archive/                 # 仅保留仍有阅读价值的历史材料
```

同一结论只在 owning 文档保留完整解释，其他文件使用短链接。已完成过程默认交给 git 历史，不因
“可能以后有用”自动复制进 `archive/`。

## 新文件放置检查

新增文件前依次确认：

1. 它保存的是领域语义、执行能力、业务动作、流程编排、只读证据还是外部格式适配？
2. 是否已经有拥有同一责任的目录或模块？
3. 它是否在重复 glossary、ADR 或现有 Component 已经拥有的语义？
4. 若放入 `utils/`、`services/` 根目录或 `analysis/scripts/`，是否只是因为暂时无法分类？
5. 新位置是否会让下游绕过 owning Component / Pipeline 或建立第二套身份、Audit、split 或
   diagnostics 语义？

无法回答第一项时，先完成语义边界讨论，不以新目录代替设计决定。
