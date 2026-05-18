# 未来项目结构说明

> 记录 HGT + alpha-entmax 可解释 DTI 模型集成后的完整项目结构。
> 相关架构决策见 [ADR-011](adr/011-model-sibling-package.md)。

---

## 总览

```
HelixPipe/
├── src/
│   ├── helixpipe/            # 数据引擎（现有，不改动）
│   ├── helixmodel/           # 模型与可解释性（新增）
│   ├── helixlib/             # 共享工具库（现有）
│   └── analysis/             # 独立分析诊断工具（现有）
├── conf/                     # Hydra 配置（两者共用）
├── tests/
├── docs/
│   ├── adr/
│   ├── model_risks.md
│   └── project_structure.md
├── data/                     # 原始数据与管线输出
└── ...
```

---

## src/helixpipe/ — 数据引擎（现有，不改动）

定位：纯数据处理管线，负责从多源异构生物数据中构建知识图谱。不包含任何模型训练或推理逻辑。

```
helixpipe/
├── pipelines/          # 流水线编排（main_pipeline.py 等）
├── data_processing/
│   ├── datasets/       # 各数据源的 Processor 插件
│   └── services/       # 核心服务（IDMapper, InteractionStore, GraphBuilder 等）
├── features/           # 特征提取（ESM, ChemBERTa）
├── configs/            # 结构化配置 dataclass
└── typing.py           # 类型定义
```

设计原则：ADR-003（插件式数据源）、ADR-006/008（双核数据模型）、ADR-007/009（策略驱动选择器）。

---

## src/helixmodel/ — 模型与可解释性（新增）

定位：消费 helixpipe 的输出，实现异构图上的 DTI 预测、可解释性分析和 LLM 驱动的解释生成。

```
helixmodel/
├── __init__.py
├── convert/            # 数据转换层
│   ├── __init__.py
│   ├── hetero_data.py  # CSV+.npy → PyG HeteroData 转换
│   └── dataloader.py   # DataLoader 构建（含负采样 collate）
│
├── models/             # 模型定义
│   ├── __init__.py
│   ├── hgt.py          # Heterogeneous Graph Transformer 主模型
│   ├── attention.py    # alpha-entmax 稀疏注意力层
│   └── head.py         # 预测头（DTI link prediction）
│
├── explain/            # 可解释性模块
│   ├── __init__.py
│   ├── path_extractor.py   # 从注意力权重提取推理路径
│   └── path_formatter.py   # 路径格式化为人类可读结构
│
└── agent/              # LLM agent 解释生成
    ├── __init__.py
    ├── searcher.py     # 生物学文献/数据库检索 agent
    └── generator.py    # LLM 解释文本生成
```

### convert/ — 数据转换层

**功能**：将 helixpipe 的 CSV 边列表 + .npy 特征矩阵转换为 PyG `HeteroData` 对象。

**为什么独立成子包**：
- helixpipe 的输出格式（全局 LogicID CSV）和 PyG 的输入格式（`HeteroData` with `edge_index`）有本质差异
- 需要处理 ID 重映射（全局 LogicID → 局部 0-based 索引）、节点类型标注、边类型分组
- 转换逻辑只服务于模型，不属于数据引擎的职责

### models/ — 模型定义

**功能**：HGT 模型、alpha-entmax 注意力层、DTI 预测头。

**关键设计**：
- `hgt.py`：基于 PyG 的 `HGTConv` 或自定义实现，处理多类型节点和多类型边
- `attention.py`：将标准 softmax attention 替换为 alpha-entmax 稀疏注意力，支持 per-layer alpha
- `head.py`：link prediction head，支持从注意力路径中提取置信度

### explain/ — 可解释性模块

**功能**：从训练好的模型中提取推理路径并格式化。

**与 models/ 的关系**：models 输出注意力权重，explain 负责"解读"这些权重。两者关注点不同——models 关心预测准确性，explain 关心路径可读性。

**关键职责**：
- 从多层注意力矩阵中提取 top-k 推理路径
- 区分交互边路径和相似性边路径
- 将 (LogicID, edge_type, score) 元组转换为 (实体名称, 关系描述, 置信度)

### agent/ — LLM agent 解释生成

**功能**：接收 explain/ 输出的推理路径，检索生物学证据，生成人类友好的解释。

**关键职责**：
- `searcher.py`：根据路径中的实体 ID 和关系类型，查询 UniProt/PubChem/STRING/文献数据库
- `generator.py`：将推理路径 + 生物学证据组装成 prompt，调用 LLM 生成自然语言解释

---

## src/helixlib/ — 共享工具库（现有）

**功能**：路径管理、缓存、配置加载等通用工具。helixpipe 和 helixmodel 都依赖它。

**不变**：不因模型引入而修改。

---

## src/analysis/ — 独立分析诊断工具（现有）

**功能**：数据质量分析、管线诊断、可视化等独立脚本。

**与 helixmodel/explain/ 的关系**：analysis 是通用的、面向数据的诊断工具；explain 是面向模型的、服务于最终解释输出的模块。两者不重叠。

---

## conf/ — Hydra 配置（共用）

```
conf/
├── config.yaml                 # 入口配置
├── data_structure/             # 数据源与 schema 配置（pipeline 使用）
│   ├── _base.yaml
│   ├── bindingdb.yaml
│   ├── brenda.yaml
│   └── stringdb.yaml
├── training/                   # 训练/划分配置（pipeline 使用）
│   ├── _base.yaml
│   └── cold_drug_protagonist_eval.yaml
├── relations/                  # 边类型与 flags 配置（pipeline 使用）
├── data_params/                # 特征提取配置（pipeline 使用）
├── model/                      # 模型配置（新增，model 使用）
│   ├── _base.yaml              # 默认模型超参
│   └── hgt_entmax.yaml         # HGT + alpha-entmax 专属配置
└── experiment/                 # 实验级覆盖（超参搜索用）
```

**为什么共用 conf/**：
- 统一 Hydra 入口：`python -m helixpipe.run` 和 `python -m helixmodel.train` 共享同一配置树
- 超参搜索时可以同时覆盖数据参数和模型参数（如 `python -m helixmodel.train model.alpha=1.3 training.k_folds=5`）
- 避免配置分散在两个目录导致的不一致
