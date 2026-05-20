# HelixPipe: An Agent-Native, Declarative Knowledge Graph Compiler for Explainable AI4Science

`HelixPipe` 是一个面向 AI for Science（尤其是药物发现与靶点识别）量身定制的、智能体原生的、声明式异构图编译引擎。它专注于打通从“多源、肮脏、非结构化的生物化学底层数据库（Raw DBs）”到“高连通、无信息泄漏、立即可供深度学习框架（PyG/DGL）训练的异构知识图谱（Heterogeneous Graphs）”之间的最后一公里鸿沟。

传统数据清洗代码往往是面条式、不可重用的脚本，而 `HelixPipe` 采用**数据模型与物理策略完全解耦**的控制哲学。复杂的实验范式（如异构采样比例、冷启动剪枝、本体边路由、药理学归一化等）完全通过声明式的 YAML 配置文件定义。这使得人类科学家或 AI Agent 能够通过自然语言指令动态装配出高质量的学术级图数据。

---

## 🏗️ 核心架构：节点与边的双核数据模型

`HelixPipe` 的数据流构建在高度对称的**“双核数据模型（Dual-Core Data Model）”**之上。节点与关系被视为一等公民，由声明式的策略执行引擎进行统一管理。

```
              ┌─────────────────────────────────────────┐
              │        Raw Data Sources (Processors)     │
              │     (BindingDB, GtoPdb, BRENDA, STRING) │
              └────────────────────┬────────────────────┘
                                   │ (Normalize & Aggregate)
                                   ▼
             ┌───────────────────────────────────────────┐
             │       HelixPipe Dual-Core Engine          │
             │                                           │
             │   ┌───────────────────────────────────┐   │
             │   │   IDMapper (Node Metadata SSOT)   │   │
             │   └───────────────────────────────────┘   │
             │   ┌───────────────────────────────────┐   │
             │   │  InteractionStore (Edge Warehouse)│   │
             │   └───────────────────────────────────┘   │
             └─────────────────────┬─────────────────────┘
                                   │ (Enrich, Validate & Prune)
                                   ▼
              ┌─────────────────────────────────────────┐
              │       Edge Ontology & Routing Table     │
              │  (Evaluates and checks valid triplets)  │
              └────────────────────┬────────────────────┘
                                   │ (Compile to PyG / DGL)
                                   ▼
              ┌─────────────────────────────────────────┐
              │    Agent-Ready Heterogeneous Graph      │
              │  (graph.pt / nodes.csv / features.npy)  │
              └─────────────────────────────────────────┘
```

- **`IDMapper` (节点中心)：** 实体身份的唯一事实来源（SSOT），负责追踪每个实体的来源、多重子类型（如 `drug`, `ligand`）和映射生命周期。
- **`InteractionStore` (边中心)：** 关系交互的中央仓库，提供了一套强大的、遵循不可变模式的 API（`query`, `difference`, `filter_by_entities`），彻底消灭了关系数据在传递中的状态污染。

---

## 🌟 关键特性与设计哲学

### 1. 🔌 极度灵活的“插件化”数据源接入 (Plug-and-Play Processors)

`HelixPipe` 遵循**开闭原则（Open-Closed Principle）**。如果你需要接入一个全新的数据源（如 DrugBank 或自研私有数据），你或你的本地 AI Agent **无需修改任何一行核心流水线代码**。
只需要继承 `BaseProcessor` 编写一个专用的翻译器类（Processor Plugin）：

- 实现原始数据的加载、关系字段翻译、以及领域特定过滤（如亲和力阈值筛选）。
- 一旦编写完成，只需在 `conf/dataset_collection/` 下进行注册，引擎会自动将其纳入全局合并、节点特征对齐与统一校验流水线中。

### 2. 🛡️ 完备的中心化数据校验与可观测性分析 (Validation & Observability)

为了避免生物图数据常见的“脏数据流入导致模型性能虚高”的问题，`HelixPipe` 实施了多阶段、中心化的严苛质量控制体系：

- **统一结构验证：** 集成 `EntityValidator`，对所有实体的 SMILES 语法、蛋白质序列进行字符集校验，统一执行 canonical 规范化，拒绝无效分子和不匹配的 UniProt ID。
- **在线一致性审计：** 内置 `diagnostics.py`，支持多线程向远程 PubChem (PUG REST) 和 UniProt KB 获取最新元数据，实时审计本地数据的一致性与准确率。
- **拓扑可观测性：** 提供了专门的数据分析套件（`analyze_graph_topology.py`），在图数据交付前自动计算连通分量占比（LCC）、平均度数、无标度（Scale-Free）特性，确保数据质量“完全可视”。

### 3. ✂️ 基于 K-Core 算法的图拓扑提纯 (Topological Pruning)

普通的随机采样会切断多跳路径，在图里制造出大量只连有一条边的“叶子节点”和孤岛。这对于异构图神经网络（如 HGT）的注意力学习和路径可解释性（Explainability）是致命的。
`HelixPipe` 引入了声明式的**关系特定 K-Core 算法**：

- 用户可以显式指定在某个特定关系（如 `drug_protein_interaction`）中，特定节点类型（如 `drug`）的最低度数必须 $\ge 2$。
- 引擎会在组装前通过迭代循环自动剥离低度数叶子节点，确保留下的每个节点都处于一条长连通路径的骨干网中。

### 4. 🧪 领域感知的药理学归一化 (Domain-Aware Normalization)

图神经网络的边权重代表信息流动的强度。`HelixPipe` 抛弃了粗暴的线性 Min-Max 归一化，根据边物理特性的不同实施精准归一化：

- **亲和力边（DTI/LTI）：** 自动转换为**负对数结合常数 ($pKd/pKi$)**：$9.0 - \log_{10}(Kd)$。完美解决了高低亲和力的量级挤压问题（区分 10nM 与 100nM），并自动实现了“结合越强、权重越大”的药理学语义反转。
- **置信度边（PPI）：** 使用绝对缩放（`combined_score / 1000`），无损保留 STRING 数据库的置信概率。
- **相似性边（Similarity）：** 保持原始 Cosine 绝对相似度值，避免 Min-Max 破坏绝对化学相似性的物理基准。

### 5. 🤖 智能体原生与 MCP 支持 (Agent-Native & MCP Tools)

因为 `HelixPipe` 的所有重构（ADR-007, ADR-009, ADR-010）彻底实现了“意图”与“执行”的剥离，它天然适合作为 **Model Context Protocol (MCP)** 的工具。
大语言模型（如 Claude）可以秒速理解 HelixPipe 的配置文件 Schema。用户只需对 Agent 说出一句意图，Agent 即可自动组合出正交的 YAML 规则，调用底层引擎，并将输出的 CSV 异构图自动通过内置的 `converters` 编译为可直接用于加载训练的 PyG `.pt` 图对象。

---

## ⚙️ 声明式配置示例 (Declarative Config)

一个典型的、体现本体解耦的 `exp_cold_start_test.yaml` 实验策略配置：

```yaml
# conf/data_params/exp_cold_start_test.yaml
defaults:
  - filtering: strict # 开启严格理化性质过滤
  - sampling: colddrug_ligand_1-1_sample-0.1 # DTI与LTI配比采样策略
  - bindingdb: bindingdb_strict
  - gtopdb: default
  - brenda: default
  - stringdb: default
  - _self_

name: exp_cold_start_test

# 拓扑剪枝控制：保留致密连通主干
topology_pruning:
  enabled: true
  constraints:
    - edge_type: "drug_protein_interaction"
      node_type: "drug"
      min_degree: 2 # 每一个 drug 在 DTI 中至少要结合 2 个 protein
    - edge_type: "drug_protein_interaction"
      node_type: "protein"
      min_degree: 1

# 相似度阈值绝对控制
similarity_thresholds:
  drug_drug_similarity: 0.85
  ligand_ligand_similarity: 0.9
  protein_protein_similarity: 0.95
```

---

## 🚀 快速开始

### 1. 人类运行模式 (Manual Executing)

激活你的 conda 环境，通过命令行覆盖或组装你的参数启动全管线：

```bash
python src/helixpipe/run.py \
  data_structure=bindingdb \
  dataset_collection=gtopdb_brenda_aux \
  relations=DPL_sim \
  data_params=exp_cold_start_test \
  training.k_folds=5
```

### 2. 智能体运行模式 (Agentic MCP Mode)

如果你已经通过 `converters/pyg_exporter.py` 开启了 MCP 端口：

```text
User: "Claude, please build me a GNN-ready HeteroData graph."
      - Include BindingDB and GtoPdb interactions.
      - Apply strict drug-molecular-weight filtering (150-550).
      - Retain only high-affinity DTI edges (<100 nM).
      - Perform K-Core pruning to ensure every drug has >= 2 targets.
      - Convert the final results directly to PyTorch Geometric .pt format.

Claude: (Thinking...)
        1. Parse the user request to data_params.yaml structure.
        2. Set bindingdb.affinity_threshold_nM=100.
        3. Enable topology_pruning with drug min_degree=2.
        4. Run HelixPipe pipeline tool with 'pyg' export flag.
        ...
        [Tool Output] -> "SUCCESS: PyG graph generated and saved at 'processed/.../graph.pt'"

Claude: "I've successfully compiled your graph. It is fully connected and saved at
        'processed/.../graph.pt'. You can directly load it in your training loop:
        `data = torch.load('processed/.../graph.pt')`"
```
