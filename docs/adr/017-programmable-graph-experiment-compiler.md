### **ADR-017: 确立 programmable graph experiment compiler 与 observability plane 定位**

**状态：** 已接受 (Accepted)

**日期：** 2026-07-07

**Current awareness mapping：**

- Governing: experiment-aware
- Supporting: biology-aware、graph-aware、computation-aware
- Mapping note: 2026-07-17 retrospective index；原文的 compiler / observability 定位不变，
  当前 awareness 模型只负责解释其核心窄腰为何成立。

**仍然有效：**

- HelixPipe 是面向科研关系数据的 programmable graph experiment compiler；
- scientific observability plane 是核心能力，不是附加展示层；
- HelixPipe 保存实验语义，外部工具提供通用算法、存储、图计算和训练机械能力；
- DTI 是 demanding reference workload，不是 core vocabulary 的上限。

**后续具体 owner：**

- 统一 View、Metric 与 action ownership 见 ADR-019；
- Computation identity、Hub、Result 与 checkpoint 见 ADR-020；
- Fact / Ledger observability 见 ADR-021；
- FrozenResearchGraph augmentation branches 见 ADR-022。

这些 ADR 分别落实本文定位下的具体机制，但不改变本文的 compiler / observability 根决定。以下
正文保留 2026-07-07 对项目定位作出的原始决定。后来讨论形成的 metapath View、候选后端、task
recipes 和 diagnostics target 路线已迁入 `docs/roadmap.md`，不回填在本 ADR 中。

#### **背景 (Context)**

HelixPipe 最初从 DTI benchmark 数据处理出发，但当前设计已经超出“把一个固定数据集预处理成某个模型输入”的范畴。`IDMapper`、`InteractionStore`、`node_ontology` / `edge_ontology`、physical graph / task graph、split / leakage policy、baseline exporter 和 `AuditFact` / `AuditLedger` 的演进共同指向一个更底层的问题：

> 研究者如何把自己拥有的 biomedical relation records 和外部资源，编译成可控、可诊断、可复现、可导出的 graph experiment views？

现有相关工具位于不同层级：

- TDC 主要降低使用现成 therapeutic ML datasets、tasks、splits、evaluators 和 leaderboards 的成本。
- OpenBioLink 主要提供已构造 biomedical KG benchmark，以及 link prediction split / evaluation 框架。
- DGL / PyG 主要提供 graph tensor、message passing、sampling 和 GNN 训练运行时。
- 普通 DTI / KG 模型仓库通常把 dataset construction、split、negative sampling、model input formatting 和 evaluation 混在模型特定代码中。

HelixPipe 需要明确自己的位置：它不应与这些工具在同一层级竞争“谁的数据集更多”或“谁的模型更强”，而应成为把用户自有数据编译成 graph experiment views 的中间基础设施。

#### **决策 (Decision)**

HelixPipe 的长期定位是：

> A programmable graph experiment compiler with a scientific observability plane.

中文表述为：

> 面向科研关系数据的可编程图实验编译器，并内置科研级可观测与控制平面。

这里的 `graph experiment compiler` 指 HelixPipe 接收用户自有 records、source-specific resources 和声明式配置，将其编译为一组有明确身份、关系、图层、实验视图和导出契约的 artifacts：

```text
raw records / user resources
  -> canonical identity
  -> typed relation facts
  -> physical graph
  -> augmentation candidates
  -> task / fold graph views
  -> model-specific export views
```

这里的 `scientific observability plane` 指 HelixPipe 不只输出模型输入，还应让研究者能在 run、step、component、fold、edge、entity 和 resource 粒度追问：

- 这条 record / edge / entity 为什么被保留、丢弃、遮蔽或采样？
- 某个 fold 下哪些 PPI / GO / similarity / pathway edges 对模型可见？
- cold-start 或 temporal protocol 下哪些信息被遮蔽，哪些信息构成 leakage 风险？
- 某个资源对 node coverage、edge coverage、degree、component、label pool、negative pool 或模型输入贡献了什么？
- 固定 checkpoint 后，能否在 entity / edge 粒度下钻、筛选、比较和重放？

因此，diagnostics、audit facts、checkpoint identity、graph view delta、fold-specific visibility query 和 resource contribution analysis 不是附加展示功能，而是 HelixPipe 的核心价值之一。

#### **与相关工具的层级区别**

HelixPipe 与 TDC、OpenBioLink、DGL / PyG 的关系应按抽象层级理解：

| 工具 / 框架 | 中心对象 | 用户主要获得什么 | HelixPipe 的区别 |
| --- | --- | --- | --- |
| TDC | Therapeutic ML tasks / datasets | 现成数据、split、evaluator、leaderboard | HelixPipe 让用户把自己的数据编译成可控 task / graph views |
| OpenBioLink | Biomedical KG benchmark | 已构造 KG、link prediction split / evaluation | HelixPipe 关注用户自有 records 到 graph experiment views 的编译过程 |
| DGL / PyG | 图模型运行时 | graph tensor、message passing、sampling、训练 API | HelixPipe 产出这些运行时可消费的受控图视图 |
| 模型仓库 | 单个模型和复现实验 | 模型特定 loader、split、训练脚本 | HelixPipe 将数据构造和实验协议从模型代码中解耦 |

TDC 或 OpenBioLink 可以成为 HelixPipe 的输入前端或导出后端风格。DGL / PyG 可以成为 HelixPipe 的 exporter target。它们不是 HelixPipe 的直接替代物。

#### **为什么这是一个有边界的“混合物”**

HelixPipe 看起来像 dbt、LLVM / MLIR、Nextflow / Snakemake 的领域化混合物，这是由问题本身决定的，而不是架构失焦：

- 像 dbt：用户需要声明 source schema、relation role、ontology、policy 和检查，而不是手写一次性数据脚本。
- 像 LLVM / MLIR：系统需要稳定中间表示；前端接不同数据源，后端导出不同模型格式。
- 像 Nextflow / Snakemake：科研流程需要可复现、可组合、可 checkpoint 的 pipeline。
- 但 HelixPipe 的领域对象是 biomedical relation data 和 graph experiment views，而不是通用 SQL 表、通用程序 IR 或通用文件任务。

关键不是减少 HelixPipe 对图实验语义的所有权，而是形成稳定的窄腰：核心层管最少但最底层的对象，资源、模型和展示形态通过扩展层接入。

#### **核心窄腰 (Core Waist)**

下面这些能力应归属于 HelixPipe core，因为它们共同定义 graph experiment 的可编译性、可复现性和可解释性：

- `canonical identity`：外部身份到 canonical entity / graph identity 的编译边界。
- `typed relation facts`：source records 到 typed relation / edge candidate 的语义边界。
- `node_ontology` / `edge_ontology`：节点类型、边类型、base relation、category 和路由表。
- `graph views`：physical graph、augmentation candidates、task / fold graph、export view。
- `visibility policy`：split、fold、cold-start、temporal、leakage、mask 和 role assignment。
- `provenance / evidence`：source、version、evidence code、confidence、normalization strategy 和 policy identity。
- `checkpoint identity`：固定可重放 artifacts、fold-local view 和 diagnostics target。
- `scientific observability`：`AuditFact`、diagnostics snapshot、graph view delta、edge / entity 查询、resource contribution 和 leakage legality checks。
- `export projection contract`：同一 task view 到不同模型生态的格式投影，而不是让模型仓库重新定义实验数据。

这些核心概念不是 DTI 专属词表，而是 relation-centric scientific graph tasks 的稳定抽象轴。DTI 是当前 reference workload；PPI、GO、pathway、disease-gene、protein function prediction、gene perturbation 或其他 biomedical relation learning 场景若满足多源实体、多类型关系、协议可见性、provenance、diagnostics 和 export projection 的需求，应优先通过 domain package / adapter 扩展，而不是重写 core vocabulary。

#### **扩展层 (Extension Surface)**

下面这些应尽量通过插件、registry、adapter 或 package 接入，不应硬编码进 core：

- 具体资源接入，例如 BindingDB、GO、STRING、Reactome、DisGeNET、TDC dataset 或内部 assay。
- 具体领域包，例如 DTI、PPI、GO/pathway、disease graph、gene perturbation。
- 具体 feature extractor，例如 ESM、ProtBERT、ChemBERTa、Morgan fingerprint、GO embedding。
- 具体 augmentation policy，例如 PPI context、GO term nodes、similarity edges、pathway edges。
- 具体 exporter，例如 TDC-style pair table、OpenBioLink-style triples、DGL / PyG graph、NeoDTI / DTINet matrices、DrugBAN / NASNet adapters。
- 具体 dashboard、report template、plotting widget 或 MCP-facing interactive tool。

扩展层的目标不是绕过 core，而是让用户接入新资源后能够原生继承 identity normalization、relation typing、split / leakage policy、diagnostics、checkpoint 和 exporter projection。

#### **当前实现状态**

当前代码应理解为 DTI reference implementation，而不是终局边界。

已有方向与本 ADR 基本一致：

- `IDMapper` 已经承担 canonical identity compiler 的角色。
- `InteractionStore` 已经围绕 relation records、canonicalization 和 source provenance 组织。
- `node_ontology` / `edge_ontology` 已经提供 graph semantics registry。
- physical graph / task graph 分层已经存在。
- `split_records` 已经表达 protocol-aware fold view construction。
- `AuditFact` / `AuditLedger` 已经成为 run-level fact container 和 component-authored evidence layer。

仍然存在 DTI reference-domain 的实现层耦合：

- feature pipeline 当前主要按 molecule / protein 两组 embedding 组织。
- graph builder 当前包含 molecule similarity / protein similarity 的专门入口。
- entity validation 当前以 molecule / protein eligibility 为第一用例。
- split defaults 和 cold-start 配置仍带 DTI 场景假设。

这些耦合是阶段性可接受的。当前任务不是立刻重写为完全通用框架，而是在保持 DTI reference workload 可工作的同时，逐步把 source processor、feature extractor、augmentation policy、diagnostics recipe 和 exporter 收敛成稳定 extension contracts。

#### **非目标 (Non-Goals)**

本 ADR 不要求 HelixPipe 成为任意 RDF / KG / ETL 平台。

本 ADR 不要求立即把所有 DTI-specific 代码移出 core。

本 ADR 不要求一次性实现完整插件系统、MCP tools、dashboard、recipe registry 或所有外部 exporter。

本 ADR 不要求 HelixPipe 替代 TDC、OpenBioLink、DGL / PyG 或具体模型仓库。HelixPipe 的目标是连接和编译这些生态可消费的数据对象。

#### **后果 (Consequences)**

**正面影响：**

- HelixPipe 的创新点从“又一个 DTI / KG 数据处理工具”收束为更稳定的 graph experiment compilation infrastructure。
- diagnostics / audit / checkpoint / fold-specific query 被明确为核心价值，而不是后续展示层。
- DTI 可以作为 demanding reference workload 继续推进，同时不把框架愿景锁死在 DTI。
- 用户可编程接口的目标更清楚：接入新资源后应自动继承 core semantics，而不是只生成一个新文件。
- 与 TDC / OpenBioLink / DGL / PyG 的关系更清晰，可避免重复建设式叙事。

**负面影响/权衡：**

- core / extension 边界需要持续维护；过早插件化会拖慢当前 DTI 闭环，过晚插件化会让 reference-domain 假设固化。
- “graph experiment compiler” 的定位比单模型或单数据集更抽象，需要用小而硬的 demo 和 exporter 闭环降低用户理解成本。
- observability plane 进入 core 会提高事实层、checkpoint、diagnostics schema 和 query API 的稳定性要求。

#### **关联文档**

- `docs/glossary.md`
- `docs/research_positioning.md`
- `docs/architecture/decision_map.md`
- `docs/current_focus.md`
- `docs/adr/011-strict-type-system-and-node-ontology.md`
- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md`
- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
- `docs/adr/022-frozen-research-graph-augmentation-branches.md`
