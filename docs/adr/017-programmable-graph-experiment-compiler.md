### **ADR-017: 确立 programmable graph experiment compiler 与 observability plane 定位**

**状态：** 已接受 (Accepted)

**日期：** 2026-07-07

**修订：** 2026-07-17。Diagnostics 被固定为终止于只读观察结果的工作流；若 Component 消费
MetricComputation 并改变主干，该 metric 是 policy evidence，不是最终 Diagnostics。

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

这也构成新增抽象的必要性检验：core 中的每个新抽象都应能指出自己保存了哪一种实验语义；
只提供通用图算法、查询、储存、绘图或训练机械能力时，应优先复用成熟工具并通过薄适配或后端
编译接入。完整审查规则见 `docs/design_principles.md` 第 9 节。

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

#### **Audit flatness 与 coordinate-derived views**

`AuditFact` / `AuditLedger` 应保持扁平事实层，而不是为每类数据处理动作引入固定的 `EntityValidationAudit`、`RelationNormalizationAudit`、`NegativeSamplingAudit` 等 audit 家族类。

Audit 的稳定核心是：

```text
AuditFact
  + AuditPipelineContext / AuditStepContext / AuditComponentContext
  + subject_selector
  + event
  + metadata
```

其中 context 坐标表达 `data_layer`、`pipeline_step` 和 `component`，view / query / projection 再按
这些坐标组织用户想看的解释。例如用户可以查询 `validate_entities` step 的 facts、`EdgeResolver`
未能编译进 PhysicalGraph 的 source relation records，或某个 negative sampler 产出的 sample
acceptance / rejection evidence。某个 fold 下被 blocked / masked 的有效 frozen edges 不写成
AuditFact；它们通过 per-fold manifest / provenance 和只读 Metric / Diagnostics 查询。

这种扁平化有三个动机：

- 新 processor、filter、resolver、splitter、sampler 或用户自定义 component 只要产出 `AuditFact`，就能进入同一套 view / query / SQL-backed backend，而不需要注册新的 audit 本体类。
- 审计类别应是坐标派生的 view，而不是框架预设的固定类型；这样不同 domain package 可以重组 step / component 边界，而不破坏 audit core。
- audit 负责解释 record / entity / relation / sample 在数据编译过程中的命运；diagnostics 负责观察已经形成的图产物或训练产物，二者不应通过命名互相污染。

#### **Feature provenance 与 user-declared visibility**

预训练 embedding、外部 feature、GO / KG-derived feature 和相似度矩阵也属于模型可见的数据条件。它们可能携带 pretraining corpus、外部知识库、全图结构或下游任务 proxy 信息，因此在 cold-start、temporal split 或 strict leakage protocol 下需要被记录和审查。

HelixPipe 不应试图自动证明某个预训练模型或 embedding 完全没有信息泄漏。ESM、ProtBERT、ChemBERTa、KG embedding、GO embedding 或其他外部表征的语料透明度、时间截断、去重策略和领域风险高度依赖具体科研语境，应由研究者基于领域知识和任务定义判断。

因此，feature visibility 的原则是：

```text
user-declared, framework-enforced, provenance-recorded
```

也就是说，HelixPipe 的责任是提供浅但结构化的追踪和执行边界：

- 记录 feature / embedding 的 source inputs、feature family、模型或资源版本、生成策略和可选风险说明。
- 允许用户声明 feature 在不同 protocol / fold / cold-start / temporal setting 下的 visibility policy。
- 在 task graph / export view 构造时执行用户声明的 feature visibility policy。
- 在 per-fold manifest / provenance 或 diagnostics 中记录本轮模型实际可见的 feature artifacts。
- 支持 feature-level ablation 和 `user_review_required` 一类风险标记。

HelixPipe 不应内置一套通用规则来断言 ESM 一定安全、GO feature 一定不安全、或某个 external embedding 必须在某类 split 下被遮蔽。框架应把这些科学判断显式化、可复现化，并在用户声明后负责执行和记录。

#### **Future view direction: schema-derived / metapath views**

部分异构图模型和分析并不直接消费完整 task graph，而是消费由图 schema 推导出的派生视图，例如 metapath adjacency、typed subgraph、random-walk corpus、weighted edge list、feature aggregation 或 exporter-only projection。

这里的 metapath 指 schema-level path template，而不是 KEGG / Reactome 这类 biological pathway。例如：

```text
protein -> GO_term -> protein
drug -> protein -> GO_term -> protein
drug -> disease -> gene/protein
```

这些路径可以在 fold-visible graph view 上生成派生关系，例如 `protein_functional_context`、`drug_functional_target_context` 或 `disease_mediated_target_context`。同一条 metapath 可以有多种 materialization：

- weighted edge list
- adjacency matrix
- random-walk corpus
- typed subgraph
- feature aggregation
- exporter-only projection

因此，未来 view API 应允许用户或插件声明 derived relation schema、metapath recipe 和 materialization target。HelixPipe core 的责任是保证这些派生视图在 task / fold visibility 之后生成，并记录 recipe、source view、provenance summary、path count、filter / threshold / top-k 等 materialization policy。具体 materializer 应作为 extension surface 接入，而不是由 exporter 各自偷偷重新解释底层 graph facts。

这个方向不是当前实现要求。短期只需保持 `GraphViewRecipe` / `MetapathRecipe` 的设计空间，避免把 export view 固定为唯一的 full-edge-list 形态。

#### **Future backend direction: DuckDB tabular backend**

HelixPipe 的许多核心对象天然可以投影为表：`AuditFact`、relation records、nodes、resolved edges、task / fold edges、diagnostics tables、graph view snapshots 和 derived view materializations。未来可以优先把 DuckDB 作为本地 tabular graph experiment backend，而不是把它理解为 GNN 训练 backend。

DuckDB 适合的职责包括：

- audit / fact query backend
- relation record 和 edge table filtering / join / aggregation
- diagnostics snapshot 与 resource contribution analysis
- fold-visible graph view 查询
- join-based metapath / derived view materialization
- CSV / Parquet / artifact-local reproducible query layer

DuckDB 不应替代 PyG / DGL / torch sparse / GraphBLAS 等训练或大规模图计算后端，也不能替代 metapath policy 控制。高频 GO term、hub nodes 或高阶路径仍可能造成组合爆炸；因此 derived view materialization 仍应由 visibility filter、top-k、threshold、degree cap、information-content filter、lazy recipe 和 cache manifest 控制。

长期接入时应通过 backend protocol 隐藏具体 SQL 实现，例如 `AuditLedgerBackend`、`RelationStoreBackend`、`GraphViewBackend` 或 `DerivedViewBackend`。业务层不应到处手写 DuckDB SQL。MySQL / Postgres 更适合未来多人服务化、权限管理或在线协作场景；当前本地科研编译和 diagnostics 默认更适合 DuckDB 这类零服务依赖的分析型后端。

#### **Task recipes, policy compilation, and relation-role diagnostics**

异构图中的边不应只按 biological relation 解释，也不应默认认为相连节点代表相似性。某些边是 label candidates，某些边是 context，某些边是 augmentation、membership、similarity、evidence 或潜在 shortcut。这个问题与 heterophily / relation-role diagnostics 相关，但不应通过把 `message_passing_default` 或实验角色硬编码进 `edge_ontology` 解决。

HelixPipe 的分层应保持：

```text
ontology:
  描述实体和关系是什么

task / policy config:
  描述本次实验要预测什么、哪些 facts 可见、哪些 facts 被遮蔽

diagnostics:
  描述这种使用方式产生了什么结构后果和 shortcut / leakage 风险
```

当前 `evaluation_scope`、background store、cold-start / leakage policy 和 task graph 已经提供了足够的底层表达：用户可以声明本任务要评估的关系集合，其他关系作为背景候选，再由 protocol policy 决定哪些背景 facts 进入模型可见图。

未来更合适的增强不是新增全局 relation-role registry，而是提供 task recipe / preset 作为高阶入口。例如 `dti_cold_target_with_ppi_go`、`ppi_prediction_with_go` 或 `drug_repurposing_with_disease_context` 可以把用户的任务意图编译成显式底层 config：

- `evaluation_scope`
- `pool_scope`
- background / leakage policy
- feature visibility policy
- metapath / derived-view recipes
- exporter settings
- diagnostics checks

底层 config 仍是权威、可审查、可复现的运行输入；recipe 只是更友好的 front-end。Recipe 编译结果应写入 manifest，避免高阶 preset 变成不可追踪的隐式行为。

Relation-role diagnostics 也应作为 task-aware diagnostics preset，而不是 ontology 字段。常见检查可以包括 label-edge leakage、background edge touching held-out entities、PPI hub dominance、GO term degree broadcast、relation-type imbalance、metapath shortcut risk 或 high-degree derived-view explosion。这些检查服务于当前 task / policy，而不是断言某个 edge type 在所有实验中永远扮演同一个角色。

#### **Optional downstream diagnostics targets**

Diagnostics 不应对每个中间数据处理阶段做对称命名。RelationRecord / Entity 编译过程主要由 `AuditFact` 解释；PhysicalGraph 之前不应为了“看起来完整”引入大量 `...Diagnostics` target。

未来更合理的 diagnostics 分层是从已经确定的图产物或训练产物开始，按 target 和 pack 选择性启用：

- `PhysicalGraphDiagnostics`：核心图结构诊断，解释 finalized physical graph 的节点 / 边规模、edge type 分布、degree、hub、isolated nodes、component、score 分布和 source contribution。这里通常是轻量、事实层结构观察。
- `AugmentedGraphDiagnostics`：这是对 FrozenResearchGraph 中 augmented-visible branch 的可选诊断名称，
  不暗示独立 Augmentation Pipeline。当 PPI、GO、similarity、pathway 或 metapath-derived edges 显著
  改变图结构时，检查增强资源是否造成 edge explosion、hub broadcast、source dominance 或
  component 异常连通。
- `TaskGraphDiagnostics` / fold-view diagnostics：任务感知诊断，观察 split、fold、label visibility、background visibility、cold-start / leakage policy、message passing graph health 和 shortcut 风险。这一层最接近实验协议和模型可见图。
- `SamplingDiagnostics`：可选训练样本产物诊断。Negative sampling 本身仍是 component / step，并通过 `AuditFact` 记录样本来源、accept / reject reason、evidence 和 policy；采样完成后的 diagnostics 只观察正负样本分布、conflict、false-negative risk、degree / entity coverage 和 source balance。
- `ContextGraphDiagnostics` / `SubgraphArtifactDiagnostics`：可选模型上下文产物诊断。它观察 sampled subgraph、pair context graph、retrieved context 或 exporter-specific model graph 的 size budget、relation budget、anchor connectivity、hub dominance 和 visibility 合规性。

相应地，动作术语也应与 diagnostics 分开：

```text
visibility blocking:
  协议、split、leakage 或 cold-start 下的可见性控制

structural conditioning:
  在可见图上为消息传播健康度做的结构调整

sample acceptance / resampling:
  对正负样本生成结果做门禁和重采样

context budgeting:
  对模型子图或检索上下文的节点、边、关系和 hub 预算做约束
```

这些动作可以由 component / policy / sampler 执行并产出 audit facts；Diagnostics 只读观察动作之后
的 artifact 并最终停在 evidence、warning 和 report。尤其是 negative sampling 和 model subgraph
阶段，不应通过事后隐式 prune 修补不健康对象。若框架需要按 metric evidence 自动 reject、resample
或 fail，应由 owning Component 显式消费 MetricComputation 并按 recipe / policy 推进主干；这段
控制闭环不是最终 Diagnostics，也不替研究者作出未声明的科研判断。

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
- `docs/decision_map.md`
- `docs/current_week_plan.md`
- `docs/adr/011-strict-type-system-and-node-ontology.md`
- `docs/adr/013-audit-ownership-and-step-overview-projection.md`
- `docs/adr/014-protocol-aware-fold-view-and-leakage-audit.md`
- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/016-policy-computation-and-auditable-action-ownership.md`
- `docs/adr/018-research-subgraph-candidates-and-freeze.md`
- `docs/adr/019-unified-semantic-view-and-action-boundary.md`
