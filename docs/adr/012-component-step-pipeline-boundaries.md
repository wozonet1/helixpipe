### **ADR-012: 确立 Capability / Component / Step / Pipeline 的抽象边界**

**状态：** 已被 ADR-020、ADR-021 部分取代 (Partially superseded)

**日期：** 2026-07-02

**Awareness basis：**

- Governing: biology-aware
- Supporting: experiment-aware
- Recorded as: decision-time reasoning；awareness 的正式层级于 2026-07-17 补充命名。

**仍然有效：**

- `Capability -> Component -> Step -> Pipeline` 的角色分层；
- Core Object、Capability、Component 和 Exporter 的基本责任边界；
- Step 是局部编排器，Pipeline 负责更完整的流程与产物生命周期。

**已不再有效：**

- Component 必须返回 `AuditComponentSummary`、Step 必须产生 `AuditStepSummary`；
- Step 拥有稳定结果或复现身份；
- Pipeline 以 `AuditTrail` 和普通 run-level 串联定义完整边界。

当前 Step / Pipeline 的 Computation、Hub、Result 与 checkpoint 规则见 ADR-020；当前 Fact / Ledger
审计契约见 ADR-021。以下正文保留 2026-07-02 的原始决定和当时实现背景。

#### **背景 (Context)**

早期 HelixPipe 主要围绕 Processor、IDMapper、InteractionStore 和 main pipeline 演进。随着 entity validation、task graph split 和 audit 接入，`data_processing/services/` 中开始同时出现底层能力、长生命周期对象、业务组件和 pipeline step。

如果不明确这些对象的边界，后续会出现几类责任漂移：

1. 把底层 utility 当成 audit component，导致简单函数承担不必要的审计责任。
2. 把 component 当作普通复用函数，导致它读入、过滤或改写研究对象时没有清晰 audit summary。
3. 把 step 写成上下文无关函数，导致它脱离所属 pipeline / data layer / overview projection。
4. 把 pipeline 写成巨型业务函数，长期承载 component 内部细节。
5. 把 exporter 当成 data compilation component，让导出层重新解释 record 为什么被保留或丢弃。

因此，需要把 `Core Object`、`Capability`、`Component`、`Step` 和 `Pipeline` 作为稳定架构语言记录下来。

#### **决策 (Decision)**

HelixPipe 将采用以下抽象边界：

```text
Capability -> Component -> Step -> Pipeline
        Core Object 被 Component / Step 共享使用或产出
```

这些不是强制继承体系，而是代码放置、审计责任和用户可编程接口的分层原则。

##### **1. Core Object 是长生命周期领域对象**

`Core Object` 指持有状态、身份映射或共享领域上下文的对象。它通常被多个 component 或 step 依赖，也可能是 pipeline 的重要产物。

典型对象包括：

- `IDMapper`
- `InteractionStore`
- `SelectorExecutor`
- `StructureProvider`

Core object 不默认生成 `AuditComponentSummary`。它的职责是提供稳定数据结构、查询能力或共享上下文，而不是代表一次用户可理解的审计责任来源。

##### **2. Capability 是可复用底层能力**

`Capability` 指可复用函数、算法、外部库适配或轻量服务，例如：

- SMILES / protein sequence validation
- molecular property calculation
- UniProt accession format check
- graph context conversion

Capability 可以被多个 component 调用，但默认不直接生成 audit summary。它提供能力，不承担独立审计责任。

##### **3. Component 是 audit responsibility unit**

`Component` 是面向一个审计责任来源的业务处理单元。判断一个对象是否是 component，优先看它是否满足以下条件：

- 处在 record / entity / graph / task compilation 生命周期中。
- 会读入、过滤、改写、归一化、采样、切分或解释一批研究对象。
- 用户需要知道它保留了什么、丢弃了什么、为什么。

典型 component 包括：

- `MoleculeEntityValidator`
- `ProteinEntityValidator`
- `TaskRecordPartitioner`
- `EvaluableLabelSplitter`
- `BackgroundLeakageFilter`

Component 可以调用 capability，消费或产出 core object / DataFrame / 领域数据。所有 component 都应遵守统一 result 契约：返回一个明确的 result 结构体，至少包含 `data` 和 `audit_summary` 两个字段。

其中：

- `data` 保存业务产物，形状由当前 component 自己定义。
- `audit_summary` 必须是 `AuditComponentSummary`。

Component 内部推荐使用靠近业务语义的薄辅助函数生成 summary；辅助函数应优先调用 `diagnostics/audit.py` 中的 `AuditComponentContext`、`AuditCollector` 或相关 helper，而不是在业务逻辑中手写 summary 顶层字段。这样可以保持 component 的业务判断权，同时保护 audit 公共契约。

##### **4. Step 是用户可理解的局部编排动作**

`Step` 表示一个用户可理解的审计问题或编译动作。它编排一个或多个 component，生成业务产物和 `AuditStepSummary`。

Step 的边界应由局部主要关注点（local aspect / audit question）决定，而不是由代码文件、函数长度或临时实现方便性决定。一个 step 可以包含多个 component，只要这些 component 共同回答同一个 aspect；如果连续动作回答的是不同 aspect，就应拆成不同 step。

典型 step 包括：

- `validate_entities`
- `split_records`

Step 的第一性质是编排器，而不是新的事实来源。它可以理解自己编排的 component result，并生成面向用户的 overview projection，但不应重新实现 component 内部逻辑。

例如，实体 ID / 结构验证和 molecule property filtering 是不同 component：前者关注实体是否现实存在、身份和结构是否可信，后者关注实体是否符合当前编译策略的理化性质准入条件。它们可以属于同一个 entity eligibility / `validate_entities` step，因为它们共同回答候选 entity 是否可以进入 physical graph 这一 aspect。

Step 不应被当作无上下文 utility。跨场景复用时，应优先复用 component / capability；如果需要复用一组 step 级编排，应新增或调整 pipeline，而不是让 step 脱离所属 pipeline family、data layer 和 audit 坐标。

##### **5. Pipeline 是 run-level 或 pipeline-family 编排器**

`Pipeline` 串联多个 step，负责 run-level context、artifact lifecycle、`AuditTrail` 追加点和可选 diagnostics 调度。

Pipeline 的边界与 step 同构，也应由 primary concern 切换决定；只是 pipeline 层的 primary concern 通常是 awareness layer / constraint layer 的显性化重心和产物生命周期，例如 record-grounded physical graph compilation、graph-aware augmentation / diagnostics，或 experiment-aware fold view construction。`biology-aware`、`graph-aware` 和 `experiment-aware` 并不是在不同 pipeline 中互斥出现，而是从数据处理开始就潜在存在，并在相应 pipeline family 中成为主导 concern。

Pipeline 可以管理流程顺序和产物传递，但不应长期承载某个 step 内部的 component 细节。若某段 pipeline 逻辑开始需要自己的输入、输出、component summaries 或 overview projection，应优先提升为独立 step。

`physical_graph`、`augmented_graph`、`task_graph`、`feature` 等不再作为通用架构层级里的 `stage` 概念使用。它们应按语境理解为 data layer、artifact layer、diagnostics target 或 pipeline family，不等于唯一固定流程。

同一个 data layer / artifact layer 下可以存在多个 pipeline。不同项目、输入来源或实验协议可以复用底层 component / capability，也可以定义不同 pipeline 来编排同类产物。

##### **6. Exporter 默认不是 data compilation component**

Exporter 是外部接口 / artifact adapter。进入 exporter 前，record、graph、task split、negative sampling、fold identity 和 node mapping 应已经确定。

Exporter 可以记录 export manifest、schema version、file list 或 artifact metadata，但通常不应追加 data-change `AuditComponentSummary`。如果需要解释某条 record 为什么没有进入训练集，应回到 processor、validator、resolver、splitter 或 sampler 的 audit。

#### **后果 (Consequences)**

**正面影响：**

- 组件职责更容易审查：底层能力、核心对象、业务组件、step 和 pipeline 不再互相冒充。
- Audit 边界更稳定：只有真正改变或解释研究对象集合的 component / step 承担 audit 责任。
- 代码复用路径更清晰：跨场景复用优先复用 capability / component，而不是复制 pipeline step。
- Exporter 边界更干净：导出层保持格式适配，不接管实验设计或 record 生命周期解释。

**负面影响/权衡：**

- 新增对象时需要先判断它属于哪一层，短期会增加设计审查成本。
- 部分旧文件名仍保留历史语义，例如 `entity_validator.py`、`filter.py`、`purifiers.py` 作为兼容 re-export；迁移期间需要同时维护新路径和兼容入口。
- 不要求所有 component 继承统一 base class，因此需要通过文档、测试和 result 字段契约维持一致性。

#### **关联文档**

- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/adr/006-refactor-pipeline-to-entity-centric-with-idmapper.md`
- `docs/adr/008-refactor-interaction-managing-with-InteractionStore.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/021-audit-fact-ledger-and-projection-boundary.md`
