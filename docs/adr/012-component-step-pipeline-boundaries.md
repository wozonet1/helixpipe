### **ADR-012: 确立 Capability / Component / Step / Pipeline 的抽象边界**

**状态：** 已接受 (Accepted)

**日期：** 2026-07-02

**修订：** 2026-07-17。Step 已收敛为无稳定 ResultBundle 的递归组合编排器；Pipeline 已收敛为
产生自洽 checkpoint 产物的根级组合 Computation，并将 Step nesting 规范化为 Component / Hub
DAG。Computation 与执行后的 Result 明确分层；root run 与 Pipeline 的 AuditLedger 所有权也已区分。

#### **背景 (Context)**

早期 HelixPipe 主要围绕 Processor、IDMapper、InteractionStore 和 main pipeline 演进。随着 entity validation、task graph split 和 audit 接入，`data_processing/services/` 中开始同时出现底层能力、长生命周期对象、业务组件和 pipeline step。

如果不明确这些对象的边界，后续会出现几类责任漂移：

1. 把底层 utility 当成 audit component，导致简单函数承担不必要的审计责任。
2. 把 component 当作普通复用函数，导致它读入、过滤或改写研究对象时没有清晰
   component-authored `AuditFact`。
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

Core object 不默认 author `AuditFact`。它的职责是提供稳定数据结构、查询能力或共享上下文，而不是代表一次用户可理解的审计责任来源。

##### **2. Capability 是可复用底层能力**

`Capability` 指可复用函数、算法、外部库适配或轻量服务，例如：

- SMILES / protein sequence validation
- molecular property calculation
- UniProt accession format check
- graph context conversion

Capability 可以被多个 component 调用，但默认不直接 author `AuditFact`。它提供能力，不承担
独立审计责任。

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

Component 可以调用 capability，消费或产出 core object / DataFrame / 领域数据。每个 Component
都是原子 Computation，并联合产生 data、record-level `AuditFact`、provenance 与必要统计。
执行后的 `ComponentResultBundle` 由 ComponentComputationID 索引，用于缓存、恢复和读取；它
不是后续 Component 的依赖身份。后续依赖只引用上游 producer ComputationID 或
SequentialComputationHubID；`CompilationComposition` 只是已废止的工作名。

##### **4. Step 是可递归嵌套的局部编排器**

`Step` 表示一个用户可理解的局部审计问题或编译关注点。它可以递归组织 Components 或其他
Steps，但不拥有稳定 ResultBundle、checkpoint 或跨 run 复现身份。实现中的 step 返回值只是
本轮编排所需的临时业务值、facts、warnings 或 overview metadata。

Step 的边界应由局部主要关注点（local aspect / audit question）决定，而不是由代码文件、函数长度或临时实现方便性决定。一个 step 可以包含多个 component，只要这些 component 共同回答同一个 aspect；如果连续动作回答的是不同 aspect，就应拆成不同 step。

典型 step 包括：

- `validate_entities`
- `split_records`

Step 的第一性质是编排器，而不是新的事实来源。最内层同一 Step 直接拥有的 Components 应为
无相互依赖的组合关系；若一个 Component 必须消费另一个 Component 的结果，应合并为一个完整
动作，或拆成具有单向依赖的前后 Steps。Step 之间可以形成可分支、可合并但无循环的 DAG。

例如，实体 ID / 结构验证和 molecule property filtering 是不同 component：前者关注实体是否现实存在、身份和结构是否可信，后者关注实体是否符合当前编译策略的理化性质准入条件。它们可以属于同一个 entity eligibility / `validate_entities` step，因为它们共同回答候选 entity 是否可以进入 physical graph 这一 aspect。

Step 不应被当作无上下文 utility。跨场景复用时，应优先复用 component / capability；需要组合
一组 Steps 时可以再包一层 Step。纯 Step 重命名、重新嵌套或不改变真实依赖的分组调整，不应
改变 Component / Pipeline ComputationID。

##### **5. Pipeline 是完整产物的根级 Computation**

`Pipeline` 组织 Step DAG，并负责 artifact lifecycle、本 Pipeline 的 fact append points / audit
segment 和可选 diagnostics 调度。共享 run-level `AuditLedger` 由 root run orchestrator 创建和拥有；
standalone Pipeline 没有收到外部 ledger 时可以创建 local ledger。Pipeline 是根级组合 Computation，其成立条件是产生一个语义自洽、可被下游
独立消费且具有完整逻辑 checkpoint 的产物。

PipelineDefinition 会把任意 Step 嵌套规范化为 Component / ComputationHub DAG。并行 hub 以稳定
key 组合互不依赖且合并兼容的 Components；时序 hub 记录有因果先后的主干推进。Step 名称、嵌套
和展示顺序不进入身份，Component 也不反向引用所属 Pipeline。PipelineComputation 已由完整内部
DAG 确定，不再重复加入一个所谓 final semantic composition 作为身份输入。

Primary concern 切换可以提示新的 Pipeline 边界，但只有下游不再需要理解内部 Step / Component
context、可以直接依赖该完整产物时，Pipeline 边界才真正成立。下一个 Pipeline 只引用上一个
PipelineComputationID；内部 ancestry、Audit、policy 和 SourceSnapshot 仍由可查询的
ComputationRecord 保存。

PipelineResultBundle 由 PipelineComputationID 索引，负责 checkpoint bindings、完整性检查和
用户可读结果面，不成为下游依赖节点。完整逻辑 checkpoint 可以由 base、scope、delta 与 manifest
共同恢复，不要求物理复制全量数据。

一个 Pipeline 只有一个主要的自洽语义 artifact；Audit、provenance、manifest、
diagnostics-ready read surfaces 和 storage handles 是 PipelineResult 的不同读取面，不是平行的
下游依赖输出，也不反向保存后置 Diagnostics Computation。当前图实验允许
PhysicalGraph、FrozenResearchGraph 和每个 FoldTaskGraph 各自形成 Pipeline；同一个 per-fold
PipelineDefinition 可以按 fold_key 实例化多次。

`physical_graph`、`augmented_graph`、`task_graph`、`feature` 等不再作为通用架构层级里的 `stage` 概念使用。它们应按语境理解为 data layer、artifact layer、diagnostics target 或 pipeline family，不等于唯一固定流程。

同一个 data layer / artifact layer 下可以存在多个 pipeline。不同项目、输入来源或实验协议可以复用底层 component / capability，也可以定义不同 pipeline 来编排同类产物。

##### **6. Exporter 默认不是 data compilation component**

Exporter 是外部接口 / artifact adapter。进入 exporter 前，record、graph、task split、negative sampling、fold identity 和 node mapping 应已经确定。

Exporter 可以记录 export manifest、schema version、file list 或 artifact metadata，但通常不应追加
data-change `AuditFact`。如果需要解释某条 record 为什么没有进入训练集，应回到 processor、
validator、resolver 或其他 owning compilation Component 的 audit。

#### **后果 (Consequences)**

**正面影响：**

- 组件职责更容易审查：底层能力、核心对象、业务组件、step 和 pipeline 不再互相冒充。
- Audit 边界更稳定：只有真正改变或解释研究对象集合的 Component 承担 fact authoring 责任，
  Step 只负责组合编排。
- 代码复用路径更清晰：跨场景复用优先复用 capability / component，而不是复制 pipeline step。
- Exporter 边界更干净：导出层保持格式适配，不接管实验设计或 record 生命周期解释。

**负面影响/权衡：**

- 新增对象时需要先判断它属于哪一层，短期会增加设计审查成本。
- 第一阶段已经移除 `entity_validator.py`、`id_validation_service.py`、
  `purifiers.py` 等旧兼容入口；后续调用方需要直接使用 `components/` 与
  `capabilities/` 路径。
- 不要求所有 component 继承统一 base class，因此需要通过文档、测试和 Computation / Result
  契约维持一致性。

#### **关联文档**

- `docs/glossary.md`
- `docs/project_structure.md`
- `docs/adr/006-refactor-pipeline-to-entity-centric-with-idmapper.md`
- `docs/adr/008-refactor-interaction-managing-with-InteractionStore.md`
