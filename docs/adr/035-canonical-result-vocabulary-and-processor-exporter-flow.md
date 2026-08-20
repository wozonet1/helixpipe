### **ADR-035: 确立规范结果词汇与 Processor–Exporter 端到端信息流**

**状态：** 已接受（Accepted；由 ADR-036 补充 contract satisfaction 与 projection 边界）

**决策形成日期：** 2026-08-20

**正式记录日期：** 2026-08-20

**后续补充：** ADR-036 将本文延后的 binding 细化为 Provided / Required Contract 满足检查与
封闭的机械 Projection；本文的端到端信息流、单一规范词汇和 exporter 禁止事项保持不变。

**编号协调：** ADR-033 与 ADR-034 已由并行的 connectivity-metric vertical-slice checkpoint
保留；本文按全局正式记录顺序使用 ADR-035，避免 worktree 合并时产生编号冲突。

**Awareness basis：**

- Semantic authority:
  - author-aware 主导 Processor / Exporter 作者如何引用、声明、注册、规范化和验证公共输入输出；
  - biology-aware 主导外部 source record 怎样在声明的 ontology、mapping 与 policy 下成为 canonical
    facts；
  - experiment-aware 主导 committed model-visible inputs、任务角色与 exporter contract 不被导出
    过程暗中改变；
  - computation-aware 主导规范结果怎样绑定 producer、依赖、结果坐标与重放身份。
- Supporting: graph-aware 主导 committed graph 与 task projection 的形式总体，Exporter 只能忠实
  消费其已经确定的 model-visible graph world。
- Recorded as: decision-time reasoning；本文讨论跨生命周期的信息流，各 awareness 仍只主导自己的
  原生问题。

**修订关系：**

- 补充 ADR-017 的 core waist 与 Processor / Exporter extension contract：HelixPipe 整体是受控
  semantic core，Processor 与 Exporter 分别是进入和离开该 core 的 author-aware 边界。
- 补充 ADR-026 的一族有类型公共语言：Processor mapping 与 Exporter requirement 使用同一套
  HelixPipe 权威规范语义，不建立 exporter-local canonical schema。
- 保留 ADR-023 的 exporter 边界：导出只消费 committed graph、命名任务集合与 diagnostics
  evidence，不重新决定 scope、split、negative sampling、LayerMode、masking 或 leakage policy。
- 不固定 Result、source mapping、binding、registry、ontology resolution 或 expression interface 的
  具体 API；这些仍由各自的后续 owner 设计。

#### **背景 (Context)**

Baseline 快速交付最初以 `reader -> assembler / validator -> concrete exporter` 理解导出边界。
随着多个外部模型需要不同格式，一个更广的设想曾把这套结构抽成独立通用 converter：每个外部
producer 提供 reader，每个模型提供 writer，中间 core 依据标准术语和 fingerprint 检查信息是否
足以转换。

该方向暴露了根问题。独立 converter 无法控制 reader 与 writer 的外部语义，也没有足够科研上下文
判断两个声明是否真正等价。Core 若保持机械，就没有能力证明语义正确；若尝试自动判断危险转换，
又会取得它并不拥有的科学解释权。大量真实工作仍留在不受控的 adapters，规范能否成立反而依赖
外部生态采用。

但这次反例同时揭示了 HelixPipe 内部此前未充分显式化的能力。HelixPipe 已经长期拥有 canonical
identity、ontology、事实编译、GraphView、scope、fold、negative sampling、committed model-input
graph、diagnostics、Computation identity 与 provenance。它不需要在 export 处重新发明公共交换
领域；整个 HelixPipe 本身就是有语义主导权的 core：Processor 把外部变化带入，内部 Pipelines
形成权威结果，Exporter 再把结果投影给外部模型。

因此需要固定的不是另一个 converter schema，而是 Processor、内部 producer 与 Exporter 作者怎样
共同引用 HelixPipe 已拥有的规范语义，以及当前物理 artifact reader 在长期架构中的位置。

#### **决策 (Decision)**

##### **1. 采用系统级 Reader–Core–Writer 信息流**

HelixPipe 的长期信息流是：

```text
external sources
  -> Processor / source-facing reader
  -> HelixPipe canonical Components and Pipelines
  -> committed canonical results
  -> Exporter / model-facing writer
  -> external baseline
```

Processor 将来源特定字段、身份与记录映射为 HelixPipe canonical facts。内部 Components / Pipelines
继续以权威 ontology、Definition、Policy、typed result 与 producer ancestry 形成后续数据世界和实验
结果。Exporter 声明自己需要哪些规范结果，再把满足要求的 committed results 投影为模型原生表示。

Processor 与 Exporter 是相反方向的 author-aware 边界，不是两套独立语义系统。二者之间的 core
不是新建的 converter object，而是 HelixPipe 已有的完整语义编译生命周期。

##### **2. 规范结果词汇是已有语义的公共引用面，不是新的中间领域**

HelixPipe 为扩展作者提供可引用、可发现、可验证的规范结果词汇。它回答：

- 一个 canonical concept 的准确含义和原生类型是什么；
- 哪类 producer 有权产生它；
- 当前 bound results 是否提供它；
- Processor mapping 怎样把外部声明映射到它；
- Exporter requirement 怎样声明需要它；
- 缺失、类型不符或契约不相容时怎样报告结构化错误。

这不是一张万能表、平面字符串字段目录或 `dict[str, Any]`。EntitySet、RelationSet、GraphView、
Partition、Mapping、Feature artifact、fold identity 与其他结果继续保留自己的原生类型、awareness
主导权和 producer responsibility。规范结果词汇只让作者引用已有权威语义，不复制或重定义它们。

##### **3. Ontology Registry 锚定领域术语，结果模板补充生命周期角色**

涉及 entity、relation、endpoint 与领域属性的规范术语必须由 Ontology Registry 锚定。Registry
决定合法主体类型、关系类型、端点组合、属性归属和值域约束；Processor 和 Exporter 不各自发明
另一种 `Protein`、`Drug` 或 interaction 含义。

Experiment / Computation owned contracts 再补充 ontology 无法单独决定的角色，例如 fold、train /
test、positive / sampled-negative、committed scope、producer identity 与 result coordinate。未来可以
由 `ontology + framework-owned typed template` 确定性生成一部分规范结果术语与 requirement；具体
模板、registry API、resolution、命名和代码生成机制本次不固定。

Ontology 不是所有结果的唯一 owner。它回答主体与关系是什么；Experiment 与 Computation 分别
回答这些结果在实验中承担什么角色、由什么完整条件产生。

##### **4. Exporter 作者依赖规范语义，不依赖内部物理布局**

Exporter 扩展作者必须理解自己声明消费的那部分 HelixPipe 规范语义。这是 author-aware 扩展契约
的一部分，也是框架能够机械验证 writer requirement 的前提。作者不需要理解全部内部 schema、
Component DAG、存储表、文件目录或 producer 实现。

Writer 声明的是所需 canonical results 及其模型侧表示要求。框架负责把 requirement 绑定到当前
producer results、检查类型和必要契约，并提供可检查的规范化结果。Writer 只执行目标格式投影；
它不能因为目标模型方便而重新解释字段或补写科研前提。

##### **5. 导出只允许可由输入确定的语义和机械派生表示**

导出的信息流遵守：

```text
每一项 model-visible 科研语义事实
  -> 必须能从声明的 committed input results 确定性导出
```

输出不必保留输入的全部信息。重命名、排序、精确 dtype 规范化、可逆 dense local ID、邻接矩阵
物化、文件分片和布局变化可以产生新的物理结构，但不能产生新的科研事实。显式、可逆的映射与
必要 manifest / provenance 必须随产物保存。

重新切 fold、采样负样本、按阈值重定义 label、选择 LayerMode、删除模型图成员或改变 committed
scope 都不是格式投影。若 writer requirement 需要这些变化，binding / preflight 必须失败，并要求
上游正式 Policy、Component 或 model-specific committed scope 产生新的权威结果。

##### **6. 长期 Exporter 不拥有独立 reader 或版本化中间 schema**

稳定架构中，Exporter 从 bound committed results 消费规范语义，不先通过 exporter-local reader
重新解释 CSV、NPY、Parquet、ResultBundle 或其他存储布局。结果访问、binding 与 materialization
可以有机械 adapter，但它们不形成第二套 canonical schema。

当前快速交付仍可保留读取历史 artifact 目录的兼容层。该层是 **legacy result materialization
adapter**：它只恢复当前 HelixPipe 已承诺的结果，遇到歧义或缺失即失败；未来正式 Result access
成立后应被替换或消失。它不是所有具体 Exporter 的长期公共入口。

本决定不建立整体 `ExportSchemaV1 -> ExportSchemaV2` 演进线。既有规范术语的含义不能静默改变；
新增能力使用新增的规范概念、producer 或明确 supersession。模型 / 版本 preset 可以选择一组已有
requirements 和目标物理布局，但不能作为语义迁移层掩盖字段含义变化。最终兼容与废弃机制延后。

##### **7. 共享限于公共 authoring discipline 与机械 capability**

Processor 和 Exporter 可以共享类型检查、registry discovery、mapping 规范化、版本检查、结构化
错误、ID 编码和 dtype 转换等机械能力。它们不共享一个方向无关的业务转换 Component：Processor
建立或拒绝 canonical facts，并拥有来源侧 Audit 责任；Exporter 忠实物化既有实验结果，默认不
author 数据命运 `AuditFact`。

这保留 ADR-016 的 action ownership：只有无语义机械 capability 可以跨 action 复用；完整 action
仍连同 policy、execution 与 audit responsibility 归属于自己的语义 owner。

#### **不变量 (Invariants)**

1. Processor、内部 Pipelines 与 Exporter 共同引用 HelixPipe 权威规范语义，不建立 exporter-local
   canonical vocabulary。
2. 每个规范概念只有一个语义 owner 与 producer responsibility；SSOT 不要求一张万能物理表。
3. 领域 entity、relation 与属性术语由 Ontology Registry 锚定；实验角色和 producer identity 由
   各自 Experiment / Computation contract 补足。
4. Exporter requirement 绑定 committed results，不绑定存储路径或历史 artifact layout。
5. 输出中的科研事实必须能从输入确定性导出；改变实验世界的操作必须由上游正式 action 产生。
6. Legacy artifact reader 是过渡 materialization adapter，不是长期 Exporter contract。
7. Preset 可以选择已有 requirements 与布局，不能替代语义定义或隐藏语义变化。

#### **拒绝的替代方案 (Rejected Alternatives)**

- **建立独立通用 converter 仓库：** 外部 reader / writer 没有共同语义权威，core 无法凭局部声明
  判断科研等价；宽化只会积累外部格式苦活。
- **在 Exporter 内建立第二套 reader -> intermediate schema -> writer：** 会复制 HelixPipe 已有
  canonical semantics，并让物理 artifact layout 反向定义长期接口。
- **用 fingerprint 或同名字段证明语义相同：** 标识只能证明声明相同，不能证明来源 mapping、
  experiment role 或 hidden preprocessing 正确。
- **建立脱离 Ontology Registry 的平面字段目录：** entity、relation、endpoint 和属性含义会与
  canonical ontology 漂移，并形成第二个事实来源。
- **让 Exporter 直接消费 Processor 原始输出：** 会绕过内部事实编译、scope、fold、negative
  sampling、diagnostics 与 committed model-input graph。
- **用全局 ExportSchema 版本或 preset 吞并语义变化：** 会让同名字段在不同版本下拥有不同科研
  含义，破坏 SSOT 和可检查的 Computation / provenance。

#### **后果 (Consequences)**

- NASNet 与后续 writers 可以围绕同一 HelixPipe 规范结果词汇声明 requirements，同时保留各自原生
  文件与模型约束。
- 当前 artifact reader 可以服务快速纵向切片，但其代码和测试必须显式限制在 legacy recovery，
  不能成长为 exporter-local 语义 owner。
- 正式 Result access、Ontology Registry、typed result 与 author-aware binding 将来可以共同生成或
  验证 writer requirements，不需要重新迁移一套 ExportSchema。
- 扩展作者需要学习所消费规范术语的真实含义；框架应提供 discovery、说明、类型与结构化错误，
  而不是用隐式转换隐藏这种责任。

#### **明确延后 (Deferred)**

- `Canonical Result Vocabulary`、`Requirement`、`Binder` 等最终公共名称；
- 规范术语、typed keys、producer output、result coordinate 与物理 materialization 的具体 schema；
- Ontology Registry 与 framework template 的生成、resolution、缓存和代码接口；
- Processor mapping 和 Exporter requirement 的 Python、YAML、DSL 或 registry surface；
- 字段新增、废弃、supersession、兼容检查与 preset 的最终版本机制；
- legacy reader 何时由正式 PipelineResult / ResultBundle access 完全替换；
- 具体 NASNet、DrugBAN、MolTrans、DeepDTA writer 的字段与文件布局。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本决定：

- DTI 或更广科研生态形成被多个独立 producer 与 model framework 共同采用、能够承担语义权威的
  外部交换标准；
- HelixPipe 的内部结果无法通过同一套权威术语被 Processor、Pipelines 与 Exporters 引用，必须建立
  具有独立语义 owner 的第二个领域；
- 真实 writer 必须执行无法上移、又会改变实验总体或标签语义的模型适配 action；
- Ontology Registry 与 Experiment / Computation contracts 无法共同唯一确定扩展作者需要引用的
  规范结果语义。

#### **总结 (Summary)**

HelixPipe 整体承担受控 semantic core：Processor 把外部来源映射为 canonical facts，内部 Pipelines
形成权威、可追溯的 committed results，Exporter 作者再以同一套规范结果词汇声明需求并投影为
模型原生格式。规范词汇由 Ontology Registry 与各 awareness 的结果契约共同锚定，不形成新的万能
schema。当前 artifact reader 只是 legacy materialization adapter；长期 Exporter 绑定规范结果而非
物理目录。导出可以改变表示，不能创造或改变科研事实。
