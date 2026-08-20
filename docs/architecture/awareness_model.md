# HelixPipe Awareness Model

> 本文件是当前架构的 living document（持续维护的当前文档）。它记录 HelixPipe 如何把现实中的
> 科研要求映射为持续的架构关注意识（awareness），而不是新增 pipeline stage、class hierarchy
> 或运行时 API。Experiment 语义树与 Author-aware 外部根的决定历史分别见
> [`ADR-025`](../adr/025-experiment-rooted-semantic-awareness-and-authority.md) 和
> [`ADR-026`](../adr/026-author-aware-public-language-and-extension-boundary.md)。

## 1. Awareness 从现实动机映射为架构关注

Awareness 不是给既有对象补上的分类标签，也不是“从哪个视角看数据”。它由两个层级组成：

1. **现实动机：** 现实中的实验为什么提出这项要求；
2. **架构关注：** HelixPipe 为持续保护这项要求，应对哪些对象和问题保持显式意识。

因此，重要架构问题应先回答：

1. 当前现实问题为什么需要框架介入？
2. 哪一种 awareness 对该类原生问题拥有语义主导权？
3. 这种 awareness 原生关注什么对象？
4. 用户在这一层合理地想知道或控制什么？
5. 哪一种 evidence、query 或 action 能原生回答？
6. 是否需要显露另一 awareness 的 provenance、Audit 或 drill-down？
7. 这项语义如何绑定为可重放 Computation？

并非每个字段、函数或存储细节都需要单独映射到 awareness；但会改变科研对象、实验可见世界、
解释责任、逻辑依赖或复现边界的设计，必须能从本模型重新推导。

## 2. Experiment-aware 是语义 awareness 的动机根

HelixPipe 面向的现实目标是帮助用户完成可信、可比较、可复现的实验。`experiment-aware` 因而是
语义 awareness 的动机根，biology-aware、graph-aware 和 computation-aware 分别由实验可信性的
不同要求推导：

```text
现实目标：完成可信、可比较、可复现的实验
└── experiment-aware
    ├── 实验必须建立在可追溯的有效事实之上
    │   └── biology-aware
    ├── 图模型的信息环境必须符合实验目的并支持公正比较
    │   └── graph-aware
    └── 相同完整条件必须能够重现同一逻辑计算
        └── computation-aware
```

这里是 **动机包含（motivational containment）**，不是全局控制关系。Experiment-aware 不能为了
实验便利把无效 record 宣布为有效事实，不能允许关系缺失端点，也不能把不同 Policy 产生的
Computation 合并。三个派生 awareness 对自己的原生问题保留独立语义主导权。

真实用户接入新数据、方法、规则和输出的压力来自另一条现实根。它形成横切公共编写与扩展边界的
Author-aware，但不进入 Experiment-aware 的语义动机包含树：

```text
现实压力：让用户拥有的外部变化进入框架
└── author-aware
```

## 3. Experiment 语义树中的四种 awareness

### 3.1 Experiment-aware 主导实验契约

**现实动机：** 框架需要忠实表达实验条件，防止研究总体、角色、比较和评价协议在执行中被
悄悄改变。

**原生对象：** experiment population、scope、split / fold、角色、sampling、leakage policy、
比较坐标、评价条件、model-visible inputs 和 exporter contract。

**原生问题：**

> 当前究竟在进行什么实验；什么信息允许影响什么过程；哪些结果可以相互比较？

**语义主导权：** Experiment-aware 解释已经声明的实验契约，并保证它内部一致、可追溯、被忠实
执行且不会被 exporter 或后端暗中改变。研究者负责选择研究目的、数据充分性、Metric 的科学
适用性和最终结论；HelixPipe 不替用户判断什么实验目的最有价值，也不输出普遍科研 verdict。

这些保证是可信实验的部分必要条件，不是充分条件，而且以用户和扩展作者完整声明并遵守框架
契约为前提。框架能够保护已声明的 population、role、policy、behavior conditions 和比较坐标，
不能从隐藏行为或未表达的科研意图中自动恢复真实实验，也不能因契约合规而保证科学结论成立。

### 3.2 Biology-aware 主导内容敏感的事实成立性

**现实动机：** 可信实验必须建立在能够说明来源、身份和形成过程的事实基底上。

**原生对象：** source record、entity、relation、identity、evidence、provenance、解析与合并
policy，以及形成 PhysicalGraph 的 canonical facts。

**原生问题：**

> 这条具体 record 在声明的来源、ontology 和 policy 下代表什么事实；为什么被保留、拒绝、
> 解析、合并或实质改变？

**语义主导权：** Biology-aware 主导 source ingestion 到 PhysicalGraph finalization 之间的
**事实成立性（factual validity）**。它保护的是 policy-relative factual validity，而不是声称
掌握终极生物学真理。PhysicalGraph 完成后，它不重新裁决正常 research scope、augmentation、
fold 或 task projection；canonical identity、provenance、AuditFact 和 AuditQuery 保留回查路径。

### 3.3 Graph-aware 主导形式化的模型信息环境

**现实动机：** 在 message passing、RGCN、HGT 等图学习范式中，模型能够获得什么信息，不仅
取决于输入内容，还取决于模型可见主体的数量、比例、关系类别、连接方式和传播路径。图不是
中性的记录容器，而是实验为模型构造的信息环境。

**原生对象：** PhysicalGraph 之后的匿名形式图，包括 entity / relation universe、不透明类别
分区、结构与关系层、FrozenResearchGraph、LayerMode、GraphView、ScopeState、augmentation
graph worlds、task projections、Graph Metric 和 diagnostics evidence。

**原生问题：**

> 模型当前看到哪些匿名主体与关系；它们以怎样的数量、比例和结构形成信息传播环境；声明的
> 图操作改变了这个环境的哪些形式条件？

**语义主导权：** Graph-aware 主导图的形式属性和统计总体解释。它可以区分不同主体、关系类别、
方向、成员分区、特征通道的存在与形式形状，但不理解这些类别和内容在现实领域中代表什么。
图公式可以计算数量、比例、连通、路径和传播机会，却不能依据序列、分子结构、数据库身份、
领域名称或具体 canonical identity 选择特殊对象。

MetricFormula 只使用完成当前计算所需的最小形式信息。它声明一个形式 GraphView receiver，并以
不带具体 ontology 角色的 Graph / EntitySet / RelationSet、标量、映射或划分等基础结构组成图根植
表达式；Formula 自身不绑定具体 Data 或 GraphViewComputation，实际 input GraphView 由
MetricComputation application 绑定。

Graph-aware 在这里区分“图算法能够读取什么”与“完整图中哪些主体获得结果”。缩小 operator 可读
entity / relation universe 的类别、来源、关系层、端点角色或阈值条件，先由 GraphScopeDefinition
或其他 graph-valued preparation expression 形成 input View。Formula 可以通过固定 graph-formal
attribute axis 的有类型不透明绑定值推导评价主体或其他非图值数学局部，但不能理解 PPI、DTI 等
具体 ontology 名称，也不能用该值隐藏 graph scope 变化。执行与结果层可以保存 canonical identity
用于成员证据和回查，但公式不能按具体 identity 区别对待对象。完整边界见 ADR-033。

Result leaf 的直接主体和图上下文仍由 graph-aware 解释，但恢复路径由 Graph Anchor 决定：先重放
唯一最近 GraphView，再按已经成立的 evidence condition 选择主体，并用显式 context condition
决定 incident、induced、N-hop 或其他关系上下文。Set / Partition payload 不拥有局部图语义。
完整边界见 ADR-034。

Graph-aware 允许研究者按实验目的自由声明总体、LayerMode、sampling、augmentation、Metric 和
summary；它提供完整、可比较的图证据，不证明某种现实数据分布充分，也不判断哪张图普遍
“更健康”。是否允许依据训练或验证结果选择图、哪些数据可以参与选择、最终测试是否独立，仍由
Experiment-aware 的实验协议主导。

### 3.4 Computation-aware 主导逻辑计算身份与重放

**现实动机：** 可复现要求相同的完整条件确定同一个逻辑计算；任何影响行为的语义条件改变，都
必须被识别为新的计算。

**原生对象：** Definition / Policy、Data producer identity、Action、thin Context /
ComputationHub、行为条件、bound Computation、dependency DAG、Result / materialization、
result coordinate、mapped application 和结果等价契约。

**原生问题：**

> 哪些完整条件共同确定这个逻辑计算；它依赖哪些上游计算；什么时候可以重放、复用或认定
> 结果等价？

**语义主导权：** Computation-aware 主导计算身份、因果依赖和重放：

```text
完整语义条件相同
  -> 同一个逻辑 Computation
  -> 满足同一个结果等价契约

影响行为的语义条件改变
  -> 新的 Computation
```

运行前的类型化实验表达树保留作者完整推导，bound Computation DAG 则只提升足够大、可依赖、
可复用或可恢复的语义节点。Definition / bound Computation / Result 分层、Policy 与机械执行
分离、Parallel / Sequential Hub、Graph Anchor、缓存、checkpoint 和重新物化边界都是进一步
推论。Computation-aware 不判断算法、Policy 或 Metric 的科研适用性，也不把后端局部优化提升为
科研身份。

运行前冻结的 mapped application 可以把 producer MetricComputation 的 typed Partition return
coordinate 作为动态 axis；实际 keys 只改变 Result cardinality 和内部 execution shards，不改变
Pack / Computation topology。逻辑依赖仍指向 producer ComputationID，ResultID 不进入 DAG；静态图值
只有跨越正式 Action 边界时才由编译器自动提升。完整边界见 ADR-034。

Data World Derivation 与 Scope Transition 也是该计算本体论的应用：前者由 data-affecting Action
形成或改变具体数据内容；后者在既有有效 canonical members 中改变可见总体。它们不能因为物理
实现都表现为“看到的数据不同”而被合并。

GraphScopeDefinition、Policy、MetricFormula、Result Algebra 与 RegisteredFormula 同时也是
Author-aware 关注的用户编写对象，但 computation-aware 在这里仅主导规范 Action、producer
bindings、行为条件与表达式 source mapping 如何进入计算身份、依赖和重放；人类可读模板不因此
成为计算依赖。

## 4. Awareness 之间的五种关系

### 4.1 Motivational containment / 动机包含

说明一种 concern 为什么从更根本的现实要求中产生。Experiment-aware 在这个意义上包含
biology-aware、graph-aware 和 computation-aware，但不取得它们原生问题的语义主导权。

### 4.2 Semantic authority / 语义主导权

说明哪种 awareness 对某类原生问题拥有最终语义解释权，并能规定该问题的不变量。语义主导权
针对问题，不排他拥有整个对象，也不能覆盖 sibling awareness 的原生问题。

### 4.3 Supporting / 支持

一种 awareness 可以向另一种提供能力或证据而不取得语义主导权。编译期间调用图算法检查端点，
仍由 biology-aware 主导事实编译；Graph Metric 为 scope-selection Component 提供证据，也不
自行决定是否采用该 scope。

### 4.4 Crosscutting / 横切

一种 concern 可以适用于多个生命周期范围。Computation-aware 从 SourceSnapshot 起横切
compilation、GraphView、Metric、fold 和 export，但只主导身份、依赖和重放，不解释事实、图
结构或实验目的。Author-aware 横切 Processor、Definition、Policy、MetricFormula、preset、
backend 和 exporter，但只主导公共编写与扩展契约，不解释这些对象的领域语义。

### 4.5 Surfacing / 显露

当前 awareness 可以依赖另一 awareness 已经确定的事实，但只在当前问题需要时显露对方的具体
身份、命运和解释。Graph-aware 保持内容无知，不等于来源不可追溯：

```text
当前问题需要另一 awareness 的具体对象身份或命运
  -> 显式提供 provenance / Audit / drill-down

当前问题只需要本层的总体、结构或实验坐标
  -> 保持当前 GraphView / Metric / manifest
  -> 不把隐式候选空间制造成另一套事实层
```

## 5. 生命周期只决定原生对象何时成立

Awareness 不是 pipeline stage。生命周期边界只决定哪类原生对象已经成立，以及当前具体问题由
谁主导：

| 生命周期范围 | 当前原生问题的语义主导权 | 其他 awareness 的作用 |
| --- | --- | --- |
| source records -> PhysicalGraph finalization | biology-aware 主导事实成立性 | Experiment 声明后续实验要求；Computation 绑定编译身份；图算法只能提供机械支持 |
| research graph、candidate、freeze、LayerMode、GraphView、scope | graph-aware 主导形式图信息环境；Experiment 主导选择目的与比较协议 | Biology 保留事实回查；Computation 绑定 graph / query / metric 身份 |
| split / fold、TaskGraph、model-visible inputs | Experiment 主导角色、leakage 与评价协议；Graph 主导投影后的形式图 | Computation 绑定每个 fold 与 producer dependency；Biology 不重新裁决 |
| export | Experiment 主导既定实验契约 | exporter 忠实消费 committed graph、targets 与 diagnostics；Graph 和 Computation 证据保持可查 |

同一个对象可以同时受多个 awareness 约束。例如 bound GraphView 的实验角色由 Experiment-aware
解释，形式总体由 Graph-aware 解释，producer、Definition 和行为条件由 Computation-aware 绑定，
公共声明方式由 Author-aware 约束，其 canonical members 则可以沿 provenance 回到
Biology-aware facts。

出现边界争议时，不问“这个对象只属于哪个 awareness”，而问“当前争议的是它的哪一种性质”。

## 6. Author-aware 主导公共编写与受控扩展边界

**现实动机：** 真实用户会持续带来框架核心预先不知道的数据源、方法、实验规则和输出。框架
需要吸收这些由用户拥有的外部变化，而不能要求用户先理解并修改内部编排、依赖图和存储机制。

**原生对象：** Processor、Definition、Policy、GraphScopeDefinition、MetricFormula、
FormulaDescription、Result Algebra、RegisteredFormula、mapped Formula application、
DiagnosticPack、preset、backend、exporter 等对象的公共声明、注册、规范化、验证、发现和错误契约。

**原生问题：**

> 当用户带来新的数据、规则或能力时，最少需要表达什么；框架能够唯一推导什么；这个扩展怎样
> 在不理解或修改核心内部的情况下成为一等公民？

**语义主导权：** Author-aware 主导 HelixPipe 明确对外提供的编写与扩展语言。它保证受支持
接口具有清楚、有类型、可组合、可验证且唯一规范化的语义；框架没有明确提供的接口不属于保证
范围。唯一规范化语义不要求唯一机械执行计划。

同样的工程技术只有在吸收用户拥有的外部变化时才属于 Author-aware。为了内部维护而使用
dataclass、registry、模块化或关注点分离仍只是一般工程实践。

实验编写者组合已有 GraphScopeDefinition、Formula、Policy、DiagnosticPack 和 preset；扩展编写
者在有类型契约下注册新的 Processor、provider、Capability、operator、Result Algebra operation、
backend 或 exporter 原语。二者是同一 concern 的不同深度，不形成两套语义系统。

Processor 与 Exporter 也不形成两套 canonical vocabulary。Processor 把外部来源映射为 HelixPipe
规范事实；内部 Components / Pipelines 持续产生具有正式 producer、类型与实验角色的规范结果；
Exporter 作者再以同一套规范结果词汇声明 requirements，并投影为模型原生表示。涉及 entity、
relation、endpoint 与领域属性的术语由 Ontology Registry 锚定，实验角色与结果身份由 Experiment /
Computation owned contracts 补足。具体结果 binding、模板生成与 registry API 延后；完整推导见
[`ADR-035`](../adr/035-canonical-result-vocabulary-and-processor-exporter-flow.md)。

Exporter binding 采用同一 author-aware contract language 的三个方向：Reader mapping 形成带证据的
Provided Contract，Writer Required Contract 声明模型需要的规范结果与形式关系，Projection
Contract 声明到目标布局的机械映射。框架只在 `Provided ⊨ Required` 后执行已知的封闭机械操作并
验证输出；这套 contract 不拥有上游科研语义。完整边界见
[`ADR-036`](../adr/036-provided-required-contract-satisfaction-and-closed-export-projection.md)。

HelixPipe 提供一族 concern-specific 的小型语言，而不是万能 DSL。GraphScopeDefinition 负责范围
选择，MetricFormula 负责在不带具体 ontology 角色的图结构上定义算法，Result Algebra 负责标准
value 读取；它们各自保留原生类型和责任，共享确定性规范化、类型检查、注册发现、结构化错误、
类型化表达编译和统一 Computation binding。不同学习层级必须规范化为同一真实语义；框架隐藏
机械复杂度，不隐藏科研选择。

渐进式显露还要求前一层展开后的规范结果能够作为下一层可检查、可继续编辑的起点。用户不应为
获得稍多一点表达能力，就必须丢弃现有声明并跳到内部 DAG、核心实现或另一套不连续语言；这会
形成从 preset 使用到扩展编写的能力悬崖。该要求不强制所有层共享同一种表面语法，也不允许运行中
任意改变已经冻结的语义；具体编辑环境与交互机制留到接口设计阶段。

运行后才知道的 Partition groups 不要求作者编写 wrapper Formula 或显式 promotion。Author-aware
允许用一个静态 mapped application 声明动态 group binder、graph context binding 和被复用的
Formula；computation-aware 再把整个 application 绑定为一个 Metric computation。Factory 仍只处理
运行前可枚举的 allowed-content / 参数空间。

自动推导只产生已声明前提的机械后果，不能补写用户未声明的科研目的、population、Metric
适用性或科学解释。存在多个合理答案时，必须由用户声明，或显式采用可命名、可检查、可覆盖的
Policy / preset。

Preset 只填写固定结构已经声明的配置自由度，不保存 producer ComputationID、不改变内部引用、
不创建 dependency DAG。Computation identity 依赖展开后的最小相关规范化语义；preset 元数据
最多属于 authoring provenance。完整推导、拒绝路径、渐进接入层级及未来 AI / MCP 适配边界见
[`ADR-026`](../adr/026-author-aware-public-language-and-extension-boundary.md)。

## 7. 框架保护的是契约相对的必要条件

Experiment 语义树中的四种 awareness 只保护可信实验的部分必要条件，不共同构成“好实验”的
充分条件。Author-aware 保护这些契约怎样供用户表达与扩展，但也不能把未表达的科研意图变成
框架保证。多数保证都以用户或扩展作者完整声明、明确采用并遵守框架契约为前提：

| Awareness | 用户 / 扩展作者必须声明或明确采用 | HelixPipe 负责保护 | HelixPipe 不负责判断 |
| --- | --- | --- | --- |
| Experiment-aware | 研究总体、角色、split、允许的信息流、比较与评价协议 | 声明内部一致、leakage 约束得到执行、比较坐标和 exporter contract 不被暗改 | 研究目的是否正确、实验设计是否足以支持主张 |
| Biology-aware | 数据源、ontology / mapping、有效性与解析 policy，以及必要领域假设 | 按声明 policy 形成可追溯 canonical facts，保存来源、身份和 record fate evidence | 终极生物学真理、数据源是否充分代表现实 |
| Graph-aware | 预期 graph population、LayerMode、sampling / augmentation policy、MetricFormula 与比较对象 | 忠实形成匿名形式图，保持总体闭合和主体处置完整，提供数量、比例与结构证据 | 哪种图对研究目的最好、某种结构是否证明现实数据充分 |
| Computation-aware | 所有行为相关参数、seed、semantic version、非确定性和 backend 等价条件 | 绑定逻辑身份与依赖，按结果等价契约重放、复用和追溯 | 算法、Policy 或 Metric 是否具有科学适用性 |
| Author-aware | 在受支持公共语言中声明意图、参数或扩展原语，并遵守其契约 | 提供清楚、有类型、可验证、唯一规范化且可检查的表达与错误边界 | 公共接口之外的行为、用户未声明的意图或扩展的科学适用性 |

框架不能从未声明的科研意图、后端隐藏行为或错误的领域假设中自动恢复真实条件。研究问题与成功
标准、现实数据充分性、Metric / 模型 / 分析方法的科学适用性、是否需要额外验证，以及证据解释
与最终结论都属于用户责任。遵守框架契约不等于实验整体科学有效。

## 8. 不采用的解释

- **把四种 awareness 画成没有动机包含关系的同层标签：** 混淆了现实动机与局部语义主导权，
  无法解释为什么 HelixPipe 从一开始就需要事实、图和复现关注。
- **把 Experiment-aware 当成全局控制者：** 动机根不能借实验便利覆盖事实成立性、图形式不变量
  或 Computation identity。
- **把 awareness 当成固定 pipeline stage：** Experiment 和 Computation 横切多个阶段，同一
  TaskGraph 也同时具有实验角色、图形式和计算身份。
- **把 Graph-aware 缩减为图安全检查：** 端点闭合、完整覆盖和可追溯只是派生约束；根动机是图
  决定模型的信息传播环境。
- **让 Graph-aware 理解领域内容：** 会把可复用统计公式绑定到 DTI 名称、具体 identity、序列或
  结构，破坏跨领域迁移和最小信息依赖。
- **把 Computation-aware 解释成缓存或性能优化：** 缓存、lazy execution 和重新物化只是正确
  身份与依赖模型的机械收益。
- **把科研适用性全部交给框架：** 框架提供能力、证据和强不变量，但不能替用户选择研究问题、
  Metric、数据充分性或最终结论。

## 9. 重审条件

只有出现以下证据之一，才重新审查本模型：

- HelixPipe 的主要目标不再是服务可比较、可复现的科研实验；
- 某类原生问题无法由 Experiment、Biology、Graph、Computation、Author 的语义主导权拆解；
- 图学习后端必须读取领域内容才能定义当前所有形式图诊断，而不能由上游显式生产匿名集合或
  形式属性；
- 可复现性无法通过完整条件、依赖 DAG 和结果等价契约表达；
- Author-aware 被证明必须进入 Experiment 语义动机包含树。

具体 Audit、GraphView、Metric、Scope、augmentation 和 fold 变化继续由 owning ADR 保存；本文件
只维护当前 awareness 根模型。
