### **ADR-026: 确立 Author-aware 公共语言与受控扩展边界**

**状态：** 已接受；由 ADR-029 补充（Accepted; amended by ADR-029）

**后续补充：** 本文的公共小型语言、注册发现、唯一规范化语义与 preset 不创建第二套依赖系统的
根决定保持有效。[ADR-029](029-metric-pack-and-domain-scoped-computation-composition.md) 进一步确认
DiagnosticPack 使用统一 Computation DAG 形成公共根 checkpoint；正文中的 Metric pack /
MetricDefinition 例子保留当时表述，不作为当前 Pack ontology。

**日期：** 2026-07-19

**Awareness basis：**

- Semantic authority: author-aware
- Supporting: computation-aware；biology-aware、graph-aware 与 experiment-aware 分别约束其
  原生语义进入公共语言后的合法含义
- Recorded as: decision-time reasoning

#### **背景 (Context)**

HelixPipe 不只面对一组固定数据、算法和实验配置。真实用户会持续带来新的数据源、处理方法、
实验规则、Metric、输出格式和执行后端。如果每一种变化都要求用户理解内部 Component、Pipeline、
Computation DAG 或存储机制，再修改框架核心，HelixPipe 即使内部模块化良好，也没有真正吸收
用户拥有的外部变化。

这与一般工程实践有相同技术手段，却不是同一个架构问题。内部拆分、dataclass、registry 和
关注点分离可以只是为了降低核心维护者的心智负担；只有当稳定公共边界用来接收用户的数据、
方法和意图时，它们才直接服务 Author-aware。

此前 ADR-025 已经确认，这一现实压力不属于 Experiment-aware 的动机包含树：一个使用固定数据、
固定算法和默认配置的一次性实验，即使缺少良好扩展接口，也仍可能满足既定实验契约。因此需要
单独确定 Author-aware 的现实动机、语义主导权和公共语言边界。

讨论还暴露了两个容易混淆的设计方向：

1. 把所有用户配置、公式和扩展统一为一个万能 DSL，会抹平 Biology、Graph、Experiment 和
   Computation 已经建立的语义边界；
2. 让 preset 直接连接 producer、调整内部引用关系或创建 Computation DAG，会把便利配置提升为
   第二套编排与身份系统。

#### **决策 (Decision)**

##### **1. Author-aware 来自开放现实与框架边界接触的压力**

**现实动机：** 用户需要把框架核心预先不知道的数据源、方法、规则和输出接入 HelixPipe，而不
应被迫成为核心实现维护者。

**原生问题：**

> 当用户带来新的数据、规则或能力时，最少需要表达什么；框架能够唯一推导什么；这个扩展怎样
> 在不理解或修改核心内部的情况下成为一等公民？

**语义主导权：** Author-aware 主导 HelixPipe 对外提供的编写与扩展契约：哪些变化属于受支持
语言，用户必须声明什么，框架承诺怎样解释、验证、规范化和报告错误。它不取得 Biology、
Graph、Experiment 或 Computation 原生问题的科学解释权。

判断一项设计是否属于 Author-aware，不看它是否使用 registry、dataclass 或模块化，而看它是否
吸收了 **源于框架外部、由用户拥有的变化**。只服务内部维护的同类技术仍属于一般工程实践。

##### **2. Experiment author 与 extension author 是同一 concern 的两种深度**

- **Experiment author / 实验编写者：** 组合已有 Processor、Definition、Policy、
  MetricFormula、Metric pack 和 preset，声明一项具体实验；
- **Extension author / 扩展编写者：** 在有类型契约下注册新的 Processor、provider、
  Capability、operator、backend 或 exporter，扩展语言可用词汇。

二者不是两套 awareness。扩展编写者仍在使用 HelixPipe 的公共语言，只是新增原语而不是只组合
已有原语。每一层都只应暴露完成该层任务所需的最小接口。

##### **3. HelixPipe 提供一族小型公共语言，而不是一个万能 DSL**

公共语言不要求使用文本语法；dataclass、config、builder、小型 DSL 和注册接口都可以成为表面
写法。不同 concern 保留各自有类型语言，例如：

- source / Processor 声明；
- GraphView 查询声明；
- MetricFormula；
- Experiment Policy；
- AuditQuery / projection；
- 扩展注册契约。

这些语言不共享一个无类型万能 AST，也不互相解释对方的原生语义。它们共享的是编译纪律：

- 确定性规范化；
- 类型检查与注册发现；
- 明确的版本和行为条件；
- 可理解的结构化错误；
- 可检查的规范化 Definition / Action；
- 统一绑定到 Computation dependency DAG 与重放模型。

跨语言组合通过固定的有类型 Definition / Action 和框架生成的依赖发生，不由用户或 preset 手工
连接内部 producer references。

##### **4. 公共语言保证唯一语义推导，不保证唯一机械执行**

在 HelixPipe 明确提供的公共接口内，框架保证：

- 声明含义明确、可组合并能被检查；
- 同一完整声明规范化为唯一语义；
- 表达能力足以覆盖该接口明确承诺的变化范围；
- 错误能够指出未满足的契约；
- 规范化结果可以被用户检查并进入 Computation binding。

“唯一推导”指唯一的规范化语义，不要求唯一的执行计划。两个满足已声明结果等价契约的 backend
可以采用不同机械算法。框架没有明确提供接口的行为不属于兼容性或自动推导承诺；其中既可能
超出框架能力，也可能依赖用户尚未表达的科研意图。

##### **5. 自动推导只计算声明的后果，不补写科学前提**

Author-aware 的自动化边界是：

```text
用户在受支持语言内声明前提
  -> 框架确定性推导类型、依赖、规范化语义和可机械计算的后果

存在多个合理科研选择
  -> 用户声明，或显式采用可命名、可检查、可覆盖的 Policy / preset
```

因此：

- 唯一确定的机械闭包可以自动产生；
- 多种合理惯例只能由显式、可命名、可版本化、可检查和可覆盖的 Policy / preset 提供；
- 依赖研究目的的 population、Metric 适用性、科学解释和最终选择仍由用户负责。

Default 和 preset 是显式 Policy 的便利入口，不是框架“推断出的科学真相”。

##### **6. 渐进式显露提供一条语义一致的学习路径**

用户不应从内部 Computation DAG 开始学习 HelixPipe。公共语言按需要逐层显露：

1. 采用 reference workflow / preset；
2. 覆盖局部参数；
3. 组合已有 Definition、Formula 和 Policy；
4. 注册新的原语。

四层最终都规范化为同一套 Definition / Action 和 Computation 语义，不建立一个语义较弱的
“简单模式”。框架应追求 **最短但诚实的表达**：隐藏机械复杂度，不隐藏无法消除的科研选择。
Preset 展开、规范化结果、可用 registry 条目和验证错误必须可检查；示例、模板和教程属于重要
接入材料，但不因此成为新的科研有效性不变量。

##### **7. Preset 只填写既有配置自由度，不拥有依赖图**

在 Component、Pipeline、Definition、Metric 和 Projection 的结构已经声明后，preset 主要展开
为标量、枚举、布尔值、阈值、seed、命名 Policy、命名 Definition 集合或 Metric pack 选择。

Preset 不得：

- 保存或选择具体 producer ComputationID；
- 调整 Component / Pipeline / Metric 的内部引用关系；
- 创建或编排 Computation dependency DAG；
- 以便利名称代替规范化语义成为逻辑依赖。

例如 Metric pack 可以在已经声明的 diagnostics 扩展槽中展开为一组已注册 MetricDefinitions；
框架随后绑定当前 GraphView producers、匿名集合 producers，并生成 MetricComputations 与适用
Hub。Pack 不认识这些 producer IDs，也不创建依赖边。若未来需要改变结构和依赖，应定义新的
正式 Definition 或 composition object，而不是增强 preset 权力。

Computation identity 继续只由既有最小相关依赖决定：

```text
Data + Action / Policy + thin Context / Hub + behavior-affecting conditions
```

Preset 展开后的阈值、Policy、seed 或 MetricDefinition 按其原生位置进入身份；preset 名称、
版本、文件路径和 AI 辅助来源本身不进入 ComputationID。不同 preset 或手写声明若规范化语义相同，
应产生同一个逻辑 Computation。Preset 元数据可以作为 authoring provenance 保存，但“被记录”
不等于“被依赖”；只有成为逻辑依赖的语义才必须进入可重放身份。

一次性 summary / projection 没有下游复现依赖时不要求物化记录；若未来需要保存和依赖该产物，
应记录展开后的 Projection Definition 与实际 inputs，而不是让 preset 名称替代其语义。

##### **8. MCP 与 AI 可以成为未来适配层，但不是语义主导者**

有类型 Definition、可查询 registry、可展开 preset、Computation identity、Audit 与 diagnostics
使 HelixPipe 适合在未来提供 MCP 适配。AI 可以读取机器可读契约、解释可调参数、根据用户自然
语言起草声明并调用验证；HelixPipe 仍负责规范化与检查，用户审核实际语义差异。

MCP 和自然语言只是公共语言之上的适配或表面语法，不是新的语义核心。AI 若只帮助编写配置，
Computation identity 只依赖最终规范化 Definition；AI 的模型、prompt 和对话历史不进入身份。
只有当 AI 在运行时实际生成关系、选择 scope、映射实体或以其他方式参与 Action 时，其模型、
prompt、版本和行为条件才成为该 Computation 的相关依赖。

#### **不变量 (Invariants)**

1. Author-aware 吸收用户拥有的外部变化，不等同于一般内部可维护性。
2. Author-aware 位于 Experiment 语义动机包含树之外，但横切各类公共声明与扩展边界。
3. 实验编写者和扩展编写者使用同一 concern 的不同深度，不形成两套语义系统。
4. HelixPipe 提供一族 awareness-specific 的有类型小型语言，不建立万能 DSL。
5. 公共语言保证唯一规范化语义，不要求唯一机械执行计划。
6. 框架只自动推导已声明前提的后果，不补写科研意图或科学前提。
7. 渐进学习层级必须规范化为同一套真实语义，不建立隐藏行为不同的简单模式。
8. Preset 只填写已声明的配置自由度，不拥有 producer references 或 Computation DAG。
9. Computation identity 只包含最小相关语义依赖；authoring provenance 不自动成为逻辑依赖。
10. AI / MCP 可以辅助编写和调用，不能替代框架验证或用户的科学判断。

#### **拒绝的路径 (Rejected Alternatives)**

- **只把这一问题称为一般良好工程实践：** 无法说明哪些公共边界必须稳定，也无法区分内部维护
  便利与吸收用户外部变化。
- **建立一个覆盖所有 concern 的万能 DSL：** 会抹平各 awareness 的类型、责任和错误边界，并
  迫使一个语言层理解所有领域语义。
- **为新用户建立语义不同的简单模式：** 会造成教程配置与真实实验之间的隐藏差异；渐进显露
  应减少可见复杂度，不改变规范化语义。
- **让框架自动选择科学前提：** population、Metric 适用性和实验目的不存在唯一机械答案。
- **让 preset 成为 DAG composer：** 会形成第二套内部引用和编排语言，破坏 Definition /
  Computation 的依赖所有权。
- **让 preset 名称直接进入 ComputationID：** 语义相同的手写声明和不同便利入口会被错误拆成
  不同科研身份。
- **让 AI 成为科学语义主导者：** 自然语言生成可以帮助 authoring，不能绕过类型、规范化、
  用户审核和 Computation identity。

#### **决定性反例**

- 一个内部 helper 拆分得很好，却没有任何稳定用户扩展契约；这是可维护性改进，不足以证明
  Author-aware 边界成立。
- 两个 preset 展开为相同完整 Policy；若只因名字不同就产生不同 ComputationID，身份依赖过宽。
- 一个 preset 通过硬编码 producer ID 改接 Metric 上游；它已经在偷偷编排 DAG，不再是配置便利。
- AI 生成配置后由用户审核，最终规范化 Definition 相同；更换 AI 模型不应改变科研身份。
- AI 在运行时选择被保留的 relation；其行为已经影响 Data / Action，模型与 prompt 不能只写入
  可选 authoring provenance。

#### **后果 (Consequences)**

**正面影响：**

- 用户接入目标与内部模块化拥有了可区分、可检查的设计根。
- 不同 concern 可以保留最小、清楚的语言，同时复用统一编译、验证和重放纪律。
- Preset、Metric pack、注册扩展和未来 MCP 适配不会形成第二套依赖或身份系统。
- 新手路径可以显著隐藏机械复杂度，而不牺牲最终实验语义的可检查性。

**负面影响/权衡：**

- 每种公共语言都需要清楚定义自己的表达边界、规范化结果和错误，而不能依赖一个万能配置层。
- 框架必须维护 preset 展开与规范化结果的可检查性，便利入口不能只是运行时隐式分支。
- 某些用户意图无法自动化时，框架必须明确要求声明，不能用猜测换取表面简洁。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- 用户拥有的主要变化无法被一族有类型小型语言表达，必须共享跨 concern 的新原语；
- 同一规范化语义在等价 backend 上无法维持共同 Computation identity；
- 某类 preset 必须直接拥有 producer references 才能表达稳定、可复用且不属于 Definition 的
  用户需求；
- AI / MCP 参与方式产生了无法区分 authoring assistance 与 execution semantics 的新行为边界；
- Author-aware 的现实动机被证明必须由 Experiment-aware 的实验有效性要求直接包含。

#### **修订与关联**

本 ADR 修订 ADR-025 中“Authoring / Integration-aware 留作独立根问题”的暂缓结论，并确认其
当前名称、原生问题、语义主导权和公共语言边界。ADR-025 的 Experiment 语义动机树及四种语义
awareness 关系继续有效。

关联文档：

- `docs/adr/017-programmable-graph-experiment-compiler.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/adr/025-experiment-rooted-semantic-awareness-and-authority.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/design_principles.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
