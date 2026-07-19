### **ADR-025: 确立 Experiment 动机根与 Awareness 语义主导权**

**状态：** 已接受；由 ADR-026 补充 (Accepted; amended by ADR-026)

**日期：** 2026-07-19

**后续补充：** 本 ADR 关于 Experiment 语义动机树及四种语义 awareness 的决定继续有效。
此前暂缓的 Authoring / Integration-aware 根问题现由
[`ADR-026`](026-author-aware-public-language-and-extension-boundary.md) 定义为 Author-aware。

**Awareness basis：**

- Semantic authority: cross-awareness root model；experiment-aware 只对根实验目的拥有主导权，
  三种派生 awareness 保留各自原生问题的主导权
- Participating: experiment-aware、biology-aware、graph-aware、computation-aware
- Recorded as: decision-time reasoning

#### **背景 (Context)**

HelixPipe 已经使用 biology-aware、experiment-aware、graph-aware 和 computation-aware 推导
Audit、GraphView、Metric、Scope、Computation identity 与 exporter 边界。但旧模型混合了三个
不同问题：

1. 为什么框架需要某种 awareness；
2. 哪种 awareness 对某类原生问题拥有最终解释权；
3. 某种 concern 在生命周期的哪个位置首次获得原生对象。

这种混合产生了两个错误倾向。

第一，biology-aware 与 experiment-aware 被表述为“没有包含关系的同层 awareness”。这能保护
事实成立性不被实验便利覆盖，却无法解释 HelixPipe 为什么从数据编译开始就需要事实、图结构和
可复现关注：它们都来自可信实验的不同现实要求。

第二，graph-aware 被主要解释成 canonical graph 之后的结构安全和 diagnostics 检查线。端点
闭合、完整覆盖和变化可追溯固然必要，却不是其根动机。在 message passing、RGCN、HGT 等范式
中，主体数量、比例、类别、连接和路径共同决定模型的信息传播环境；Graph-aware 首先是为了让
实验能够有目的地构造和描述这个环境。

同时，computation-aware 的 dependency DAG、Policy / execution 分离和 Result 分层也处于不同
推导层级。实验可复现性直接要求“完整条件确定逻辑计算”；DAG 是这一要求的第一种架构形式，
其他分层才是进一步实现约束。

因此，需要区分现实动机、架构关注和局部语义主导权，重新固定四种语义 awareness 的关系。

#### **决策 (Decision)**

##### **1. Awareness 由现实动机映射为架构关注**

每种 awareness 必须同时说明：

- 现实中什么问题要求框架介入；
- 架构需要持续关注哪些原生对象和问题；
- 它对哪些问题拥有语义主导权；
- 哪些判断仍属于用户责任。

Awareness 不是事后标签、数据视角或 pipeline stage。工程技巧只有在能够回溯到现实动机和架构
关注时，才构成 awareness 的直接后果。

##### **2. Experiment-aware 是语义 awareness 的动机根**

HelixPipe 的现实目标是服务可信、可比较、可复现的实验。Experiment-aware 因而在动机上包含
三个平行派生 concern：

- Biology-aware 来自实验需要有效、可追溯事实基底的要求；
- Graph-aware 来自图模型的信息传播依赖模型可见图环境的要求；
- Computation-aware 来自相同完整条件必须能重放同一逻辑计算的要求。

这种关系称为 **motivational containment（动机包含）**。它不赋予 Experiment-aware 全局控制权。
Experiment 便利不能把无效 record 变成有效事实，不能允许形式上不闭合的图，也不能把不同
Policy 的 Computation 合并。

##### **3. 四种 Awareness 保留局部语义主导权**

Experiment-aware 只主导已经声明的实验契约；Biology-aware 主导 source ingestion 到
PhysicalGraph finalization 的事实成立性；Graph-aware 主导 PhysicalGraph 之后匿名形式图的总体、
数量比例、关系结构和信息传播条件；Computation-aware 主导逻辑身份、依赖、结果等价契约与重放。

其中两项推导需要在本 ADR 中特别保留：

- Graph-aware 的根动机不是结构安全，而是图决定模型面对的信息环境。它只理解不透明主体、
  类别和形式统计属性，不读取领域名称、序列、结构或具体 identity 决定主体选择。
- Computation-aware 直接由可复现要求产生，其根原则是：

```text
完整语义条件相同
  -> 同一个逻辑 Computation
  -> 满足同一个结果等价契约

影响行为的语义条件改变
  -> 新的 Computation
```

Dependency DAG 是根原则的第一种架构形式。Definition / bound Computation / Result 分层、
Policy 与机械 execution 分离、Parallel / Sequential Hub、缓存、checkpoint 和重新物化都是
后续推论，不是与可复现性并列的独立动机。

四种 awareness 的完整当前原生对象、原生问题、语义主导权和生命周期分工由
[`awareness_model.md`](../architecture/awareness_model.md) 维护。本 ADR 只保存改变旧答案所需的
决定和推导，不复制 living model 的完整当前说明。

##### **4. Awareness 使用五种关系**

- **Motivational containment / 动机包含：** 说明一种 concern 为什么由更根本的现实要求产生。
- **Semantic authority / 语义主导权：** 对某类原生问题拥有最终语义解释权；它针对问题，不排他
  拥有整个对象。
- **Supporting / 支持：** 提供机械能力或证据而不取得语义主导权。
- **Crosscutting / 横切：** 同一 concern 适用于多个生命周期范围。
- **Surfacing / 显露：** 当前问题需要时，显式提供另一 awareness 的 provenance、Audit 或
  drill-down。

`semantic authority` 取代 awareness 语境中的 `governing awareness` 作为当前术语。“主导”只
表示对原生问题的最终解释权，不表示某种 awareness 在整个流程中占据支配位置。

##### **5. 生命周期与对象归属不决定 Awareness 层级**

PhysicalGraph 是内容敏感事实编译与匿名形式图之间的交接点：

- 之前由 Biology-aware 主导事实成立性；
- 之后由 Graph-aware 主导形式图信息环境；
- Experiment-aware 贯穿声明角色、比较和评价协议；
- Computation-aware 贯穿绑定逻辑身份、依赖和重放。

同一个对象可以同时受多个 awareness 约束。应询问“当前讨论的是对象的哪一种性质”，而不是为
GraphView、MetricFormula、TaskGraph 或 exporter 指定唯一 awareness 所属。

##### **6. Awareness 只保护部分必要条件**

四种 awareness 不共同构成“好实验”的充分条件。它们只把 HelixPipe 有能力负责的部分必要条件
变成显式契约、强不变量和可查询证据，而且多数保证都是 **契约相对的**：

> 用户或扩展作者先完整声明并遵守框架约定，HelixPipe 再保证这些声明被一致解释、忠实执行、
> 正确绑定到 Computation，并保留足够证据。

框架不能从未声明的科研意图、后端隐藏行为或错误的领域假设中自动恢复真实条件。研究目的、
现实数据充分性、Metric / 模型 / 分析方法的科学适用性、是否需要额外验证以及最终结论都属于
用户责任。完整当前责任矩阵见
[`awareness_model.md`](../architecture/awareness_model.md#7-框架保护的是契约相对的必要条件)。

##### **7. Authoring / Integration-aware 留作独立根问题**

真实用户接入自己的数据、方法和研究设计，来自与实验语义有效性不同的现实压力。固定数据、
算法和配置的一次性实验即使缺少良好扩展接口，也可能在语义上成立。因此，未来 Authoring /
Integration-aware 不预先放入 Experiment-aware 的语义动机包含树。

Definition、Policy、MetricFormula、Processor、preset、backend 和 exporter 都可能同时成为它的
关注对象。本 ADR 只固定外部边界，不决定其最终名称、原生问题或完整约束。

#### **不变量 (Invariants)**

1. 每种 awareness 都必须保存现实动机、架构关注、原生问题和语义主导权。
2. Experiment-aware 是语义动机根，但不能覆盖派生 awareness 的原生不变量。
3. Biology-aware、graph-aware 和 computation-aware 是平行派生 concerns。
4. 语义主导权针对对象的某种性质，不排他拥有整个对象。
5. Graph-aware 只理解匿名主体、关系和形式统计属性，不根据领域内容选择主体。
6. Computation-aware 横切各生命周期，但不解释 Policy 的科学适用性。
7. Supporting、crosscutting 和 surfacing 不转移语义主导权。
8. 框架保证声明条件的忠实执行，不替用户判断研究目的、数据充分性或最终科学结论。
9. Awareness 只保护可信实验的部分必要条件；多数框架保证以用户和扩展作者完整声明、遵守契约
   且不隐藏行为条件为前提。

#### **拒绝的路径 (Rejected Alternatives)**

- **继续把四种 awareness 表述为没有动机包含关系的同层标签：** 这把局部语义主导权误当成
  动机独立性，无法解释三种派生 concern 为什么从实验目标产生。
- **把 Experiment-aware 变成全局语义主导者：** 会允许实验便利覆盖事实成立性、图形式不变量
  和 Computation identity。
- **按生命周期把 awareness 排成线性 stage：** Experiment 和 Computation 横切多段生命周期，
  TaskGraph 也同时具有实验角色、图形式和逻辑计算身份。
- **把 Graph-aware 的根动机写成结构安全：** 端点闭合和完整覆盖只是如实表达模型信息环境的
  派生约束。
- **让 Graph-aware 读取领域内容：** 会把通用统计公式绑定到 DTI 语义，破坏最小信息依赖和
  跨领域迁移。
- **把 Computation-aware 解释成性能优化：** 缓存、lazy execution 和 backend 替换只是正确
  身份与依赖模型的机械收益。
- **让框架决定科学适用性：** 框架可以提供能力、证据和协议强约束，不能替研究者选择目的、
  Metric、现实数据充分性或结论。
- **把遵守框架契约等同于好实验：** 契约一致和可重放只是部分必要条件；一个完全合规的实验仍
  可能提出错误问题、选择不充分数据或采用不合适的 Metric。

#### **决定性反例**

- 一条无效 relation 即使提高最终分数，也不能进入 canonical facts。
- 一个完全可重放的实验仍可能发生 leakage。
- 一个合法 canonical fact 被后续 scope 隐藏，不因此变成 biology-aware rejection。
- 一个稳定重放的连通指标若忽略孤立节点，仍没有完整描述声明的 GraphView。
- 一张形式合法的候选图若由同一最终测试分数选择并评价，问题属于实验协议污染。
- 不同 Policy 即使偶然产生相同 payload，也不是同一个逻辑 Computation。
- 图结构完整且分数良好，仍不能由框架推导它足以支持用户的科学主张。

#### **后果 (Consequences)**

**正面影响：**

- Awareness 边界可以从现实动机推导，而不是依赖对象命名或生命周期位置。
- Experiment 根、局部语义主导权和横切 concern 不再互相混淆。
- Graph diagnostics 可以保持纯统计、内容无知，并迁移到 DTI 之外的关系学习领域。
- Computation DAG 与复现要求形成明确因果关系，后续分层不再被误解为并列原则。

**负面影响/权衡：**

- 同一对象常需同时记录实验、图形式和计算身份三类坐标，不能用单一 ownership 标签概括。
- 现有文档中的 `governing awareness` 需要在 living docs 和未来模板中迁移为
  `semantic authority`；历史 ADR 正文保持原样。
- Authoring / Integration-aware 仍需独立设计 checkpoint。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本 ADR：

- HelixPipe 的主要目标不再是服务可比较、可复现的科研实验；
- 某类稳定原生问题无法由四种语义 awareness 的主导权拆解；
- 图学习诊断必须读取领域内容才能定义，无法由上游提供匿名集合或形式属性；
- 可复现性无法由完整条件、依赖 DAG 和结果等价契约表达；
- Authoring / Integration-aware 的后续推导证明它必须进入 Experiment 语义动机包含树。

#### **取代与关联**

本 ADR 部分取代 ADR-015 中以下 awareness 关系：

- biology-aware、graph-aware、experiment-aware 没有动机包含关系；
- 三种 awareness 从 record processing 开始就作为同类约束共同成立；
- graph-aware 的根角色主要是 canonical graph 后的结构检查线。

ADR-015 关于 PhysicalGraph / TaskGraph、事实有效性不被 task projection 改写，以及 awareness
不是互斥 stage 的决定仍然有效。

关联文档：

- `docs/adr/015-data-centric-graph-view-semantics.md`
- `docs/adr/017-programmable-graph-experiment-compiler.md`
- `docs/adr/020-computation-identity-dependency-hubs-and-reproducibility.md`
- `docs/adr/024-graph-view-metric-formula-and-audit-query-boundary.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/design_principles.md`
- `docs/architecture/decision_map.md`
- `docs/glossary.md`
