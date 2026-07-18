# 图诊断相关软件库临时索引

> 状态：临时软件版图，不是正式 ADR，不构成依赖选择、API、metric pack 或界面契约。
>
> 更新时间：2026-07-13。
>
> 本文件记录当前已经核实的图诊断、图比较、实验划分检查和可视分析工具。论文及科研结论
> 继续记录在 `graph_diagnostics_literature.md`；两者不要混为一份正式设计。

## 1. 为什么单独记录软件库

现有工具通常只覆盖 HelixPipe 诊断链条的一部分：

- 图算法库负责计算连通分量、中心性、桥、路径等数学结果；
- profiling 工具把多项统计组织成图结构档案；
- 可视分析工具负责从总体分布下钻到具体节点和边；
- 图比较工具衡量两张图的结构差异；
- 知识图谱工具检查 split 覆盖和部分泄漏风险；
- 模型诊断工具在训练后分析预测错误。

当前没有发现一个工具同时理解 HelixPipe 的候选研究子图、冻结图、增强图、Fold 可见图、
来源追踪、图工件身份和科研主张。HelixPipe 可能借鉴这些工具的算法、扩展机制和表达方式，
但不应因此直接继承它们的对象模型或实验语义。

## 2. 快速索引

| 工具 | 主要覆盖 | 与 HelixPipe 最接近之处 | 主要缺口 |
| --- | --- | --- | --- |
| NetworkX / igraph | 通用图算法 | 可直接复用连通分量、桥、关节点、路径等算法 | 不理解图工件、实体类型、来源、候选和 Fold |
| NetworKit Profiling | 自动图结构档案 | 原子指标加 `minimal/default/complete` 预设 | 指标目录相对固定，主要面向普通图 |
| Cytoscape Analyzer | 生物网络统计与可视下钻 | 总体统计、分布图和具体节点/分量联动 | 桌面交互优先，缺少实验生命周期与 API 身份 |
| Neo4j Graph Data Science | 命名图、图投影和算法执行 | `stats/stream/mutate/write` 分离只读摘要、明细和写入 | 通用图数据库语义，不理解科研候选与协议 |
| netrd | 图之间的多种距离 | 用不同结构视角比较候选图，并保留中间结果 | 只给数学差异，不解释科研含义 |
| GraphCrunch / GraphCrunch2 | 生物网络与参考图比较 | 全局与局部统计加参考分布，而非统一健康阈值 | 项目较老，主要面向同构网络和随机图模型 |
| PyKEEN | 知识图谱 split 与泄漏检查 | 训练覆盖、逆关系泄漏和 split 分布分析 | 三元组/KGE 语义，不是通用研究子图诊断 |
| PyG GraphGym | 可注册实验模块和 metric | 简单的命名注册、装饰器和配置选择 | metric 契约较薄，不提供 HelixPipe 诊断语义 |
| PyG Dataset summary | 数据集摘要 | summary 是底层数据能力的便利投影 | 只提供较浅的数据集统计 |
| GNNLens | 训练后模型错误可视分析 | 总体错误模式到节点、邻域和特征的下钻 | 属于模型预测后诊断，不是训练前图诊断 |
| Gephi Statistics | 图统计和探索式可视化 | 快速生成统计报告和探索图结构 | 可视化产品优先，不是实验诊断契约 |

## 3. 通用图算法层

### 3.1 NetworkX

- 官方文档：<https://networkx.org/documentation/stable/reference/algorithms/index.html>
- 连通分量：<https://networkx.org/documentation/stable/reference/algorithms/component.html>
- 桥：<https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.bridges.bridges.html>

已核实能力：

- 普通、弱、强连通分量；
- 双连通分量、关节点、桥；
- 路径、中心性、社区、割和大量其他图算法；
- 部分算法可以通过其他 backend 加速。

对 HelixPipe 的启发：

- 适合作为内置 metric 的计算后端；
- 用户自定义 metric 也可以直接调用；
- HelixPipe 应统一图投影、身份和结果契约，不应重新实现成熟算法。

重要限制：

- 很多函数明确区分无向图、有向图和多重图；
- `connected_components` 只接受无向图；
- 算法不会记录“为什么选择这些关系、忽略方向或合并平行边”；
- 返回的节点集合需要 HelixPipe 稳定身份才能与实体、来源和审计事实连接。

### 3.2 igraph

- 官方文档：<https://python.igraph.org/en/stable/api/igraph.Graph.html>
- 关节点示例：<https://python.igraph.org/en/main/tutorials/articulation_points.html>

igraph 同样覆盖连通分量、桥、关节点、社区和中心性等常用算法，通常比纯 Python 图操作更
适合较大图。它目前更适合作为潜在计算后端，而不是 HelixPipe 的公共图语义。

## 4. 自动图档案与摘要

### 4.1 NetworKit Profiling

- 官方文档：<https://networkit.github.io/dev-docs/python_api/profiling.html>
- 用户指南：<https://networkit.github.io/dev-docs/notebooks/User-Guide.html>

已核实能力：

- `Profile.create` 根据图生成结构档案；
- 提供 `minimal`、`default`、`complete` 预设；
- 可选择 degree、core decomposition、clustering coefficient、PageRank、connected
  components、communities、diameter 等度量；
- 可以记录计算耗时并输出 HTML 或 LaTeX 档案。

最值得借鉴的模式：

- 底层原子指标与高阶 preset 分离；
- summary/profile 是计算能力的组合，不是另一套事实；
- 默认档案可以控制计算成本和详细程度。

不宜直接照搬之处：

- profile 配置围绕预定义指标集合；
- 不提供 HelixPipe 所需的候选身份、关系角色、来源、Fold 可见性和跨阶段比较。

### 4.2 PyG Dataset summary

- 官方文档：<https://pytorch-geometric.readthedocs.io/en/2.7.0/generated/torch_geometric.data.Dataset.html>

`get_summary()` 和 `print_summary()` 说明 summary 可以是数据能力上的便利入口。但它提供的
主要是数据集层统计，不足以承担结构诊断、来源解释和实验协议检查。

## 5. 生物网络可视分析

### 5.1 Cytoscape Analyzer / NetworkAnalyzer

- App 页面：<https://apps.cytoscape.org/apps/networkanalyzer>
- 当前手册：<https://manual.cytoscape.org/en/3.10.2/Network_Analyzer.html>
- 源码组织说明：<https://github.com/cytoscape/cytoscape>

已核实能力：

- 节点、边和连通分量数量；
- degree、clustering coefficient、centrality、shortest path 等统计和分布；
- directed / undirected 分析选择；
- 从连通分量或统计选择创建、查看具体子网络；
- 将部分计算结果写入节点和边表，便于后续筛选和可视化。

最值得借鉴的模式：

- 总体摘要、分布和具体对象下钻形成连续证据链；
- 生物网络用户不需要先掌握大量图论术语才能检查结果；
- 统计结果应能定位回具体节点和边。

边界：

- Cytoscape 以桌面交互和已加载网络为中心；
- 其表格写入和子网络创建不应直接映射为 HelixPipe View 的职责；
- HelixPipe 的 View 应保持只读，动作和新图工件仍由 Component / Pipeline 拥有。

### 5.2 Cytoscape Network Merge 的集合操作

> 本节记录的是独立的 Network Merge 核心 App，不是 NetworkAnalyzer 自己的诊断能力。
> 之前把交、并、差笼统归到 NetworkAnalyzer 并不准确。

- 当前手册：<https://manual.cytoscape.org/en/3.10.3_a/Merge.html>
- App 页面：<https://apps.cytoscape.org/apps/networkmerge>
- RCy3 自动化接口：<https://cytoscape.org/RCy3/reference/mergeNetworks.html>
- py4cytoscape 自动化接口：
  <https://py4cytoscape.readthedocs.io/en/stable/reference/generated/py4cytoscape.tools.merge_networks.html>

#### 已核实机制

Cytoscape 可以对两张或多张已经加载的网络执行 `Union`、`Intersection` 和 `Difference`。
用户需要显式决定怎样识别跨网络的同一对象：

- `nodeKeys` 指定用于匹配节点的表格列，默认通常是 `name`；
- `edgeKeys` 指定用于匹配边的表格列；
- `nodeMergeMap` / `edgeMergeMap` / `networkMergeMap` 指定属性列怎样映射到结果；
- `inNetworkMerge` 决定是否同时合并单张网络内部具有相同匹配值的对象；
- intersection 可以选择只合并节点并忽略边；
- 运算结果被物化为一张新的 Cytoscape network，而不是保存为只读查询表达式。

因此，它的集合算法本身并不复杂。真正重要的是用户选择的对象等价规则。例如，两条边
具有相同端点和 relation type，但来源不同：如果 `edgeKeys` 不包含来源，它们可能被视为
同一条边；如果来源进入匹配键，它们就是不同对象。

#### 与 HelixPipe View 集合运算的关系

两者共享普通集合运算，但不拥有相同的语义边界：

| Cytoscape Network Merge | HelixPipe View 运算 |
| --- | --- |
| 输入是已经加载的 network 对象 | 输入是带图状态和实验坐标的只读 View 定义 |
| 用户选择表格列作为节点/边匹配键 | 对象身份应来自 canonical identity 和领域契约 |
| 运算后产生新的 network | 运算只回答本次选择了什么，不自动产生新图状态 |
| 属性冲突通过 merge map 处理 | provenance、visibility 和 role 变化需要保留领域含义 |
| 不原生理解候选、增强和 Fold | 必须保留 artifact lineage、Fold visibility 和协议坐标 |

ADR-019 的当前方向是：Selector 表达主体条件的与、或、非；View expression 才在明确的
基础 View 上执行有类型的并、交、差。实体集合不能直接与关系集合做差，完整 graph delta
也不能退化成一组没有类型的对象键。

#### 值得保留的借鉴

- 对象匹配身份必须显式，不能只说“比较两张图”；
- difference 有方向，`A - B` 与 `B - A` 应分别命名基准和比较对象；
- 节点变化和边变化应分开表达；
- 同一对象的属性、来源、visibility 或 role 变化不能被普通集合差掩盖；
- 摘要数量必须能够下钻到具体新增、删除、共有和发生变化的对象。

#### 当前不采纳的方向

- 不让 Cytoscape Network Merge 拥有 HelixPipe 的 View identity 和 graph delta 语义；
- 不为了基础集合运算引入 Cytoscape Desktop / CyREST 运行依赖；
- 不把物化的新 Cytoscape network 等同于 HelixPipe 的只读 View 结果；
- SQL、DataFrame 或内存后端可以分别复用已有 `UNION / INTERSECT / EXCEPT`、join 或集合
  运算，HelixPipe 负责在这些机械操作之上定义稳定身份和类型检查。

Cytoscape 更适合作为未来 View / delta 的外部可视化消费者。重新打开这个问题时，首先要
确认的不是集合算法，而是 relation identity：同一原始事实、同一 resolved edge、相同端点
与 relation type、不同来源或不同 visibility 的边，分别应在什么情况下被视为同一对象。

### 5.3 Gephi Statistics

- Quickstart：<https://gephi.org/quickstart/>
- Statistics API：<https://gephi.org/gephi/0.9.1/apidocs/org/gephi/statistics/plugin/package-summary.html>

Gephi 可以快速运行网络统计并生成报告，适合探索式使用。当前更适合作为可视表达参照，
不是 metric 扩展契约或科研图生命周期参照。

## 6. 命名图、投影和执行模式

### 6.1 Neo4j Graph Data Science

- 算法执行模式：<https://neo4j.com/docs/graph-data-science/current/common-usage/running-algos/>
- Weakly Connected Components：<https://neo4j.com/docs/graph-data-science/current/algorithms/wcc/>
- Graph catalog：<https://neo4j.com/docs/graph-data-science/current/management-ops/graph-list/>

已核实能力：

- 在 graph catalog 中管理命名图及其 schema、规模和配置；
- 按 node label 和 relationship type 过滤投影；
- `stats` 返回无副作用摘要；
- `stream` 返回逐节点或逐关系明细；
- `mutate` 和 `write` 明确产生副作用；
- WCC 可以返回逐节点 `componentId` 或整体 `componentCount`。

最值得借鉴的模式：

```text
stats   -> 只读摘要
stream  -> 只读明细
mutate  -> 修改投影图
write   -> 写回存储
```

这与 HelixPipe 的 Diagnostics / View 只读边界和 Component / Action 写入边界高度相似。这里
借鉴的是职责分离，不是 Neo4j 的数据库对象或 Cypher API。

重要限制：

- Neo4j 图算法可以按类型过滤，但通常把被选中的节点和关系作为同类算法输入；
- 它不会自动理解 relation 在当前科研任务中是 label、background、augmentation 还是
  leakage risk；
- HelixPipe 仍需负责实验协议、来源和图状态继承关系。

## 7. 图之间的比较

### 7.1 netrd

- 文档：<https://netrd.readthedocs.io/en/latest/>
- Distance API：<https://netrd.readthedocs.io/en/latest/distance.html>
- `BaseDistance` 源码：<https://netrd.readthedocs.io/en/stable/_modules/netrd/distance/base.html>
- 论文：<https://arxiv.org/abs/2010.16019>

已核实能力：

- 通过一致的 NetworkX 接口提供多种 graph distance；
- 可以比较度分布、谱、扩散、邻接关系和其他结构视角；
- `results` 除最终距离外，还可以保存中间分布、矩阵或特征向量；
- 部分算法用装饰器声明或转换无向、无权等输入假设。

最值得借鉴的模式：

- 不假设一种图距离能够代表所有结构差异；
- metric 输出应保留可解释的中间证据；
- 输入假设应成为显式契约，而不是隐藏在实现中。

边界：

- 距离只是两张图的数学差异；
- 不解释差异是否符合科研主张；
- 很多距离对节点数、标签对齐、方向和权重有不同要求；
- 不应把多个距离压成一个候选“最佳分数”。

### 7.2 GraphCrunch / GraphCrunch2

- GraphCrunch：<https://pmc.ncbi.nlm.nih.gov/articles/PMC2275247/>
- GraphCrunch2：<https://pmc.ncbi.nlm.nih.gov/articles/PMC3036622/>

GraphCrunch 自动计算生物网络的全局和局部统计，并与多种随机图模型比较。它的重要概念
价值是：诊断结果相对于参考分布解释，而不是直接套用普遍阈值。

与 HelixPipe ADR-018 的联系属于项目推断：候选采样分布可以成为主要参照，但 HelixPipe
候选不是 GraphCrunch 的随机 null model，不能直接套用其比较方法。

## 8. Split、覆盖和泄漏检查

### 8.1 PyKEEN

- Triples：<https://pykeen.readthedocs.io/en/stable/reference/triples.html>
- Splitting tutorial：<https://pykeen.readthedocs.io/en/stable/tutorial/splitting.html>
- Sealant：<https://pykeen.readthedocs.io/en/stable/reference/sealant.html>

已核实能力：

- 构造保持训练实体/关系覆盖的知识图谱 split；
- 分析 split 分布；
- 检查 inverse relation 等可能造成评价泄漏的结构。

最值得借鉴的模式：

- split 不只是随机切分，还必须验证训练覆盖和泄漏前提；
- 检查应绑定到具体 split，而不是只诊断完整图。

边界：

- PyKEEN 主要面向三元组知识图谱嵌入；
- “测试实体是否在训练出现”不等于“Fold 可见图是否结构连通”；
- HelixPipe 需要处理异构背景边、cold-start、message-passing visibility 和 exporter projection。

## 9. 用户扩展与注册机制

### 9.1 PyG GraphGym registry

- 注册源码：<https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/graphgym/register.html>
- 使用指南：<https://pytorch-geometric.readthedocs.io/en/latest/advanced/graphgym.html>

已核实模式：

- 使用名称到 Python 对象的映射表；
- 同时支持显式函数调用和装饰器注册；
- 拒绝重复名称；
- 配置可以选择已注册的 custom metrics。

对 HelixPipe 的启发：

- 用户 metric 可以保持普通 Python 函数形式；
- 注册与运行配置应通过稳定名称连接；
- 用户扩展不需要继承复杂基类。

不宜直接照搬之处：

- GraphGym registry 的 value 类型很宽松；
- HelixPipe 还需要 `MetricSpec`、诊断阶段、参数、输入要求、结果 schema、代码身份和失败策略；
- 最终运行 API 应选择已安装的受信任 metric，不应接受远程任意代码上传。

## 10. 训练后模型诊断

### 10.1 GNNLens

- 论文：<https://arxiv.org/abs/2011.11048>
- IBM Research：<https://research.ibm.com/publications/gnnlens-a-visual-analytics-approach-for-prediction-error-diagnosis-of-graph-neural-networks>

GNNLens 从总体预测错误模式下钻到节点、邻域和特征，并比较不同模型条件，帮助研究者形成
解释假设。它适合作为未来模型后诊断和可视证据组织的参照。

它不属于当前研究子图选择阶段：输入已经包含模型预测，不能用于替代训练前图结构诊断，
更不能使用最终测试结果反向选择研究子图。

## 11. 当前与“连通覆盖和碎片化”最相关的覆盖

### 外部库已经充分覆盖

- 普通、弱、强连通分量；
- 最大连通分量、孤立节点和分量大小；
- 桥、关节点和双连通结构；
- 按已有节点/关系属性过滤后重新计算；
- 对单张图生成 profile；
- 对两张图计算多种结构差异；
- 从统计结果定位到具体节点或分量。

### 外部库通常不覆盖

- 候选研究子图的稳定身份、采样规则和 seed；
- 候选集合及其参考分布；
- Physical / Candidate / Frozen / Augmented / Fold 图状态继承；
- entity type、relation role、source provenance 和 augmentation provenance 的统一语义；
- Fold visibility、cold-start 和 leakage policy；
- metric 结果与 AuditFact、manifest 和 graph delta 的连接；
- “这个结构差异是否支持当前科研主张”的判断边界。

因此，目前最稳妥的项目判断是：算法库负责计算；HelixPipe 的语义 View 负责构造正确的只读
诊断输入、保留实验坐标，并让结果能够回连到实体、关系、来源和图状态。

## 12. 当前不作出的决定

- 不决定采用 NetworkX、NetworKit、igraph、Neo4j GDS 或其他库作为唯一 backend；
- 不把任何外部库加入新的运行依赖；
- 不决定用户 metric 的最终装饰器、entry point 或 package 发现机制；
- 不决定默认 diagnostics pack 和健康阈值；
- 不决定具体 View API schema；
- 不把外部工具的统计名称直接提升为 HelixPipe 领域术语；
- 不复制外部实现代码；如果未来需要复制或改写，必须先检查许可证和归属要求。

## 13. 后续索引建议

后续每次新增工具时，按以下字段记录：

```text
tool / version / maintenance status
official docs / source / primary paper
diagnostic target
input graph assumptions
summary vs detailed evidence
extension mechanism
side effects
scalability notes
what HelixPipe may reuse
what HelixPipe must still own
dependency decision: undecided / optional / core / rejected
```

当某项借鉴形成稳定架构结论后，再写入 owning ADR、glossary 或设计文档，并在
`docs/architecture/decision_map.md` 添加短指针。本文件本身不作为接受依据。
