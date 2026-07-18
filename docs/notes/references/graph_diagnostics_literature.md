# 图诊断与研究子图文献临时记录

> 状态：临时文献地图，不是正式 ADR，也不构成指标、API 或界面契约。
>
> 更新时间：2026-07-13。
>
> 本文件保存当前已经检索到的原始论文、论文直接支持的结论、对 HelixPipe 的可能启发以及
> 适用限制。后续讨论形成稳定设计结论后，应写入相应 ADR、glossary 或 design principles，
> 不应直接把本文件中的研究线索视为已接受架构。

## 1. 当前最重要的文献结论

图深度学习领域没有公认的单一“图健康度”定义或统一总分。现有论文分别研究：

- 图是否破碎、节点是否孤立；
- 信息是否能穿过长路径和狭窄结构通道；
- 高度连接节点与低度数节点是否承受不同的学习条件；
- 邻居与关系结构是否为当前任务提供有效信息；
- 子图采样是否保存了研究者关心的原图性质；
- 图增强或结构调整改变了什么；
- split、fold、负样本和目标边可见性是否制造虚假优势或泄漏；
- 图结构与具体模型、层数、聚合方式和任务之间如何相互作用。

因此，HelixPipe 后续更适合提供一组可解释、可组合、可比较的诊断能力，而不是把多个统计量
压成一个脱离任务与协议的 `health score`。系统可以报告事实，也可以按用户声明的规则检查
是否越界；“是否适合支持当前科研主张”仍由研究者判断。

## 2. 阅读和使用本文件时的区分

每条文献记录尽量区分三层：

1. **论文直接结论**：论文实际研究并支持了什么。
2. **对 HelixPipe 的启发**：结合当前研究子图、增强和 fold 语义作出的项目推断。
3. **限制**：论文的任务、数据、模型或方法边界，避免把局部结论推广成通用规则。

当前讨论中提到的四个入门方向——结构完整性、信息传播、连接集中和采样偏差——只是适合
非数学背景逐步建立直觉的起点，不是完整文献分类。

## 3. 连通路径、结构瓶颈与远距离信息传播

### 3.1 On the Bottleneck of Graph Neural Networks and its Practical Implications

- 作者与出处：Uri Alon, Eran Yahav，ICLR 2021。
- 原文：<https://arxiv.org/abs/2006.05205>
- 论文直接结论：消息传递图神经网络可能出现 `over-squashing`（过度挤压）。当远处大量
  信息必须沿有限路径汇入固定长度表示时，模型难以学习长距离依赖。
- 对 HelixPipe 的启发：研究子图“连通”不等于任务相关信息能够有效传播；需要区分普通
  连通性与任务相关区域之间的结构瓶颈。
- 限制：是否构成问题取决于任务是否需要远距离信息，以及模型深度和聚合方式，不能把它
  解释成脱离模型和任务的图缺陷。

### 3.2 Understanding over-squashing and bottlenecks on graphs via curvature

- 作者与出处：Jake Topping et al.，ICLR 2022。
- 原文：<https://arxiv.org/abs/2111.14522>
- 论文直接结论：论文把过度挤压与图中的局部结构瓶颈联系起来，并使用离散曲率定位可能的
  瓶颈边，随后尝试通过改变连边减轻问题。
- 对 HelixPipe 的启发：除了连通分量和平均路径，还可能需要定位“哪些局部位置控制了大量
  跨区域传播”，并允许下钻到具体边和邻域。
- 限制：曲率是特定诊断工具，不是图健康度本身；近期研究仍在修正曲率对过度挤压的覆盖
  边界。

### 3.3 On Over-Squashing in Message Passing Neural Networks: The Impact of Width,
Depth, and Topology

- 作者与出处：Francesco Di Giovanni et al.，ICML 2023。
- 原文：<https://proceedings.mlr.press/v202/di-giovanni23a.html>
- 论文直接结论：网络宽度、深度和图拓扑共同影响过度挤压；高通勤时间的节点对更容易出现
  信息传播困难。
- 对 HelixPipe 的启发：路径和瓶颈统计应与预计消息传播范围、模型类型和任务依赖一起
  解释，不能看到图直径较大就直接判定候选不健康。
- 限制：结论面向消息传递图神经网络，不自动覆盖所有图模型。

## 4. 度数分布、高度连接节点与低度数节点

### 4.1 Investigating and Mitigating Degree-Related Biases in Graph Convolutional Networks

- 作者与出处：Xianfeng Tang et al.，CIKM 2020。
- 原文：<https://arxiv.org/abs/2006.15643>
- 论文直接结论：图卷积网络对高度数节点和低度数节点可能产生不同的预测表现；低度数节点
  往往拥有更少监督和邻域信息。
- 对 HelixPipe 的启发：平均度不足以描述候选子图。至少应区分度数分布、低度数实体、
  极高度数实体和不同实体类型的结构条件。
- 限制：高度连接节点不等于异常。在生物图中，它可能是真实关键蛋白，也可能来自来源偏差、
  映射合并或增强策略；需要结合 relation type 与 provenance 判断。

### 4.2 Theoretical and Empirical Insights into the Origins of Degree Bias in Graph
Neural Networks

- 作者与出处：Arjun Subramonian, Jian Kang, Yizhou Sun，NeurIPS 2024。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2024/hash/0f94c552e5fe82bc152494985e34bd48-Abstract-Conference.html>
- 论文直接结论：高度数测试节点通常更容易被正确分类；度数偏差同时与邻居同配程度、邻居
  多样性等因素有关，不能用单一原因解释。
- 对 HelixPipe 的启发：度数诊断不应止于最大值或长尾图形，还需要允许按实体类型、关系
  类型、来源和任务角色继续切分。
- 限制：论文主要研究节点分类。对 DTI 边预测的具体影响需要另行验证。

## 5. 同配、异配与邻域信息是否有用

### 5.1 Revisiting Heterophily For Graph Neural Networks

- 作者与出处：Sitao Luan et al.，NeurIPS 2022。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2022/hash/092359ce5cf60a80e882378944bf1be4-Abstract-Conference.html>
- 论文直接结论：只用相连节点是否同标签来衡量同配性存在明显不足；聚合后的邻居信息是否
  有用比单一标签一致率更复杂。
- 对 HelixPipe 的启发：异构生物图中不同类型实体相连是正常语义，不能因为相邻实体
  “不相似”就判定结构不健康。
- 限制：论文主要针对节点分类；DTI 边预测、异构 relation type 和任务可见性不能直接套用
  其指标。

### 5.2 Characterizing Graph Datasets for Node Classification: Homophily-Heterophily
Dichotomy and Beyond

- 作者与出处：Oleg Platonov et al.，NeurIPS 2023。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2023/hash/01b681025fdbda8e935a66cc5bb6e9de-Abstract-Conference.html>
- 论文直接结论：常见同配性指标存在不可跨数据集直接比较的问题；论文提出 adjusted
  homophily 和 label informativeness 等更细的描述。
- 对 HelixPipe 的启发：一个统计量必须说明它在回答什么科研问题，不应被直接包装为通用
  健康度。候选比较也要保证指标基线可比较。
- 限制：部分指标依赖标签。若候选选择阶段不允许使用最终标签或答案信息，就不能把这类
  指标作为选择依据。

## 6. 子图采样、代表性与候选分布

### 6.1 Sampling from Large Graphs

- 作者与出处：Jure Leskovec, Christos Faloutsos，KDD 2006。
- 原文：<https://cs.stanford.edu/people/jure/pubs/sampling-kdd06.pdf>
- 论文直接结论：不同采样方法会以不同方式保留或破坏度分布、路径、连通性等图属性；采样
  质量取决于希望保留什么性质。
- 对 HelixPipe 的启发：不存在脱离科研目标的“代表性子图”。如果研究主张关心低度数药物、
  冷启动实体或跨结构区域关系，就应分别检查这些性质是否被采样扭曲。
- 限制：这是现代 GNN 之前的图挖掘基础工作，不处理模型、fold 和 HelixPipe 实验语义。

### 6.2 GraphSAINT: Graph Sampling Based Inductive Learning Method

- 作者与出处：Hanqing Zeng et al.，ICLR 2020。
- 原文：<https://openreview.net/forum?id=BJe8pkHFwS>
- 论文直接结论：训练时可以先采完整子图，并通过归一化纠正采样偏差、降低估计方差。
- 对 HelixPipe 的启发：采样过程本身会改变统计分布；候选研究子图需要稳定保存采样规则、
  随机种子和可比较的候选报告。
- 限制：GraphSAINT 解决的是训练小批次采样，不是科研研究范围的冻结选择，不能用来证明
  某个 HelixPipe 研究子图具有科学代表性。

### 6.3 Subsampling Graphs with GNN Performance Guarantees

- 作者与状态：Mika Sarkin Jain et al.，2025，当前检索到的是 arXiv 预印本。
- 原文：<https://arxiv.org/abs/2502.16703>
- 论文直接结论：研究如何减少图数据或图规模，同时理论约束相对完整数据训练时的损失增长。
- 对 HelixPipe 的启发：未来可以研究比“若干手工统计相似”更严格的候选保真性表达。
- 限制：其任务设定与 HelixPipe 的单一异构研究图选择不完全相同，并且当前记录中未确认
  正式同行评审版本，暂时只作为前沿线索。

## 7. 局部子图、邻域与结构位置

### 7.1 Subgraph Neural Networks

- 作者与出处：Emily Alsentzer et al.，NeurIPS 2020。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2020/hash/5bca8566db79f3788be9efd96c9ed70d-Abstract.html>
- 论文直接结论：子图具有内部拓扑，也具有相对于底层全图的位置和外部连接信息；论文用
  多个通道学习这些不同性质。
- 对 HelixPipe 的启发：局部下钻不应只画节点和边，还应区分内部结构、多个连通部分以及
  该局部区域在更大研究图中的位置。
- 限制：论文解决子图表示学习，不提供科研候选子图健康标准。

### 7.2 Link Prediction with Untrained Message Passing Layers

- 作者与出处：Lisi Qarkaxhija et al.，Learning on Graphs 2024 extended abstract。
- 原文：<https://openreview.net/forum?id=IRFfBpbdI9>
- 论文直接结论：在部分链路预测设置中，不训练的消息传递也可以表现出竞争力，并可与基于
  路径的结构相似性联系起来。
- 对 HelixPipe 的启发：链路预测结果可能强烈利用路径和局部结构捷径；局部邻域与路径证据
  是后续 task-aware diagnostics 的重要候选。
- 限制：这是短篇扩展摘要，不能据此形成通用结构捷径判定规则。

## 8. 模型深度、过度平滑与图结构的相互作用

### 8.1 PairNorm: Tackling Oversmoothing in GNNs

- 作者与出处：Lingxiao Zhao, Leman Akoglu，ICLR 2020。
- 原文：<https://iclr.cc/virtual_2020/poster_rkecl1rtwB.html>
- 论文直接结论：反复图卷积可能使不同节点表示越来越相似，即 `over-smoothing`（过度
  平滑）；论文提出归一化方法缓解这一现象。
- 对 HelixPipe 的启发：某些看似“连接太强”的风险只有与模型深度和传播方式结合后才成立。
- 限制：过度平滑主要是图结构与模型执行的共同结果，不应在模型运行前被直接当成研究子图
  的固有健康属性。

## 9. 划分、目标边、负样本与结构泄漏

### 9.1 Pitfalls of Graph Neural Network Evaluation

- 作者与出处：Oleksandr Shchur et al.，NeurIPS 2018 Relational Representation
  Learning Workshop。
- 原文：<https://arxiv.org/abs/1811.05868>
- 论文直接结论：数据划分、训练流程和评价设置的变化可能显著改变模型排名，固定少量常用
  split 得到的结论并不稳定。
- 对 HelixPipe 的启发：候选研究子图的结构报告不能替代 fold 验证；正式主张必须在一致、
  可重建的实验计划下比较。
- 限制：主要研究节点分类评价，不直接定义链路预测的 leakage policy。

### 9.2 Open Graph Benchmark: Datasets for Machine Learning on Graphs

- 作者与出处：Weihua Hu et al.，NeurIPS 2020。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2020/hash/fb60d411a5c5b72b2e7d3527cfc84fd0-Abstract.html>
- 论文直接结论：真实应用相关的数据划分和统一评价协议对可扩展、稳健和可复现的图机器学习
  研究很重要；现实划分会暴露随机划分掩盖的泛化困难。
- 对 HelixPipe 的启发：split 不只是数据操作，而是科研主张的一部分；fold diagnostics
  应解释不同阶段实际可见的图条件。
- 限制：OGB 提供具体 benchmark 协议，不代表其 split 可以直接成为 HelixPipe 的通用协议。

### 9.3 Evaluating Graph Neural Networks for Link Prediction: Current Pitfalls and New
Benchmarking

- 作者与出处：Juanhui Li et al.，NeurIPS 2023 Datasets and Benchmarks Track。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2023/hash/0be50b4590f1c5fdf4c8feddd63c4f67-Abstract-Datasets_and_Benchmarks.html>
- 论文直接结论：不统一的数据划分、评价指标和过于简单的负样本会让链路预测评价失真。
- 对 HelixPipe 的启发：fold 验证不仅要检查目标边泄漏，还要检查评价候选池和负样本难度
  是否产生结构捷径。
- 限制：论文提出的具体 benchmark 不是所有生物链路预测任务的唯一正确设置。

### 9.4 Pitfalls in Link Prediction with Graph Neural Networks: Understanding the Impact
of Target-link Inclusion & Better Practices

- 作者与出处：Yaochen Zhu et al.，WSDM 2024。
- 原文：<https://www.amazon.science/publications/pitfalls-in-link-prediction-with-graph-neural-networks-understanding-the-impact-of-target-link-inclusion-better-practices>
- 论文直接结论：目标边是否进入消息传播图会影响过拟合、训练测试条件差异和隐式测试泄漏，
  对低度数节点的影响尤其明显。
- 对 HelixPipe 的启发：冻结研究图中存在某条边，与某个 fold 的模型输入是否允许读取这条
  边，必须保持严格区分。
- 限制：它主要约束 task/fold 可见图，不用于判断冻结研究子图本身是否健康。

## 10. 增强、结构调整及其副作用

### 10.1 Data Augmentation for Graph Neural Networks

- 作者与出处：Tong Zhao et al.，AAAI 2021。
- 原文：<https://ojs.aaai.org/index.php/AAAI/article/view/17315>
- 论文直接结论：增加或删除边会改变图对任务的归纳偏好；论文通过学习边预测增强节点分类图。
- 对 HelixPipe 的启发：增强不能只报告新增边数，还要观察新增关系连接了谁、改变了哪些
  局部区域、是否集中服务于少量节点。
- 限制：论文中的 graph augmentation 是为训练改变图；HelixPipe 的 `AugmentedGraph`
  表示带来源依据的任务无关派生事实，两者语义不同。

### 10.2 Graph Contrastive Learning with Augmentations

- 作者与出处：Yuning You et al.，NeurIPS 2020。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe230348e9a12c13120749e3f9fa4cd-Abstract.html>
- 论文直接结论：节点删除、边扰动、特征遮蔽和子图抽取等增强方式的效果依赖数据集、任务、
  增强强度和组合。
- 对 HelixPipe 的启发：任何“增强改善了结构”的表述都必须说明改善的是哪项结构条件；
  边数增加本身没有统一的正面含义。
- 限制：这是对比学习中的随机训练增强，不等同于 HelixPipe 的科研增强事实。

### 10.3 Mitigating Over-Squashing in Graph Neural Networks by Spectrum-Preserving
Sparsification

- 作者与出处：Langzhang Liang et al.，ICML 2025。
- 原文：<https://openreview.net/forum?id=NiMu23k0Ym>
- 论文直接结论：论文尝试在改善连通瓶颈的同时，保持图谱相关性质并控制稀疏性。
- 对 HelixPipe 的启发：增强或结构调整可能改善一种性质并破坏另一种性质；增强前后比较
  需要多轴诊断，而不是只看连通性是否增加。
- 限制：这是面向 GNN 计算图改线的方法，不应直接推广成生物关系事实生成策略。

## 11. 前沿提醒与后续可继续展开的方向

以下文献适合未来讨论“当前指标可能还遗漏什么”，暂时不作为第一版能力要求。

### 11.1 Oversmoothing, "Oversquashing", Heterophily, Long-Range, and more:
Demystifying Common Beliefs in Graph Machine Learning

- 作者与出处：Adrian Arnaiz-Rodriguez, Federico Errica，ICLR 2026。
- 原文：<https://openreview.net/forum?id=Q3MisVkuTu>
- 主要价值：系统质疑关于过度平滑、过度挤压、异配和远距离传播的一些普遍化表述，强调
  应把不同问题和成立条件分开。
- 对 HelixPipe 的提醒：诊断名称必须对应明确问题和适用条件，不能因为术语流行就把它变成
  默认健康规则。

### 11.2 Rethinking the Gold Standard: Why Discrete Curvature Fails to Fully Capture
Over-squashing in GNNs?

- 作者与出处：Jialong Chen et al.，ICLR 2026。
- 原文：<https://openreview.net/forum?id=QYtmqCoilk>
- 主要价值：指出高负曲率可能足以提示部分过度挤压，但并非所有过度挤压都能被常用离散
  曲率发现。
- 对 HelixPipe 的提醒：即使以后支持曲率，也应把它呈现为一种证据，而不是唯一瓶颈检测器。

### 11.3 Understanding Feature/Structure Interplay in Graph Neural Networks

- 作者与出处：Diana Gomes et al.，Learning on Graphs 2025。
- 原文：<https://proceedings.mlr.press/v269/gomes25a.html>
- 主要价值：分析节点特征与图结构如何共同影响 GNN 学习；当模型隐含假设与输入条件不匹配
  时，不使用图结构的方法也可能更好。
- 对 HelixPipe 的提醒：未来 graph diagnostics 可能需要与 feature diagnostics 联合解释，
  但这属于模型条件或 task graph 阶段，不能提前污染物理研究子图事实。

### 11.4 Ising on the Graph: Task-Specific Graph Subsampling via the Ising Model

- 作者与出处：Maria Bånkestad et al.，Learning on Graphs 2025。
- 原文：<https://proceedings.mlr.press/v269/bankestad25a.html>
- 主要价值：探索面向具体任务的图缩减，而不是只追求通用结构相似。
- 对 HelixPipe 的提醒：未来可以区分“代表性候选”“增强条件候选”和“任务特定候选”；
  当前 ADR-018 已允许选择规则服务不同科研主张，不需要现在固定算法。

### 11.5 GOOD: A Graph Out-of-Distribution Benchmark

- 作者与出处：Shurui Gui et al.，NeurIPS 2022 Datasets and Benchmarks Track。
- 原文：<https://proceedings.neurips.cc/paper_files/paper/2022/hash/0dc91de822b71c66a7f54fa121d8cbb9-Abstract-Datasets_and_Benchmarks.html>
- 主要价值：区分协变量变化和概念变化，并构造不同图分布偏移的评价设置。
- 对 HelixPipe 的提醒：未来若比较多个研究子图或多个 fold，应区分普通随机波动与系统性
  分布偏移；这比简单比较节点数和边数更接近科研稳定性问题。

## 12. 与当前 `metrics.py` 的对应关系

当前 `src/helixpipe/diagnostics/metrics.py` 已经提供：

- 节点数、节点类型数和关系记录数；
- 节点类型、基础关系和来源分布；
- 平均度、中位数、最大度、逐节点度数和按节点类型汇总；
- 孤立节点、连通分量和最大连通分量占比；
- 关系原始分数的缺失、数值范围和分布。

这些能力覆盖了“规模、组成、度数和基础连通性”的第一层观察。当前尚未覆盖的文献方向包括：

- 高度连接节点集中程度与来源解释；
- 路径、桥接位置、结构瓶颈和远距离传播条件；
- 候选之间以及候选相对于采样分布的位置；
- 增强前后覆盖、集中、冗余和连通性变化；
- 局部邻域与任务相关路径下钻；
- fold 可见性、目标边、负样本和结构捷径检查；
- 图结构与 feature、模型深度和传播范围的联合解释。

此处只记录文献覆盖与现有能力之间的差距，不表示这些方向都应进入第一版实现。

## 13. 建议的渐进讨论顺序

面向非数学专业背景，建议按以下顺序讨论，每一步先形成科研问题，再考虑所需能力：

1. 什么叫节点、边、度数、路径、连通分量和孤立节点；
2. 为什么“整张图连通”不等于“信息容易传过去”；
3. 为什么平均度会掩盖高度连接节点和低度数节点；
4. 为什么“代表性子图”必须先说明想保留什么；
5. 为什么异构生物图不能简单套用同配性判断；
6. 怎样比较多个候选，而不是给每个候选一个总分；
7. 增强前后究竟改变了什么结构条件；
8. 冻结研究子图与 fold 实际可见图为什么必须分开；
9. 哪些图问题依赖具体模型，不能提前写成物理图健康规则；
10. 前沿指标如何作为补充证据，而不是新的单一真理。

## 14. 当前不从文献直接推导的内容

- 不规定研究子图的闭合规则；
- 不规定候选健康阈值或合格总分；
- 不规定 diagnostics API、summary schema 或默认 preset；
- 不规定图可视化界面和交互；
- 不规定采样、增强或 rewiring 算法；
- 不把节点分类论文中的指标直接套到 DTI 异构边预测；
- 不使用最终模型分数反向选择当前条件性增益实验的研究子图；
- 不把论文中的训练时图增强等同于 HelixPipe 的任务无关增强事实。
