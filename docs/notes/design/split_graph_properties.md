# 划分与图的性质

2026-12-21 · [辅助关系研究](../research/auxiliary_relation_study.md)的讨论恢复点，尚未形成架构决定。

**回到本机先问：一折实验最终需要怎样的图？** 先描述结果应满足的性质，再讨论如何划分、
采样和构图。划分会改变节点度数、连通性和信息传播路径，可能本身就是论文要研究的变量。

以 CV2 的一个新药物为例。训练时它没有 DTI 监督。推理时如果允许它通过结构相似边连接
训练药物，它能获得哪些原来不可达的信息？如果训练时就允许这种连接，研究问题又如何变化？
据此讨论是否需要分别描述训练图、推理图和待预测关系，以及各组对照应共同保持哪些性质。

## 调研中最有用的反例

- **随机划分未必得到严格的暖启动图。** 复算 [DrugLAMP 的 BioSNAP random](https://github.com/Lzcstan/DrugLAMP/tree/d4f124bd276a20aec0d24676d79f13bd1939b219/datasets/biosnap/random)，
  按原始 SMILES 和蛋白质序列匹配，5,493 条测试记录中，双方都出现于训练监督的有 5,354 条，
  双方都具有训练正交互的仅 3,808 条。两种“已知”对低度节点研究的含义不同。
- **监督划分不能单独说明图的可见性。** [NASNet-DTI](https://github.com/Bo-Zhong-00/NASNet-DTI/blob/b96547f8cbb153b5af5772058ed9afc34e70ddb6/src/main.py#L65-L143)
  先传播再划分监督。[MOTIVE](https://github.com/carpenter-singh-lab/motive/blob/6e0f92cce3a38a73c9c7769bc21a29d40a1c0a1c/motive/base.py#L210-L243)
  分开传播边与监督边，并随阶段改变可见图。上述观察针对公开代码和数据，未复跑论文训练。
- **负采样时机有多种选择。** [EBD-DTI](https://github.com/LIUYellowBlack/EBD-DTI/blob/5eb0cfe27eba6a0700d5bb9fdcb532869e348e62/data_utils/cold_split.py#L75-L135)
  按实体角色过滤已有候选，再调整比例。[MOTIVE](https://github.com/carpenter-singh-lab/motive/blob/6e0f92cce3a38a73c9c7769bc21a29d40a1c0a1c/motive/sample_negatives.py#L20-L83)
  在批次内采样。逐样本对照仍需核对实际评价对象是否一致。

## 代码位置

`main` 在 `600476b` 已包含 C1–C7。[ADR-023](../../adr/023-layer-modes-scope-transitions-and-task-projections.md)
记录既有约束。分支 `codex/urgent-adapter-prototype` 保存 C8（构图与实体全集）和 C9（正负监督）
的未定型实现。C9 尚未保证同折训练与测试负例互斥及冷启动角色隔离，仅供流程试跑。
历史交付记录中的实现状态包含原型工作，不能据此认定相关功能已进入主线。

## 延伸阅读与实现索引

优先看 MOTIVE 的四种图对照，再对比 DTI-LM 和 EBD-DTI 如何接入相似邻居。以下是选读线索，
不代表各做法的普及程度。代码链接尽量固定到检查时的提交，未固定的分支可能变化。

### DTI 实践

| 论文 | 代码中值得核对的地方 |
|---|---|
| [MOTIVE，2024](https://arxiv.org/abs/2406.08649) | [训练传播边和监督边分离，留出实体影响同类边](https://github.com/carpenter-singh-lab/motive/blob/6e0f92cce3a38a73c9c7769bc21a29d40a1c0a1c/motive/split.py#L7-L52) |
| [DTI-LM，2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11520403/) | [按角色调整类别比例](https://github.com/compbiolabucf/DTI-LM/blob/ed71e811fab94a6eb844e2b1faa0d8edfe12b63b/utils/utils.py#L149-L183)，[批内构造相似图](https://github.com/compbiolabucf/DTI-LM/blob/ed71e811fab94a6eb844e2b1faa0d8edfe12b63b/module/GAT.py#L178-L224) |
| [EBD-DTI，2026 预印本](https://doi.org/10.64898/2026.07.14.738384) | [从训练正例构建缓存，预测时接入局部图](https://github.com/LIUYellowBlack/EBD-DTI/blob/5eb0cfe27eba6a0700d5bb9fdcb532869e348e62/train/train_e2e_cold_bridge.py#L719-L735) |
| [DrugLAMP，2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11629708/) | [直接读取预制标签表](https://github.com/Lzcstan/DrugLAMP/blob/d4f124bd276a20aec0d24676d79f13bd1939b219/main.py#L65-L88)，可用上文数据复算实体覆盖 |
| [NASNet-DTI，2025](https://academic.oup.com/bib/article/26/4/bbaf342/8203347) | [核对传播图中是否包含测试正例](https://github.com/Bo-Zhong-00/NASNet-DTI/blob/b96547f8cbb153b5af5772058ed9afc34e70ddb6/src/data_proc.py#L250-L308) |
| [SP-DTI，2025](https://academic.oup.com/bioinformatics/article/41/3/btaf011/7951882) | [外部划分入口仅取各表前两行](https://github.com/Steven51516/SP-DTI/blob/3f487a26eeb117711d9e9111ee7c44828fa194f4/run.py#L52-L54)，无法据此还原论文全量实验 |
| [CMA-DTI，2026](https://www.frontiersin.org/journals/bioinformatics/articles/10.3389/fbinf.2026.1861685/full) | [部分领域适应路径共用验证和测试数据](https://github.com/qinchi1/CMA-DTI/blob/379bca54e20c5dbac9ba4658ce9a899cbd010824/main.py#L124-L145)，具体论文运行配置待核 |

### 相邻任务

- PPI · [Bernett 等，2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10939362/) 与[数据构造](https://github.com/daisybio/data-leakage-ppi-prediction/blob/main/create_gold_standard.py)。相似性分组与负例端点度数控制。
- DDI · [ColdDDI，2026](https://arxiv.org/abs/2610.05590) 与[采样器](https://github.com/0217ljh/ColdDDI-NeurIPS2026/blob/1e5cd1b779d119333e8d1d51851ec13d97ca0125/coldddi/data/negatives.py#L141-L230)。实体角色隔离与负例互斥需分别检查。
- DTA · [LLMDTA，2025](https://doi.org/10.1109/TCBBIO.2025.3541634) 与[划分 notebook](https://github.com/Chris-Tang6/LLMDTA/blob/main/code_prepareEmb/_Split5FoldDataset.ipynb)。冷启动测试可以搭配随机验证。
- 推荐系统 · [ColdRec 工具库](https://github.com/YuanchenBei/ColdRec/blob/1108192665aca2cb94b3aeb5bfed29850874eb1c/data/split.py#L94-L125)。修正暖启动覆盖后，低度节点还剩多少？
- 时序图 · [TGB 2.0，2024](https://papers.nips.cc/paper/2024/file/fda026cf2423a01fcbcf1e1e43ee9a50-Paper-Datasets_and_Benchmarks_Track.pdf) 与[负例生成](https://github.com/shenyangHuang/TGB/blob/d25e8c1cd9e9a43b8ce01e55452a61e1ab219be7/tgb/linkproppred/thg_negative_generator.py#L181-L209)。候选和排除集依赖时间、来源与关系类型。
- 关系深度学习 · [RelGNN，2025](https://github.com/snap-stanford/RelGNN) 与[评估代码](https://github.com/snap-stanford/RelGNN/blob/cffdb8b54627e92c7dd112c1243dde739c90d35b/examples/relgnn_task_link_2tower.py#L88-L163)。按预测时刻限制邻居，在候选集合上做 Top-K 排名。

### 评估背景

- 场景定义可对照 [Pahikkala 等，2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4364066/)、[NRLMF，2016](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1004760) 与 [Validation guidelines，2024](https://doi.org/10.1080/17460441.2024.2430955)。
- 低度节点分析先看[实体正负比例偏差研究，2026](https://academic.oup.com/bib/article/27/4/bbag376/8733211)。另见 [图 DTI 综述](https://academic.oup.com/bib/article/27/4/bbag392/8737242) 与[拓扑深度学习评测综述](https://academic.oup.com/bib/article/27/4/bbag370/8732820)。
