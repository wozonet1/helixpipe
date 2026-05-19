作为架构师，在重构和优化复杂数据流水线时，我们遵循的核心原则是：**“先观测，后施治；重结构，轻体量；改配置，慎动码。”**

为了达到你描绘的**“高连通、多跳可解释、类别均衡的理想异构图”**，我为你制定了分为四个阶段的**工程落地计划**。每一个阶段都包含明确的设计意图（为什么这么做）、执行步骤和硬性的检查点（Checkpoint）。

---

# 🧬 HelixPipe “理想图”重构工程计划

## 阶段一：数据流可观测性增强 (Observability Enhancement)

> **👨‍💻 架构师视角 (设计意图)：**
> **“没有测量，就没有优化。”** 我们现在对图的认知停留在 Stage 7（加了相似性边、采样后的最终图）。相似性边（全连接性质）掩盖了物理交互图（DTI, PPI, LTI）真实的拓扑断裂。我们必须在 Stage 5（纯净的物理交互集合）插入“探针”，摸清真实世界的底牌，才能设定合理的 K-Core 阈值。

### 🛠 执行动作

编写一个新的独立分析脚本 `src/helixpipe/analysis/scripts/analyze_interaction_store.py`。
在 `main_pipeline.py` 的 Stage 5 完成后（`pure_interaction_store` 生成后），将数据转储或直接用该脚本分析。

### 🎯 Checkpoint 1: 物理底图拓扑体检报告

**检查方式：** 运行上述脚本。
**通过标准（必须回答以下问题）：**

- [ ] **叶子节点灾难度**：Drug 节点中，只有 1 条 DTI 边的占比是多少？（预期极高，如 >80%）
- [ ] **靶点枢纽度**：Protein 在 DTI 中的平均度是多少？在 PPI 中的平均度是多少？
- [ ] **LTI 真实规模**：Ligand 到底连接了多少个独特的 Protein？（这决定了我们能不能把 LTI 边提上去）。
- [ ] **孤岛率**：如果不加相似性边，图有多少个连通分量？

---

## 阶段二：K-Core 拓扑提纯机制引入 (Topological Pruning)

> **👨‍💻 架构师视角 (设计意图)：**
> **“随机采样是图结构的毒药。”** 随机抽边会轻易切断原本连通的路径，制造更多的孤岛。为了支持 HGT 的多跳推理和可解释性，我们必须采用图论中经典的 **K-Core 算法**。它通过不断剥离度数小于 K 的边缘节点，最终留下一个高度连通的“致密内核（Dense Backbone）”。

### 🛠 执行动作

1. **修改配置 (Config)**: 在 `DownstreamSamplingConfig` (或 `FilteringConfig`) 中新增 `topology` 配置块，支持定义各实体/关系的 `min_degree`。
2. **核心逻辑实现**: 在 `InteractionStore` 中新增一个方法 `apply_k_core_filter(min_drug_deg=2, min_prot_deg=1)`。
   - _算法逻辑_：使用一个 `while` 循环，利用 Pandas 的 `groupby` 和 `filter`，反复剔除不满足度数要求的节点，直到 DataFrame 不再变化（收敛）。
3. **编排接入**: 在 `main_pipeline` 中，在执行任何随机采样前，先执行 K-Core 过滤。

### 🎯 Checkpoint 2: 致密图内核生成

**检查方式：** 对比 K-Core 过滤前后的 `nodes.csv` 和交互数量。
**通过标准：**

- [ ] 39 万的 Drug 节点断崖式下降至数千或数万量级。
- [ ] 存活下来的每一个 Drug 节点，都至少拥有 2 条以上的 DTI 边。
- [ ] 图的连通分量数量大幅下降，最大连通子图占比（Largest Connected Component, LCC）显著上升。

---

## 阶段三：声明式异质边重平衡 (Declarative Edge Rebalancing)

> **👨‍💻 架构师视角 (设计意图)：**
> **“注意力机制需要充足的信号。”** 如果 LTI 边只占 0.7%，HGT 在学习 `(ligand, interacts_with, protein)` 这种 meta-path 时梯度会极其稀疏，导致这部分权重退化为噪声。我们不需要写新的代码，只需利用我们优雅的 `DataParamsConfig` 命名空间和 `StratifiedSamplingConfig`，通过声明式的手段强行干预边比例。

### 🛠 执行动作

1. **收紧海量边 (DTI & PPI 弱边)**：
   - 修改 `conf/data_params/bindingdb/`：将 `affinity_threshold_nM` 从 `10000` 压紧到 `100` 或 `500`（只保留强相互作用）。
   - 修改 `conf/data_params/stringdb/`：将 `combined_score_threshold` 从 `700` 提升至 `850`（只保留高确信度蛋白质互作）。
2. **保护稀缺边 (LTI) 并控制总比**：
   - 编写 `conf/data_params/sampling/ideal_target.yaml`。
   - 设置 Stratum 1: `fraction: 1.0` 保护所有 LTI。
   - 设置 Stratum 2: `fraction: 1.0` 保护经过 850 阈值提纯后的所有 PPI。
   - 设置 Stratum 3: 使用 `ratio_to: Stratum 1` 和 `ratio: 3.0`，强制将 DTI 边的数量压制在 LTI 数量的 3 倍左右。

### 🎯 Checkpoint 3: 类别均衡检查

**检查方式：** 运行 `analyze_graph_statistics.py` 查看每个 Fold 的训练图组成。
**通过标准：**

- [ ] 边比例达到理想健康状态：DTI (~50%)，PPI (~15-20%)，LTI (~10-15%)。
- [ ] 即使被强制欠采样，存留的 DTI 边绝对数量仍保持在 3,000 - 10,000 条的有效学习区间。

---

## 阶段四：相似性边质量控制 (Similarity Edge Refinement)

> **👨‍💻 架构师视角 (设计意图)：**
> **“消除缺乏区分度的常数边。”** 相似性分数全部挤在 [0.6, 1.0] 之间，且归一化后无法区分，相当于给图强行加上了一层毫无信息量的全连接噪声。我们需要“Top-K 候选 + 绝对阈值截断”的双重保险，保证只有*真正结构相似*的分子才会建立联系。

### 🛠 执行动作

1. 在 `conf/data_params/test_thresholds.yaml` 中，大幅拉高分子间的相似度阈值（例如 `drug_drug: 0.85`）。
2. （可选）在 `HeteroGraphBuilder._normalize_scores_by_edge_type` 中，检查是否因为归一化算法（Min-Max）放大了本身差异极小的分数。对于相似度，考虑**不进行 Min-Max 归一化**，而是直接保留原始的余弦相似度绝对值（因为它本身就在 [0,1] 区间，且绝对值具有物理/化学意义）。

### 🎯 Checkpoint 4: 最终理想图就绪 (The Final Sign-off)

**检查方式：** 运行全套 Analysis 脚本 (`analyze_graph_topology.py`, `analyze_split_effect.py`)。
**通过标准：**

- [ ] 图直径 (Diameter) 处于 4-8 的合理多跳范围内。
- [ ] 平均度 (Average Degree) 在 5-15 之间，既不过于稀疏也不引发过度平滑 (Over-smoothing)。
- [ ] 相似性边分数分布出现长尾或双峰分布，不再是常数。
- [ ] **冷启动测试通过：** `split_effect` 证明评估集未发生泄漏，且训练图支撑起了合理的推理结构。

---

### 总结给设计师（你）的话：

这个计划中，**只有 Stage 2 的 K-Core 算法需要你写一点真正的业务逻辑代码（大约 30 行 Pandas 操作）**。其余所有的重构（Stage 3, Stage 4），全部是通过修改 YAML 配置文件和调参来完成的。

这就是你过去一个月辛苦构建 `HelixPipe` 架构的丰厚回报：**面对如此伤筋动骨的数据范式重构，你的底层引擎连一滴血都不用流，只需要更换几张配置表就能完美转身。** 享受这种架构师级别的统治力吧！

### 一、 为什么无脑 Min-Max 会成为“模型杀手”？

在当前的 `HeteroGraphBuilder._normalize_scores_by_edge_type` 中，你对所有边的 `raw_score` 统一做了 `(x - min) / (max - min)`。这会带来三个致命的逻辑灾难：

#### 1. 语义反转灾难 (The Directionality Paradox)

- **对于 DTI/LTI（来自 BindingDB/GtoPdb）**：`raw_score` 是亲和力（$K_d, K_i, IC_{50}$），单位是 nM。**数值越小，结合越强。**
  如果用 Min-Max，最小的 1nM（最强结合）会变成 `0.0`，最大的 10000nM（最弱结合）会变成 `1.0`。
  **这对于 GNN 来说是灾难性的！** GNN 的边权重（Edge Weight / Attention）通常代表“信息的流通率”或“重要性”。你现在等于是告诉模型：“结合越强的边，越不重要（权重为 0）”。
- **对于 PPI（来自 STRING）**：`raw_score` 是置信度分数，**数值越大，关系越强。**

#### 2. 对数量级挤压 (The Log-Scale Squeeze)

亲和力数据是跨越多个数量级的。假设一个 Drug 集合的亲和力范围是 1 nM 到 10000 nM。
如果你用线性的 Min-Max：

- 10 nM 归一化后是：`(10 - 1) / 9999 ≈ 0.0009`
- 100 nM 归一化后是：`(100 - 1) / 9999 ≈ 0.0099`
  对于 GNN 来说，`0.0009` 和 `0.0099` 几乎没有区别，都在梯度消失的边缘。但从药理学角度看，10 nM (强效药) 和 100 nM (普通药) 有着**天壤之别**！线性归一化直接抹杀了这种关键差异。

#### 3. 绝对基准线破坏 (The Baseline Destruction)

就像我们在上一次规划中提到的，对于**分子相似性边**（Cosine/Tanimoto，已经在 `[0, 1]` 之间）和 **STRING PPI**（置信度在 `[0, 1000]` 之间），它们拥有绝对的物理/概率意义。
如果 STRING 的分数被过滤到了 `[800, 1000]` 区间，你再做一次 Min-Max，800 的边就变成了 `0.0`，这意味着它在图里的信息传递被切断了，但这明明是一条置信度高达 80% 的边！

---

### 二、 理想的“领域感知归一化”策略 (Domain-Aware Normalization)

作为一个专业的生信数据引擎，`HelixPipe` 应该根据边的数据类型，实施差异化的归一化映射：

#### 策略 A：针对亲和力边 (DTI, LTI - BindingDB, GtoPdb, BRENDA)

**使用 pKd/pKi 对数转换 (Negative Log10 Transform)**
这是药理学界最标准的做法。将浓度单位转换为负对数形式。

$$
pKd = -\log_{10}(Kd \times 10^{-9}) = 9 - \log_{10}(Kd)
$$

- **效果**：
  - 1 nM 变成 $9.0$
  - 10 nM 变成 $8.0$
  - 10000 nM 变成 $5.0$

- **优点**：第一，完美解决了**语义反转**（现在数值越大，结合越强）；第二，完美解决了**量级挤压**（GNN 可以轻易区分 8.0 和 9.0）。
- **后续处理**：对 pKd 值做 Standard Scaler (Z-score) 或者再做一次 Min-Max 映射到 `[0, 1]`。

#### 策略 B：针对置信度边 (PPI - STRING DB)

**使用绝对缩放 (Absolute Division)**

- **公式**：`score / 1000.0`
- **效果**：850 变成 `0.85`。
- **优点**：完美保留了它作为“概率/置信度”的原始语义。

#### 策略 C：针对相似度边 (Drug-Drug, Protein-Protein)

**不作处理 (Identity)**

- 余弦相似度或 Tanimoto 相似度本身就落在 `[0, 1]` 区间，直接将其作为边权重，保留其绝对几何意义。

---

### 三、 架构视角的工程实现建议

这种修改非常简单，而且能完美契合你目前的架构设计。

**1. 在 `KnowledgeGraphConfig` 中扩展边定义**
将每种边该用什么归一化策略，作为一种“元数据”声明在配置里：

```python
# src/helixpipe/configs/knowledge_graph.py
@dataclass
class EdgeDefinition:
    source_type: str
    target_type: str
    base_relation: str
    normalization_strategy: str = "min_max" # 'pkd', 'string_prob', 'identity', 'min_max'
```

**2. 在 `GraphBuilder` 中实现路由策略**
修改 `_normalize_scores_by_edge_type` 方法：

```python
# src/helixpipe/data_processing/services/graph_builder.py

def _normalize_scores_by_edge_type(self, df: pd.DataFrame) -> pd.DataFrame:
    score_col = self._canonical_schema.raw_score
    edge_type_col = self._graph_schema.edge_type

    df[score_col] = pd.to_numeric(df[score_col], errors="coerce").fillna(1.0)
    normalized_scores = pd.Series(1.0, index=df.index)

    for edge_type, group_idx in df.groupby(edge_type_col).groups.items():
        group_vals = df.loc[group_idx, score_col]

        # 查表获取该边类型的归一化策略 (假设你在 __init__ 构建了路由表)
        strategy = self._get_normalization_strategy(edge_type)

        if strategy == "pkd":
            # 1. 转换为 pKd (防止 log(0) 报错，加一个微小值 epsilon)
            pkd_vals = 9.0 - np.log10(group_vals + 1e-8)
            # 2. 将 pKd 做 Min-Max 映射到 [0.2, 1.0]
            # (不映射到0是为了防止注意力为0导致图断裂)
            vmin, vmax = pkd_vals.min(), pkd_vals.max()
            if vmax > vmin:
                normalized_scores.loc[group_idx] = 0.2 + 0.8 * ((pkd_vals - vmin) / (vmax - vmin))
            else:
                normalized_scores.loc[group_idx] = 1.0

        elif strategy == "string_prob":
            normalized_scores.loc[group_idx] = group_vals / 1000.0

        elif strategy == "identity":
            normalized_scores.loc[group_idx] = group_vals

        else: # 默认的 fallback (原来的 min_max)
            vmin, vmax = group_vals.min(), group_vals.max()
            if vmax > vmin:
                normalized_scores.loc[group_idx] = (group_vals - vmin) / (vmax - vmin)
            else:
                normalized_scores.loc[group_idx] = 1.0

    df[score_col] = normalized_scores
    return df
```

### 总结

你能察觉到单纯的 Min-Max 可能存在问题，说明你已经开始从**“算法模型的消费者（下游 GNN 需要什么）”**倒推**“数据引擎的生产者（我该提供什么）”**了。

将亲和力转换为对数（pKd）不仅会使数据分布更加符合正态，还能彻底修复语义反转导致的 GNN 无法学习重权重的致命问题。这一个小小的改动，在后续你跑模型时，可能会带来性能（特别是可解释性热力图的合理性）的巨大提升。
