# Diagnostics 指标迁移备忘

> 本文件记录从旧探索脚本中保留下来的诊断指标思想。旧脚本本身不再作为正式入口；可复用逻辑应逐步迁移到 `src/helixpipe/diagnostics/` 的 metrics、checks、plotting 或未来 task graph diagnostics 中。

---

## 来源

旧探索脚本：

- `src/helixpipe/analysis/scripts/analyze_interaction_store.py`
- `src/helixpipe/analysis/scripts/diagnostics_core.py`

处理原则：

- 沙盒入口不进入正式代码路径。
- 数学指标按优先级迁移为可测试 metric。
- 暂不成熟或 task-aware 的指标先记录，不放入默认 diagnostics pack。

---

## P1：优先迁移到 physical graph diagnostics

### Relation Degree Health

来源：旧 Task 1 `run_task1_symmetric_topology`

目标：按 `BaseRelation` 或未来 `EdgeType` 分组，分别统计 source side / target side 的度分布健康状态。

建议输出：

- relation / edge_type
- side：source、target 或 global
- node_type
- num_nodes
- mean_degree
- median_degree
- max_degree
- leaf_rate：degree = 1 的节点比例
- top_1pct_hub_dominance：top 1% 节点贡献的边端点比例
- degree_gini

价值：

- 比整体 degree summary 更能定位是哪一种关系造成 hub、叶子节点过多或信息集中。
- 对 PPI、DTI、similarity 等混合图尤其重要。

注意：

- 当前可以先基于 `RelationRecord.relation_type` 实现。
- `EdgeResolver` 出现后，应切到 `ResolvedEdge.edge_type` 视角。

### Multiplex Redundancy

来源：旧 Task 4 `run_task4_multiplex_redundancy`

目标：检测同一对节点之间是否被多种 relation / edge type 重复连接。

建议输出：

- total_unique_pairs
- redundant_pairs
- redundancy_rate
- top redundant pairs
- 每个 pair 的 relation_count / edge_type_count

价值：

- 帮助判断是否应该把多关系 collapse 成 edge attributes。
- 避免某些节点对因为多条平行关系在 GNN 中被过度强调。

注意：

- 无向关系需要先做 canonical pair；有向关系应保留方向。
- 短期基于 source_id、target_id、relation_type；长期基于 `ResolvedEdge`。

### Source Entropy Bias

来源：旧 Task 6 `run_task6_source_entropy_bias`

目标：按 relation / edge type 统计 source_dataset 的分布熵，识别某种关系是否被单一数据源垄断。

建议输出：

- relation / edge_type
- total_source_assignments
- num_sources
- normalized_entropy
- dominant_source
- dominant_source_ratio
- source count table

价值：

- 比整体 source_dataset distribution 更能说明数据来源偏差。
- 符合 HelixPipe 的 data-centric 定位：不只知道图有多少边，还要知道这些边从哪里来、是否被某个来源支配。

注意：

- `source_dataset` 中的 `a|b` 应 explode 后统计。
- 低熵不一定是错误，可能是数据语义决定的；默认应作为 warning candidate，而不是 error。

---

## P2：设计稳定后迁移

### Cross-Relation Node Overlap

来源：旧 Task 3 `run_task3_cross_relation_overlap`

目标：衡量同一 node type 在不同 relation / edge type 中的节点集合重叠。

建议输出：

- node_type
- relation_a
- relation_b
- intersection_count
- union_count
- jaccard
- coverage_a_in_b
- coverage_b_in_a

价值：

- 诊断多关系图是否真正连接在同一批节点上。
- 如果某些辅助关系与目标关系几乎没有节点重叠，可能对任务帮助有限，甚至只是增加噪声。

为什么不是 P1：

- 当前 physical diagnostics 还主要基于 `RelationRecord`。
- 这个指标更适合在 `EdgeResolver` 稳定后按 `ResolvedEdge.edge_type` 计算，否则容易把 base relation 与 task edge 语义混在一起。

---

## Experimental：先记录，不进默认 pack

### Forman-Ricci Bottleneck

来源：旧 Task 5 `run_task5_forman_ricci_bottlenecks`

目标：用近似 Forman-Ricci 曲率识别潜在 over-squashing bottleneck edge。

旧实现思路：

- 先用 `F_base = 4 - deg(u) - deg(v)` 快速扫描。
- 对同类型无向边用 triangle/common-neighbor 做修正。
- 根据阈值统计严重 bottleneck 比例。

价值：

- 有潜力帮助解释 GNN message passing 的结构性瓶颈。
- 对图过密、hub 过强或局部桥边很多的场景可能有研究价值。

为什么暂不迁移：

- 阈值和解释需要更严谨。
- 需要区分 directed / undirected、homogeneous / heterogeneous edge。
- 对大图可能较慢，应先作为 opt-in experimental metric。

---

## Task Graph Diagnostics：未来迁移

### Task-Aware CTDR

来源：旧 Task 7 `run_task7_task_aware_ctdr`

全称：Context-to-Target Density Ratio

目标：比较背景 context edges 与目标 prediction/evaluation edges 的数量比例。

建议输出：

- target_edges_count
- context_edges_count
- ctdr = context_edges_count / target_edges_count
- 按 fold / split 的 CTDR
- 按 node type 或 edge type 的 CTDR

价值：

- 诊断辅助边是否过度淹没目标任务边。
- 对 link prediction、cold-start、multi-relation GNN 尤其重要。

为什么属于 task graph diagnostics：

- 它需要 evaluation scope、target mask 或 task spec。
- 不应在 physical graph 阶段计算，否则缺少任务语义。

---

## 已由当前 diagnostics 覆盖或部分覆盖

### Global Connectivity / LCC

来源：旧 Task 2 `run_task2_global_lcc`

当前状态：已由 `relation_record_connectivity` 基本覆盖。

已覆盖内容：

- connected components 数量
- largest component size
- largest component ratio
- isolated nodes
- component sizes top table

后续可增强：

- 按 node_type 看 LCC 覆盖率。
- 按 relation / edge_type 做子图连通性。

### Overall Degree Summary

来源：旧 Task 1 的一部分。

当前状态：已由 `relation_record_degree_summary` 部分覆盖。

已覆盖内容：

- num_nodes_with_degree
- mean / median / max degree
- isolated_final_nodes
- degree_by_node
- degree_by_node_type

未覆盖内容：

- 按 relation 分组。
- source side / target side 分开。
- leaf rate、top-1% dominance、Gini。

### Overall Source Dataset Distribution

来源：旧 Task 6 的一部分。

当前状态：已由 `source_dataset_distribution` 部分覆盖。

已覆盖内容：

- source_dataset 全局分布。
- pipe-delimited multi-source explode。

未覆盖内容：

- 按 relation / edge_type 的 source entropy。
- dominant source warning。

---

## 旧脚本处置

旧脚本不再保留在 `src/helixpipe/analysis/scripts/` 中。原因：

- `analyze_interaction_store.py` 是探索入口，曾直接调用 pipeline 私有 stage，不适合作为长期 API。
- `diagnostics_core.py` 是指标原型库，但使用 logger 输出，不符合当前 `MetricResult -> DiagnosticReport -> renderer` 结构。
- 继续保留在 `src` 下容易让人误以为它们是正式入口。

后续如果需要重建命令行入口，应基于正式 diagnostics API 新建 CLI，而不是恢复旧脚本。
