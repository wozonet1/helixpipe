# Baseline 导出与适配原则

> 本文档记录 HelixPipe 与 NASNet-DTI、DrugBAN、MolTrans、DeepDTA 等外部 baseline 的职责边界。核心原则：HelixPipe 固化研究对象与评估协议，baseline adapter 只做格式翻译，不做实验协议决策。

---

## 总原则

HelixPipe 应负责定义和产出“同一个实验对象”：

- 节点身份、节点类型和节点 ID 映射。
- 正样本、负样本和 label edge。
- CV1 / CV2 / CV3 / custom split。
- train / val / test fold 身份。
- cold-drug / cold-target 泄漏控制。
- train graph 与 label edge 的分离。
- split manifest、导出 manifest 和 audit / diagnostics 记录。

Baseline 只负责在给定输入上训练和预测：

- 读取 HelixPipe 导出的数据目录和 fold 目录。
- 构建模型需要的张量、token、图或 pair features。
- 训练、验证、早停和测试。
- 输出 fold-level metrics、summary 和模型日志。

换句话说：

```text
HelixPipe 负责研究对象与评估协议。
Baseline 负责模型计算。
Baseline adapter 只做格式翻译。
```

---

## Baseline 不应重新决定的内容

为保证公平性和可复现性，baseline 侧不应重新执行以下决策：

- 重新划分 CV1 / CV2 / CV3。
- 重新做负采样。
- 重新决定 cold drug / cold target 轴。
- 重新过滤泄漏边。
- 重新映射 node ID。
- 重新从原始生物数据构图。
- 重新定义 train graph / val label / test label 的边界。
- 自行从 train 中切 validation set，除非 HelixPipe 明确导出这种协议。

其中负样本协议尤其重要。DTI 任务中，不同负样本集合会直接改变指标，因此主表实验中的所有 baseline 应消费同一批 HelixPipe 生成的 negative pairs。

---

## 统一的是 fold identity，不是文件格式

不要追求一个所有 baseline 都直接读取的万能文件格式。不同 baseline 对输入的要求不同：

- DrugBAN / MolTrans / DeepDTA 更接近 pair-level CSV、SMILES、protein sequence 或 tokenized input。
- NASNet-DTI 需要 NASNet-style 节点编号、节点特征矩阵和 graph edge CSV。
- iGRLDTI / graph baseline 可能需要 fold train graph。
- controlled HGNN 或后续自研模型可以直接读取 PyG HeteroData 或 HelixPipe graph CSV。

因此更稳的结构是：

```text
exports/
  drugban/
  moltrans/
  deepdta/
  nasnet/
  igrldti/
  pyg_hetero/
```

这些目录可以有不同文件布局，但必须来自同一套：

- split manifest。
- fold identity。
- negative pool。
- node mapping。
- train graph / label edge 定义。

---

## Fold 目录最小契约

每个 fold 至少应有：

```text
fold_1/
  train_pairs.csv
  val_pairs.csv
  test_pairs.csv
  train_graph_edges.csv
```

`train_pairs.csv`、`val_pairs.csv`、`test_pairs.csv` 的最小格式：

```text
source,target,label
0,1234,1
5,2048,0
```

如果 baseline 需要原始 ID、SMILES、protein sequence 或额外元信息，应由对应 exporter 补充列或生成 baseline-specific 文件，但样本身份仍应来自同一套 fold。

`train_graph_edges.csv` 的最小格式：

```text
source,target
0,1234
7,2000
```

如果 baseline 需要 edge type、score 或 provenance，可扩展为：

```text
source,target,edge_type,score,source_dataset
```

`val_pairs.csv` 应由 HelixPipe 统一产出。很多深度模型需要 validation set 选择 best epoch 或 early stopping；如果 baseline 自行从 train 中切分 validation，会破坏统一评估协议。

---

## Manifest 建议字段

每次导出应包含 manifest。baseline 不一定消费全部字段，但应尽量在日志中打印或保留。

```json
{
  "dataset": "bindingdb",
  "split_protocol": "cv2",
  "entity_split_axis": "drug",
  "folds": 10,
  "seed": 42,
  "node_id_space": "helixpipe_export_local",
  "node_order": ["drug", "protein"],
  "label_edge_type": "drug_protein_interaction",
  "positive_source": "helixpipe_task_labels",
  "negative_source": "helixpipe_generated",
  "negative_sampling": "helixpipe_generated",
  "train_graph_excludes": ["val_label", "test_label"],
  "leakage_policy": "strict",
  "exporter": "nasnet_csv_v1",
  "helixpipe_version": "...",
  "created_at": "..."
}
```

对 NASNet-DTI 这类要求 drug 节点排在 protein 节点之前的 baseline，manifest 应明确：

```json
{
  "node_order": ["drug", "protein"],
  "drug_num": 14643,
  "protein_num": 2623
}
```

---

## Baseline 侧推荐接口

Baseline 侧接口应尽量薄：

```text
--dataset-dir <path>
--fold-dir <path>
--output-dir <path>
--run-name <name>
--seed <int>
--device <cpu|cuda>
```

其中：

- `--dataset-dir` 读取 HelixPipe 导出的 baseline-specific 数据目录。
- `--fold-dir` 读取 HelixPipe 生成的 fold 文件；默认可为 `<dataset-dir>/folds`。
- `--run-name` 或 `--experiment-id` 用于对齐输出目录、日志、结果表和 manifest。

最小适配逻辑：

```text
if external fold dir is provided:
    load train / val / test pairs from HelixPipe fold files
else:
    use original baseline split only for reproduction comparison or debugging
```

---

## NASNet-DTI 特例

NASNet-DTI 的格式较朴素，HelixPipe 可以导出：

```text
Allnode_DrPr.csv
AllNodeAttribute_DrPr.csv
DrPrNum_DrPr.csv
AllNegative_DrPr.csv
drug_prot_edge.csv
drug_edge.csv
prot_edge.csv
num.pkl
folds/
  split_manifest.json
  fold_1/
    train_pairs.csv
    val_pairs.csv
    test_pairs.csv
    train_graph_edges.csv
```

短期可以先导出 NASNet 原始目录格式，让其原 runner 跑通 CV1 / CV2 / CV3。严谨实验应进一步让 NASNet 读取 HelixPipe 的 fold 目录，而不是让 NASNet 自己重新 split 或重新负采样。

---

## 实现优先级

1. 明确 CV1 / CV2 / CV3 preset，并由 HelixPipe 产出统一 split manifest。
2. 统一产出 train / val / test pairs 和 train graph。
3. 实现 NASNet-DTI exporter，优先保证 `--validate-only` 和一次 smoke run 能通过。
4. 给 NASNet-DTI 加外部 fold 读取薄入口，避免其内部重新 split。
5. 再逐步增加 DrugBAN、MolTrans、DeepDTA、iGRLDTI 等 baseline-specific exporter。

