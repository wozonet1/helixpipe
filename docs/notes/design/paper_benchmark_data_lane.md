# 论文 DTI benchmark 数据通道

> 2026-12-21 适用范围更新。本阶段优先级见[科研计划](../research/auxiliary_relation_study.md)。
> 保留数据来源、角色划分、泄漏检查与发布验证要求。当前先做 CV1、CV2，数据集可调整。
> 以下三数据集、CV3、完整导出器集合及 P0–P5 顺序属于原基准交付方案，不作为本阶段验收清单。
> 长期语义边界仍由 ADR-014、ADR-023、ADR-035、ADR-036 与 ADR-037 主导。

## 原基准交付范围（2026-09-06）

本轮论文数据通道覆盖 BindingDB、BioSNAP 与 DrugBank，并以 CV1、CV2、CV3 为目标协议。模型训练与
调参留在外部 baseline / model worktree；HelixPipe 的责任是生成所有模型共同消费、可追溯的任务输入。

BioSNAP 与 DrugBank 当前输入不是直接数据库原始记录，而是 NASNet-style 已处理 benchmark task
snapshot：

- BioSNAP：`_data/sources/biosnap/raw/full.csv`，SHA-256 为
  `b0155eb273f0ceea2b883c2eb66108365e679c1d66c96cef413133257f991585`；
- DrugBank：`_data/sources/DrugBank/raw/full.csv`，SHA-256 为
  `a225ae8fd9ddee52f3059267903def33aaeb34adb2108a7f5996f03842739b7a`。

二者均使用 `Y == 1` 作为本次实验的 positive source snapshot；已有 `Y == 0` 行不作为权威负例或
直接导出的监督标签。每个协议的负例由 HelixPipe 上游统一产生、记录并冻结。

这一定义只说明本轮 experiment input 的来源与角色，不声称已从原始 DrugBank / BioSNAP 数据库重新
编译，也不替代未来的来源级 mapping 或 provenance 设计。

## 已保留边界

- HelixPipe 拥有 split、fold identity、negative sampling、leakage policy、model-visible graph、node
  mapping 与 release manifest；baseline/exporter 不重新决定这些实验条件。
- 每个 exporter 只将已提交的 nodes、features、train graph 与命名 target pairs 投影为模型原生布局。
  不建立一个要求所有模型共用的物理文件 schema。
- NASNet exporter v1 仍是第一个端到端验收切片；它的 delivery plan 不因本文自动变成完整 benchmark
  实现。
- 表达式树、完整 Computation checkpoint、研究子图系统、最终 Result storage 与公共 exporter API
  都不阻断本轮论文数据通道。

## 交付路线

### P0：固定基础实验坐标

为首个正式 release 明确一套基础 feature recipe、基础 negative-sampling policy、fold count、seed
派生和 validation 使用规则。feature variant 或启发式 negative policy 必须形成新的 release
coordinate，不原地覆盖基础 release。

### P1：三个 source snapshot 的 ingress

1. BindingDB 保持当前 source-facing processor 路径。
2. 新增 BioSNAP 与 DrugBank 的 source-facing processor、配置与测试。
3. 对 snapshot 中的 SMILES 与 protein sequence 建立可稳定复现的 source-native entity identity，并
   明确其与 PubChem / UniProt identity 的关系或暂不等同的边界。
4. 保存 source hash、positive predicate、输入行数、去重规则和因 validation 拒绝的记录。

P1 的目标是得到三个可重跑的 positive source snapshot，而不是复用历史 `nodes.csv` 或 local-ID
artifact 作为 identity 依据。

### P2：共同 task assignment

一次 assignment 联合确定 CV1、CV2、CV3 中正例与负例的 train / validation / test role。它至少要
保证：

- CV1 的 pair-level fold；
- CV2 的 drug role 与 CV3 的 protein role；
- 同一 fold 的 train/test negative pair 互斥；
- negative pair 与完整 positive source snapshot 互斥；
- candidate population、ratio、uniqueness 范围、overlap policy、seed 派生和 fold coordinate 可记录。

在 P2 完成前，只允许 smoke，不冻结论文指标。

### P3：论文 release 与 QA

每个 `dataset × protocol × feature recipe × negative-sampling policy` release 保存或引用：

- source snapshot hash 与 positive predicate；
- 完整 resolved config、代码 revision、环境与运行命令；
- fold-local typed train graph、完整 node universe、features 与可逆 local-ID mapping；
- train / validation / test labeled pairs；
- split / sampling contract、preflight 和 QA 结果；
- artifact hashes。

同一 release 必须可确定性重建；失败、缺失或不满足 contract 的输入不得以 warning 形式进入正式模型
实验。

### P4：薄 exporter family

- NASNet-DTI 与 iGRLDTI：优先消费外部 fold directory。
- R-GCN、HGT、HAN 等图模型：消费同一 fold 的 typed graph、node features 与 labeled pairs。
- DeepDTA、MolTrans、DrugBAN 等 pair model：分别写出 SMILES、protein sequence 与同一 assignment
  的模型原生 pair tables。

这些 exporter 可以共享 contract checking、ID encoding、dtype normalization 与 manifest mechanics，
但各自保留原生物理格式。

### P5：逐层冻结

按下列顺序扩大，不把一个模型的格式问题扩散为上游实验语义：

1. BindingDB × CV1 × NASNet 通过 preflight、validate-only 与 smoke；
2. 三数据集 × CV1 的 source / assignment / release QA；
3. 三数据集 × CV1/CV2/CV3 的 release QA；
4. NASNet、iGRLDTI、R-GCN / HGT 与 pair-model exporter 的真实消费者验证；
5. 冻结论文数据 release，再在外部 worktree 运行正式模型矩阵。

## 与现有 v1 计划的关系

[`Baseline Exporter Frame v1 快速交付计划`](../delivery/baseline_exporter_v1_delivery_plan.md) 是 P5 的
第一个 NASNet 验收切片，并继续拥有 legacy mapping、Provided / Required satisfaction 与 closed
Projection 的 v1 实现顺序。本笔记拥有论文数据通道的 dataset / protocol / release matrix；两者均不
固定最终公共结果或 exporter API。

## 本轮尚未记录为决定的内容

- source-native identity 的具体 encoding、hash、mapping 或最终 ontology route；
- 基础 negative-sampling policy、启发式 policy、跨 fold overlap policy 与 validation policy；
- feature recipe、feature variants 与各模型的正式比较矩阵；
- release manifest 的最终 schema、storage layout 与 public API；
- 原始 DrugBank / BioSNAP 数据库的重新下载、来源级 mapping 和完整 provenance。
