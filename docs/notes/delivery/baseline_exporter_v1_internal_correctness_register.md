# Baseline Exporter v1 内部正确性修复清单

> 2026-08-20 的原型检查记录，包含未合入 main 的 C8、C9。
> 范围：真实 Provided results 重新生成前，HelixPipe producer、task assignment 与
> materialization 已确认的正确性问题。

## 文件责任

本文件是当前内部正确性问题及其交付状态的唯一清单。它不建立新的架构语义，也不固定最终
`PipelineResult`、manifest schema、producer API 或 storage binding。

- 执行阶段与先后顺序仍由
  [`baseline_exporter_v1_delivery_plan.md`](baseline_exporter_v1_delivery_plan.md) 负责；
- 已经完成的修改、临时边界与测试证据由
  [`baseline_exporter_v1_implementation_report.md`](baseline_exporter_v1_implementation_report.md)
  负责；
- ADR-014 与 ADR-023 继续拥有 split、negative sampling、fold assignment 与 leakage 的科研语义。

状态含义：

- **已闭合：** 当前 v1 已有直接实现和验证证据；
- **v1 临时闭合：** 当前交付已建立足够的内部载体，但最终公共对象或接口仍延后；
- **阻断：** 重新生成正式 CV1/CV2/CV3 Provided results 前必须解决；
- **延后：** 当前不得伪造对应保证，但不是本次真实重跑的硬阻断。

## 当前阻断：负样本必须服从共同 task assignment

当前 `LabelGenerator` 已经能够为 train / test 生成显式 0/1 labels，并保证已配置 ratio、fold seed、
split 内唯一与足量，同时排除采样前完整权威正例。但 train 与 test 仍分别从同一个全局
`evaluation_scope` 候选池独立采样，没有由共同 assignment 联合保证 role 与 cold-start 约束。

已经确认的正确性要求是：

1. 同一 fold 内，train 与 test 的完整 pair identity 必须互斥；同一个 negative pair 不得同时进入
   两个角色。
2. CV2 中，train negative 的 drug 必须属于该 fold 的 train drug population，test negative 的 drug
   必须属于 held-out test drug population。
3. CV3 中，对 target / protein 施加与 CV2 对称的 role-aware population 约束。
4. 普通 K-fold 的多个 test folds 是否必须形成一个固定负样本总体上的互斥 partition，以及不同
   fold 之间允许哪些 negative overlap，仍需在正式协议声明时明确；当前不把偶然实现提升为决定。
5. 最终 resolved negative-sampling contract 至少需要绑定候选 population、排除总体、ratio、
   uniqueness 范围、overlap policy、seed 派生与 fold / protocol coordinate。是否立即拆成独立
   producer class 或最终 Computation API 仍然延后。

在这一阻断闭合前，可以使用当前实现做机械 smoke，但不得把重新生成的 CV1/CV2/CV3 指标冻结为
正式 benchmark 结果。

## 从原 delivery plan 迁出的修复项目

### P0：可信 Provided results 的物化与身份

1. **同一物化目录混入不同 run — 已闭合。** Producer 开始时撤销旧 completion manifest，并通过
   文件锁、failed state 和完整产物检查防止部分覆盖被误认成成功运行。
2. **Feature 只有数量检查，没有节点顺序身份 — 已闭合。** Feature metadata 已保存并校验可复算的
   LogicID row order fingerprint。
3. **`slice_embeddings()` 依赖隐式连续区间 — 已闭合。** Feature slicing 已改为消费显式
   LogicID-to-row binding，并有非连续 ID 回归测试。
4. **Fold graph 没有保存完整 GraphView entity universe — 已闭合。** 每个 fold 已额外物化
   committed DTI entity-universe companion，合法孤立 task entities 不再因没有训练边而消失。
5. **Fold 输出不是可联合定位的结果 — v1 临时闭合。** Run completion manifest 当前以 run ID、
   training definition、resolved split plan 和逐文件 SHA-256 绑定 nodes、features、各 fold graph 与
   labels。它只是内部完整性载体，不是最终 Result coordinate 或可搬迁 release manifest。
6. **缺少主 NASNet 所需的 committed graph — 已闭合。** 上游从 train-positive DTI targets 形成
   `committed_dti` companion；旧 mixed graph 保留，exporter 不负责临时过滤关系。

### P1：任务 labels 与 negative sampling

7. **Train targets 只有正样本 — 已闭合。** Train / test 均写出显式 `{source, target, label}`，并
   使用同一个已配置 `negative_sampling_ratio`。
8. **负采样缺少独立、可追溯的 producer contract — 阻断。** 当前最紧迫的缺口是上节记录的
   role-aware population、同 fold 互斥与共同 assignment；最终 producer / Computation 形态仍延后。
9. **负样本排除总体过窄 — 已闭合。** Collision exclusion 已改为采样前完整
   `pure_interaction_store` 中的权威正例总体。
10. **负采样不保证唯一和足量 — 已闭合。** Split 内以集合保证唯一，候选容量不足或最终数量不足时
    hard fail，不再静默改变正负比例。

### P1：图关系覆盖、验证与 provenance

11. **Train target 到 committed graph 的覆盖不闭合 — 已闭合。** Ontology route、relation flag、
    endpoint mapping 或 required train-positive coverage 不成立时，物化完成前直接失败。
12. **Resolved relation 解释仍主要封装在 GraphBuilder — v1 临时闭合。** 当前 committed DTI
    companion 直接从 split producer 的 train-positive targets 形成，并以 coverage gate 建立所需
    等价证据；本批次不扩张为完整通用 `EdgeResolver` 重构。
13. **QA 对 labels 与完整图总体的解释过时 — 已闭合。** QA 已按显式 label 检查 positive leakage，
    并覆盖所有 folds、feature row identity、完整 entity universe、孤立节点和 completion hashes。
14. **跨阶段逐 relation 追踪仍不稳定 — 延后。** 稳定 record identity 与全部 data-affecting
    Components 的 `AuditFact` 覆盖仍属于全局 implementation gap。v1 不声称拥有该粒度的完整
    provenance；若 exporter contract 需要逐 relation 证明，再重新评估是否升级为硬阻断。

## 真实重跑准入

重新生成并冻结正式 Provided results 前至少需要：

1. 闭合上述 negative-sampling task assignment 阻断；
2. 用当前 producer 重新生成全部目标 folds，而不是复用缺少 row identity 与 completion manifest 的
   历史目录；
3. 通过 delivery plan Checkpoint C 的 preflight hard gates；
4. 将本文件中的已闭合状态与 implementation report 中的实际测试证据核对一致。
