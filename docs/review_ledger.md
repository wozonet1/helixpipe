# Review Ledger

> 工作台文件：用于跟踪当前 diff 审查主线和临时停车场。稳定结论应沉淀到
> `docs/glossary.md`、`docs/project_structure.md` 或 `docs/current_week_plan.md`；
> 本文件可以在一轮工作完成后清空或归档。

## 当前审查

- 范围：`audit-view` worktree 中围绕 entity validation component 化、
  services 分层整理，以及 `validate_entities` step audit 的改动。
- 最近验证命令：

```text
env PYTHONPATH=src /e/zhucj/envs/nasnet-gnn/bin/python -m pytest tests/data_processing/services/test_entity_validator.py tests/data_processing/services/test_molecules_by_properties.py tests/data_processing/services/test_id_validation_service.py tests/diagnostics/test_audit.py tests/pipelines/test_main_pipeline.py
```

- 当前状态：目标测试通过；用户已审过最新的 physical graph audit context helper 改动。
  最近一次结果为 32 passed, 28 warnings。

## 主线检查清单

- [ ] 行为是否改变
- [ ] 抽象边界是否合理
- [ ] audit ownership 是否合理
- [ ] 测试是否覆盖关键契约
- [ ] 命名 / 文档是否一致

## 待检查文件

文档：

- [ ] [AGENTS.md](../AGENTS.md)
- [ ] [docs/glossary.md](glossary.md)
- [ ] [docs/project_structure.md](project_structure.md)
- [ ] [docs/research_positioning.md](research_positioning.md)
- [ ] [docs/review_ledger.md](review_ledger.md)

源码：

- [ ] [src/helixpipe/configs/graph_ontology.py](../src/helixpipe/configs/graph_ontology.py)
- [ ] [src/helixpipe/configs/knowledge_graph.py](../src/helixpipe/configs/knowledge_graph.py)
- [ ] [src/helixpipe/configs/register_schemas.py](../src/helixpipe/configs/register_schemas.py)
- [ ] [src/helixpipe/data_processing/services/__init__.py](../src/helixpipe/data_processing/services/__init__.py)
- [ ] [src/helixpipe/data_processing/services/capabilities/__init__.py](../src/helixpipe/data_processing/services/capabilities/__init__.py)
- [ ] [src/helixpipe/data_processing/services/capabilities/id_validation.py](../src/helixpipe/data_processing/services/capabilities/id_validation.py)
- [ ] [src/helixpipe/data_processing/services/capabilities/molecular_properties.py](../src/helixpipe/data_processing/services/capabilities/molecular_properties.py)
- [ ] [src/helixpipe/data_processing/services/capabilities/structure_validation.py](../src/helixpipe/data_processing/services/capabilities/structure_validation.py)
- [ ] [src/helixpipe/data_processing/services/components/__init__.py](../src/helixpipe/data_processing/services/components/__init__.py)
- [ ] [src/helixpipe/data_processing/services/components/entity_validation.py](../src/helixpipe/data_processing/services/components/entity_validation.py)
- [ ] [src/helixpipe/data_processing/services/entity_validator.py](../src/helixpipe/data_processing/services/entity_validator.py)
- [ ] [src/helixpipe/data_processing/services/filter.py](../src/helixpipe/data_processing/services/filter.py)
- [ ] [src/helixpipe/data_processing/services/graph_builder.py](../src/helixpipe/data_processing/services/graph_builder.py)
- [ ] [src/helixpipe/data_processing/services/id_mapper.py](../src/helixpipe/data_processing/services/id_mapper.py)
- [ ] [src/helixpipe/data_processing/services/id_validation_service.py](../src/helixpipe/data_processing/services/id_validation_service.py)
- [ ] [src/helixpipe/data_processing/services/purifiers.py](../src/helixpipe/data_processing/services/purifiers.py)
- [ ] [src/helixpipe/pipelines/compilation/__init__.py](../src/helixpipe/pipelines/compilation/__init__.py)
- [ ] [src/helixpipe/pipelines/compilation/physical_graph_audit.py](../src/helixpipe/pipelines/compilation/physical_graph_audit.py)
- [ ] [src/helixpipe/pipelines/compilation/physical_graph_pipeline.py](../src/helixpipe/pipelines/compilation/physical_graph_pipeline.py)
- [ ] [src/helixpipe/pipelines/main_pipeline.py](../src/helixpipe/pipelines/main_pipeline.py)

测试：

- [ ] [tests/data_processing/services/test_entity_validator.py](../tests/data_processing/services/test_entity_validator.py)
- [ ] [tests/data_processing/services/test_id_validation_service.py](../tests/data_processing/services/test_id_validation_service.py)
- [ ] [tests/data_processing/services/test_molecules_by_properties.py](../tests/data_processing/services/test_molecules_by_properties.py)
- [ ] [tests/live_api/test_uniprot_service_liveness.py](../tests/live_api/test_uniprot_service_liveness.py)
- [ ] [tests/pipelines/test_main_pipeline.py](../tests/pipelines/test_main_pipeline.py)

## 已审结论

- [x] `MoleculeEntityValidator` / `ProteinEntityValidator` 拆成同一个 component
  module 内的两个对象是可接受的。
- [x] `data` / `audit_summary` result 契约已接受为轻量字段约定，暂不要求统一
  base class。
- [x] Physical graph 的 `validate_entities` context fallback 应使用 package-local
  audit policy helper，不应在 step 中内联构造 `AuditPipelineContext`，也不应从
  pipeline 反向 import。
- [x] `validate_entities` 的 molecule / protein 分派应读取
  `knowledge_graph.node_ontology` 的 category，而不是在 step 中维护手写类型名单。
- [x] 原 `configs/knowledge_graph.py` 的主要实现重命名为
  `configs/graph_ontology.py`；旧文件保留兼容 re-export，外部配置字段
  `config.knowledge_graph` 暂不迁移。
- [x] DTI `validate_entities` step 需要同时看到 molecule 与 protein category；
  缺任一端应 fail fast，而不是静默跳过对应 validator。

## 停车场

- [ ] 继续讨论 protocol / fold-conditioned pruning 的具体粒度、规则与复杂度。
  是否阻塞当前 diff：否
  已记录：`biology-aware`、`graph-aware`、`experiment-aware` 是始终存在、
  逐层落实的约束层；physical graph 阶段应区分 record processing、
  initial physical graph、diagnostics / repair / pruning、finalized physical graph。
  已记录：global physical graph 的 graph-health pruning 应保守，复杂修剪主要落在
  protocol / fold-conditioned view；augmentation 应区分全局候选资产和模型可见
  materialization，后者必须服从 split / fold / holdout / leakage policy。
  已记录：任意两个 graph view 之间应优先复用通用 `GraphViewSnapshot` /
  `GraphViewDelta` 对比机制，再按比较对象使用不同解释模板。
  已记录：随机 seed 需要声明用途；用于设计 / 调试 / policy tuning 的 seed
  应与最终评估 seed 区分，policy 应在 final multi-seed evaluation 前冻结。
  已记录：graph artifact manifest 应引用 diagnostics snapshot，diagnostics 是
  graph artifact metadata 和 repair/prune policy 输入的 SSOT；repair/prune 应输出
  可追踪的 repair plan。
  已记录愿景：固定 seed / fold / policy 的 graph view run 可形成 meta-analysis 数据，
  用于研究 graph diagnostics、augmentation/pruning policy 与最终模型表现之间的关系；
  未来可支持 policy learning，但需要防止 meta-overfitting。
  已记录：`docs/research_positioning.md` 用于保存项目愿景、生态位和驱动力；
  它不是 API 契约或短期实现计划。
  下一步：继续讨论具体诊断指标、解释模板、以及哪些修剪规则应是 global、
  protocol-conditioned 或 fold-local；seed role / usage 的字段名与 schema 另行斟酌。

- [ ] 判断 `prepare_physical_graph` standalone 调用是否应该创建 local
  `AuditTrail`，还是继续在调用方未传入时返回 `audit_trail=None`。
  是否阻塞当前 diff：否
  下一步：审查 physical graph pipeline API 时讨论。

- [ ] 审查 `validate_entities` 中未知 entity type 是否应该产生显式 component
  summary / drop reason，而不是自然落出 molecule/protein validation。
  是否阻塞当前 diff：可能
  下一步：主线 audit ownership 审查后再检查。

- [ ] ISSUE-13 实现后，重新审查 static filter、dynamic filter 与 validator
  policy 构建是否可以共享同一套 criteria 构建 / 执行底层逻辑。
  是否阻塞当前 diff：否
  下一步：实现 source filtering config 自动发现后再讨论；倾向是底层合并、
  上层保留 Processor 静态入口与 EntityValidator 动态入口的语义区分。
