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
  最近一次结果为 34 passed, 23 warnings。

## 主线检查清单

- [ ] 行为是否改变
- [ ] 抽象边界是否合理
- [ ] audit ownership 是否合理
- [ ] 测试是否覆盖关键契约
- [ ] 命名 / 文档是否一致

## 待检查文件

文档：

- [ ] [AGENTS.md](../AGENTS.md)
- [ ] [docs/adr/013-audit-ownership-and-step-overview-projection.md](adr/013-audit-ownership-and-step-overview-projection.md)
- [ ] [docs/glossary.md](glossary.md)
- [ ] [docs/project_structure.md](project_structure.md)
- [ ] [docs/research_positioning.md](research_positioning.md)
- [ ] [docs/review_ledger.md](review_ledger.md)

配置：

- [ ] [conf/diagnostics/_base.yaml](../conf/diagnostics/_base.yaml)

源码：

- [ ] [src/helixpipe/configs/diagnostics.py](../src/helixpipe/configs/diagnostics.py)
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
- [ ] [src/helixpipe/diagnostics/__init__.py](../src/helixpipe/diagnostics/__init__.py)
- [ ] [src/helixpipe/diagnostics/audit.py](../src/helixpipe/diagnostics/audit.py)
- [ ] [src/helixpipe/pipelines/compilation/__init__.py](../src/helixpipe/pipelines/compilation/__init__.py)
- [ ] [src/helixpipe/pipelines/compilation/physical_graph_audit.py](../src/helixpipe/pipelines/compilation/physical_graph_audit.py)
- [ ] [src/helixpipe/pipelines/compilation/physical_graph_pipeline.py](../src/helixpipe/pipelines/compilation/physical_graph_pipeline.py)
- [ ] [src/helixpipe/pipelines/main_pipeline.py](../src/helixpipe/pipelines/main_pipeline.py)

测试：

- [ ] [tests/configs/test_diagnostics_config.py](../tests/configs/test_diagnostics_config.py)
- [ ] [tests/data_processing/services/test_entity_validator.py](../tests/data_processing/services/test_entity_validator.py)
- [ ] [tests/data_processing/services/test_id_validation_service.py](../tests/data_processing/services/test_id_validation_service.py)
- [ ] [tests/data_processing/services/test_molecules_by_properties.py](../tests/data_processing/services/test_molecules_by_properties.py)
- [ ] [tests/diagnostics/test_audit.py](../tests/diagnostics/test_audit.py)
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
- [x] protocol / fold-conditioned pruning 与 graph view 语义已沉淀到
  `docs/adr/015-data-centric-graph-view-semantics.md`，停车场中的愿景和边界讨论
  不再阻塞当前 diff。
- [x] `prepare_physical_graph` standalone 调用是否创建本地 `AuditTrail` 由
  `diagnostics.create_standalone_physical_graph_audit` 显式控制；调用方传入的
  run-level `AuditTrail` 仍始终被尊重。
- [x] `AuditStepSummary.warnings` 是 step 编排 / dispatch / contract 衔接问题的
  通用兜底字段；它不是常规业务 drop 通道，不替代 component summary，也不自动并入
  `drop_reason_counts`。
- [x] `validate_entities` 中未知 entity type 不应伪装成 component drop；
  当前应作为 `AuditStepSummary.warnings` 中的 `unrouted_entity_type` contract /
  dispatch warning 记录，并推动未来上游 entity manifest / ontology validation
  补齐正式 component 责任。

## 停车场

- [ ] 继续讨论具体诊断指标、解释模板、global / protocol-conditioned /
  fold-local 修剪规则，以及 seed role / usage 的字段名与 schema。
  是否阻塞当前 diff：否
  下一步：进入 graph-view diagnostics / view API 设计时再打开。

- [ ] 中期评估 Python 版本基线从 3.9 升级到 3.10 或 3.11。
  是否阻塞当前 diff：否
  已记录：当前测试环境为 Python 3.9.23，项目仍声明 `requires-python >=3.9`；
  短期不为版本升级打断 audit / graph-view 主线。
  下一步：在稳定当前 API 后，检查 RDKit、torch、torch-geometric、faiss、
  pandas、numpy 与 Hydra/OmegaConf 的 3.10/3.11 环境兼容性，再决定升级目标。

- [ ] ISSUE-13 实现后，重新审查 static filter、dynamic filter 与 validator
  policy 构建是否可以共享同一套 criteria 构建 / 执行底层逻辑。
  是否阻塞当前 diff：否
  下一步：实现 source filtering config 自动发现后再讨论；倾向是底层合并、
  上层保留 Processor 静态入口与 EntityValidator 动态入口的语义区分。
