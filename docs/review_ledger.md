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
  最近一次结果为 36 passed, 23 warnings。

## 主线检查清单

- [ ] 行为是否改变
- [ ] 抽象边界是否合理
- [ ] audit ownership 是否合理
- [ ] 测试是否覆盖关键契约
- [ ] 命名 / 文档是否一致

## 待检查文件

- [ ] [docs/decision_map.md](/e/zhucj/helixpipe_all/audit-view/docs/decision_map.md)
  - 新增稳定设计决策索引，作为未来 agent 的轻量导航图。
- [ ] [AGENTS.md](/e/zhucj/helixpipe_all/audit-view/AGENTS.md)
  - 增加稳定设计结论应补入 `docs/decision_map.md` 的协作规则。
- [ ] [docs/glossary.md](/e/zhucj/helixpipe_all/audit-view/docs/glossary.md)
  - 补充 step / pipeline 作为 concern-bounded orchestrator 的同构关系，以及
    awareness 主导重心切换的表述。
- [ ] [docs/adr/012-component-step-pipeline-boundaries.md](/e/zhucj/helixpipe_all/audit-view/docs/adr/012-component-step-pipeline-boundaries.md)
  - 补充 step 由 aspect / audit question 划分、pipeline 由 awareness concern
    显性化重心划分的设计原则。
- [ ] [src/helixpipe/data_processing/services/components/molecule_property_filtering/](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/services/components/molecule_property_filtering/)
  - 新增 molecule property filtering component family：把 `FilteringConfig` 翻译成
    row-level criteria，并生成独立 component summary。
- [ ] [src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/pipelines/compilation/physical_graph/validate_entities_step.py)
  - `validate_entities` step 从 physical graph pipeline 拆出，编排 molecule
    validation、molecule property filtering 与 protein validation 三个 component。
- [ ] [src/helixpipe/data_processing/services/capabilities/molecular_properties.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/services/capabilities/molecular_properties.py)
  - capability 不再读取 `FilteringConfig`；分子属性计算只产生 property facts，
    criteria 机械评价下沉到通用 `criteria_evaluator.py`。
- [ ] [src/helixpipe/data_processing/services/capabilities/criteria_evaluator.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/services/capabilities/criteria_evaluator.py)
  - 新增 `CriteriaEvaluationResult` 与 `evaluate_criteria(...)`，只理解
    field / operator / value，不理解 molecule property schema。
- [ ] [src/helixpipe/data_processing/services/components/entity_validation.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/services/components/entity_validation.py)
  - entity validation component 负责 source filtering config 自动发现、criteria
    构建与语义层调用。
- [ ] [src/helixpipe/data_processing/services/components/task_graph_split/](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/services/components/task_graph_split/)
  - `split_records` 的三个 component 已从 services 外层迁入 step-family component 包。
- [ ] [src/helixpipe/data_processing/datasets/base_processor.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/datasets/base_processor.py)
  - processor 提供 `_build_molecule_filtering_criteria(...)` 语义入口。
- [ ] [src/helixpipe/data_processing/datasets/bindingdb_processor.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/datasets/bindingdb_processor.py)
  - BindingDB processor 改为先构造 criteria，再调用分子属性过滤。
- [ ] [src/helixpipe/data_processing/services/capabilities/__init__.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/services/capabilities/__init__.py)
  - re-export 新 evaluator result / evaluator API。
- [ ] [src/helixpipe/data_processing/services/__init__.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/services/__init__.py)
  - 移除分子过滤函数的顶层 service re-export，避免继续形成 legacy filter service 入口。
- [ ] [src/helixpipe/data_processing/__init__.py](/e/zhucj/helixpipe_all/audit-view/src/helixpipe/data_processing/__init__.py)
  - 移除分子过滤函数的 data_processing 顶层 re-export。
- [ ] [tests/data_processing/services/test_entity_validator.py](/e/zhucj/helixpipe_all/audit-view/tests/data_processing/services/test_entity_validator.py)
  - 覆盖 source filtering config 自动发现与 entity validation 行为。
- [ ] [tests/data_processing/services/test_molecules_by_properties.py](/e/zhucj/helixpipe_all/audit-view/tests/data_processing/services/test_molecules_by_properties.py)
  - 覆盖 criteria-based filtering 与失败 criteria 统计。
- [ ] [docs/project_structure.md](/e/zhucj/helixpipe_all/audit-view/docs/project_structure.md)
  - 同步 services/components 当前布局，移除 split components 暂留外层的旧描述。
- [ ] [docs/adr/016-policy-computation-and-auditable-action-ownership.md](/e/zhucj/helixpipe_all/audit-view/docs/adr/016-policy-computation-and-auditable-action-ownership.md)
  - 记录 policy computation、execution 与 component audit ownership 的设计决策。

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
- [x] Component 应理解为完整 auditable action，而不只是 executor；action 可以包含
  policy computation 和 execution。policy 可按复杂度拆成同 stem 文件，但不能作为
  独立 audit 单元或跨动作自由复用对象；真正复用的应是 policy + execution 组成的
  完整 component/action。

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

- [x] ISSUE-13 实现后，重新审查 static filter、dynamic filter 与 validator
  policy 构建是否可以共享同一套 criteria 构建 / 执行底层逻辑。
  是否阻塞当前 diff：否
  当前结论：已实现 source filtering config 自动发现；processor / component 可在
  各自语义位置构造 criteria，但底层 capability 只保留唯一的 criteria evaluator。
