# HelixPipe Agent Notes

This file is the repo-local handoff contract for coding agents working in this
checkout. Keep it short and specific to HelixPipe. Do not copy broad runtime or
OMX operating manuals into this file.

## Before Changing Code

- Start by reading `docs/current_week_plan.md`.
- For design-heavy work, explain the semantic boundary first: who owns the
  concept, why the boundary exists, and whether the object is a capability,
  component, step, pipeline, diagnostics layer, exporter, or core object.
- For design-heavy or boundary-sensitive code changes, stop after inspection
  and a concrete change proposal; wait for the maintainer's explicit approval
  before editing implementation files. Routine read-only inspection and
  non-code handoff notes may proceed.
- If the user says "记录一下" and then asks a follow-up question, record only
  the settled point before the question. Treat the follow-up question as a
  discussion request, not as permission to edit more files.
- When a design discussion stabilizes into an accepted boundary, record the
  full explanation in the owning ADR / glossary / project doc, then add a short
  pointer to `docs/decision_map.md`. Do not duplicate long rationale there.
- 与维护者讨论设计时，默认使用尽可能通俗、直接的中文。必须使用英文术语、缩写或
  项目专有名词时，在第一次出现时立即用中文解释它具体指什么，并优先继续使用解释后的
  中文说法。不要直接使用“置信度”等分析行话；改为说明“这个判断有多确定、依据是什么、
  还有什么没有确认”。
- 当维护者使用的术语、范围或指代存在多个合理解释，而且不同解释会明显改变设计结论时，
  不要一次性回答所有可能含义，也不要擅自选定其中一种。先给出一段短回答：明确指出哪里
  不清楚，列出少量最可能的解释及其关键差别，然后停下来询问维护者希望采用哪一种定义。
  维护者愿意通过多轮讨论澄清问题；应等下一轮确认后再继续完整分析。
- 已经由维护者确认，或已经记录在当前 ADR / 设计文档中的结论，应直接作为后续推导的前提，
  不要为了显得谨慎而重复询问或重新论证。Agent 主动展开设计分析时，可以一次提出多个紧密
  相关的判断、问题和建议，保持结构清楚、篇幅适中，不必机械地逐点等待确认。只有上述会明显
  改变设计结论的关键歧义，才触发暂停和澄清；不要把澄清规则误用成过度谨慎。
- Prefer small, reviewable changes. Avoid unrelated directory churn.
- During the current agile design phase, write new docstrings and local code
  comments in Chinese by default so the maintainer can review intent quickly.
  A later release-polish pass may translate public-facing docs and docstrings
  into English consistently.

## Current Diagnostics Design Focus

- For this worktree, after `docs/current_week_plan.md`, read ADR-017, ADR-018,
  ADR-019, `docs/graph_diagnostics_literature_notes.md`,
  `docs/graph_diagnostics_library_landscape_notes.md`, and
  `docs/graph_view_design_working_notes.md` before continuing design work.
- The current scope is the diagnostics and visual evidence needed for research
  subgraph selection, augmentation checks, and fold validation. Start from the
  scientific question and required API capability. Do not design a concrete UI
  or edit implementation code before the maintainer explicitly opens that phase.
- HelixPipe reports queryable evidence and can provide presets or summaries; it
  does not replace the researcher's scientific judgment with a universal graph
  health verdict.
- Explain graph-theory concepts in direct Chinese for a non-mathematics
  undergraduate reader. Introduce the idea and why it matters before using the
  formal term repeatedly.
- Reuse the existing literature and library indexes before doing another broad
  search. Add external evidence only when a concrete gap remains.
- Graph / task metrics begin from canonical nodes and edges after the audited
  biology-to-graph compilation policy has resolved records. Metrics do not
  switch among record, resolved-relation, and topology-edge layers; provenance
  and Audit provide the drill-down path back to source records.
- `SubjectSelector`, `GraphOperator`, `GraphPredicate`,
  `GraphViewDefinition`, metric-facing facade, and calculation plan are the
  current conceptual vocabulary. Names and APIs explicitly marked deferred in
  the working notes are not accepted implementation contracts.
- Reuse mature libraries and backends for mechanical graph algorithms, query
  execution, storage, and drawing. HelixPipe owns experimental identity, scope,
  visibility, provenance, comparison coordinates, and reproducible semantics.

## Review Workflow

Treat OMX workflows and specialist agents as an optional toolbox, not as the
default operating system or merge gate for HelixPipe development. Routine
implementation and review should stay with the primary agent that has read the
current docs, code, and accepted architecture decisions. Use heavier workflows,
independent reviewers, or multi-agent orchestration only when the maintainer
explicitly requests them or when a change crosses several core boundaries,
carries high experimental / data-leakage risk, prepares a major milestone for
merge, or genuinely benefits from an independent adversarial perspective. Do
not let duplicated reviewer opinions or generic severity labels outweigh known
project context and maintainer-owned architectural tradeoffs.

When handing code back for review, separate the active diff review from deeper
architecture discoveries.

Use a short review ledger:

```text
Review mainline:
1. Behavior change
2. Abstraction boundary
3. Audit ownership
4. Test coverage
5. Naming / docs consistency

Parking lot:
- Follow-up design question
- Non-blocking cleanup
```

If the user discovers a deeper issue while reviewing, first decide whether it
blocks the current diff. If it blocks, address it in the active review. If it
does not block, put it in the parking lot and finish the current review before
opening the larger design thread.

The review ledger should include a file-level checklist for the current diff.
Use Markdown links for file names in that checklist. When the user says a file
has been checked, mark that file as done. If only a specific concern inside a
file has been checked, record it under reviewed conclusions instead of marking
the whole file done.

## Core Abstractions

Use the project vocabulary in `docs/glossary.md`:

```text
Capability -> Component -> Step -> Pipeline
        Core Object is shared by Component / Step or produced by them
```

- `Capability`: reusable low-level ability such as molecular property
  calculation, structure validation, ID validation, or graph-context conversion.
  Capabilities can return mechanical evidence, but do not own compilation policy
  or author `AuditFact` as an audit responsibility unit.
- `Component`: the smallest audit responsibility unit. Components operate in
  the record / entity / graph / task compilation lifecycle and may return
  component-authored `AuditFact` values with their normal result.
- `Step`: a local pipeline orchestrator around one user-visible audit question.
  It composes one or more components and may return facts, step warnings, and
  temporary overview metadata. Stable overviews should be projected from facts
  rather than becoming a second fact source.
- `Pipeline`: a step orchestrator. It owns run-level flow, artifact lifecycle,
  diagnostics scheduling, `AuditLedger` lifecycle, and fact append points.
- `Core Object`: long-lived state or shared domain object such as `IDMapper`,
  `InteractionStore`, `SelectorExecutor`, or `StructureProvider`.

Treat a component as an auditable action, not just an executor. An action may
include a policy-computation phase plus an execution phase. Policy computation
may be split into a sibling file when it becomes complex or needs audit/view
metadata, but it is not an independent audit unit and should not append facts or
manage the ledger by itself. The owning component interprets policy and
mechanical execution evidence into its returned `AuditFact` values.

Do not freely reuse a component's internal policy builder across unrelated
executors. Reuse the full action/component when possible. If another caller
needs the same policy, extend the action/component input or execution ability
before extracting only the policy half. Only purely mechanical capabilities,
such as property calculation or criteria evaluation, should be independently
reused across actions.

When policy computation is split out, keep naming visibly paired with the
executor/action owner:

```text
<action_stem>_policy.py
<action_stem>.py / <action_stem>_filterer.py / <action_stem>_resolver.py
```

Small policy computations should stay inside the component file. Do not create
standalone `*_policy.py` files only for symmetry.

Do not treat a step as a context-free utility function. Cross-scenario reuse
should usually reuse component / capability logic or define a new pipeline.
One stage may contain multiple pipelines.

## Audit Boundaries

- `AuditFact` is component-authored, record-level evidence. It is not a runtime
  log or a summary tree.
- `AuditLedger` is the append-only run-level fact container. The run
  orchestrator or pipeline owns its lifecycle and append points; components
  return facts and must not hold or mutate the ledger.
- Counts, samples, step overviews, and report sections are projections over
  facts plus necessary run metadata. Legacy `AuditTrail`,
  `AuditStepSummary`, `AuditComponentSummary`, `DropEvent`, and
  `AuditCollector` are no longer implementation-mainline APIs.
- Audit contexts (`AuditPipelineContext`, `AuditStepContext`,
  `AuditComponentContext`) are coordinate helpers only. They are not runtime
  state containers.
- Exporters are external interfaces / artifact adapters by default. They can
  write export manifests and artifact metadata, but should not normally append
  data-change `AuditFact` values.
- If a record is kept, dropped, sampled, split, resolved, or filtered, the
  explanation belongs in processor / validator / resolver / splitter / sampler
  audit, not exporter audit.

## Current File Layout Direction

The first migration phase has started under:

```text
src/helixpipe/data_processing/services/
├── capabilities/
│   ├── id_validation.py
│   ├── molecular_properties.py
│   └── structure_validation.py
├── components/
│   ├── entity_validation.py
│   ├── molecule_property_filtering/
│   │   ├── molecule_property_filterer_policy.py
│   │   └── molecule_property_filterer.py
│   └── task_graph_split/
│       ├── partitioner.py
│       ├── label_splitter.py
│       └── background_leakage.py
├── id_mapper.py              # core object
├── interaction_store.py      # core object
└── selector_executor.py      # core object
```

Use the new `capabilities/` and `components/` paths in new code and tests.
Do not restore deleted legacy modules such as `purifiers.py`,
`id_validation_service.py`, `entity_validator.py`, or `filter.py` only for
compatibility unless the task explicitly approves a migration contract.

Do not rename `data_processing/datasets/` to `ingestion/` in drive-by changes.
Processors are source-facing components, but the directory rename should be a
separate migration.

Do not move core objects such as `IDMapper`, `InteractionStore`,
`SelectorExecutor`, or `StructureProvider` unless the task explicitly covers
core-object relocation.

## Graph Layer Boundary

- `PhysicalGraph`: finalized graph facts. Invalid entity / relation / edge
  filtering should happen before finalization.
- Candidate research subgraphs are normal experiment artifacts generated from
  the physical graph. A candidate not selected for the current study is not a
  dropped or invalid physical fact.
- A frozen research subgraph fixes the shared base population for later
  no-augmentation / augmentation comparisons. Candidate inspection and user or
  policy selection happen before this freeze boundary.
- `AugmentedGraph`: task-independent modeling assets that add derived graph
  facts, such as similarity, co-expression, or semantic auxiliary edges.
- `TaskGraph`: task-specific experimental view: fold, train/test role, masks,
  labels, negative samples, evaluation scope, pool scope, cold-start sets.

If task graph needs augmented edges:

- Task-independent enhanced facts should first become `AugmentedGraph`, then
  feed task graph generation.
- Fold-specific or leakage-constrained enhanced edges should stay inside the
  task graph step and not be promoted to generic augmented graph.

## Verification

For current audit/entity-validation work, the target regression command is:

```text
env PYTHONPATH=src /e/zhucj/envs/nasnet-gnn/bin/python -m pytest tests/data_processing/services/test_entity_validator.py tests/data_processing/services/test_molecules_by_properties.py tests/data_processing/services/test_id_validation_service.py tests/diagnostics/test_audit.py tests/pipelines/test_main_pipeline.py
```

Known warnings from protobuf, pandas, numpy, and TensorFlow-related imports may
appear in this environment. Do not report completion unless tests pass or you
clearly explain what could not be run.
