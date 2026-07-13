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
- Prefer small, reviewable changes. Avoid unrelated directory churn.
- During the current agile design phase, write new docstrings and local code
  comments in Chinese by default so the maintainer can review intent quickly.
  A later release-polish pass may translate public-facing docs and docstrings
  into English consistently.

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
  Capabilities do not normally produce audit summaries.
- `Component`: the smallest audit responsibility unit. Components operate in
  the record / entity / graph / task compilation lifecycle and may produce
  `AuditComponentSummary`.
- `Step`: a local pipeline orchestrator around one user-visible audit question.
  It composes one or more components and produces a user-facing
  `AuditStepSummary` overview projection.
- `Pipeline`: a step orchestrator. It owns run-level flow, artifact lifecycle,
  diagnostics scheduling, and `AuditTrail` append points.
- `Core Object`: long-lived state or shared domain object such as `IDMapper`,
  `InteractionStore`, `SelectorExecutor`, or `StructureProvider`.

Treat a component as an auditable action, not just an executor. An action may
include a policy-computation phase plus an execution phase. Policy computation
may be split into a sibling file when it becomes complex or needs audit/view
metadata, but it is not an independent audit unit and should not emit
`AuditComponentSummary` by itself.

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

- Component summaries are the component-level audit facts.
- Step summaries are overview projections over one step's component summaries.
- The run orchestrator or pipeline owns `AuditTrail`; components must not hold
  or mutate it.
- Audit contexts (`AuditPipelineContext`, `AuditStepContext`,
  `AuditComponentContext`) are coordinate helpers only. They are not runtime
  state containers.
- Exporters are external interfaces / artifact adapters by default. They can
  write export manifests and artifact metadata, but should not normally append
  data-change `AuditComponentSummary`.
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
│   └── task_graph_split/
│       ├── partitioner.py
│       ├── label_splitter.py
│       └── background_leakage.py
├── purifiers.py              # compatibility re-export
├── id_validation_service.py  # compatibility re-export
└── entity_validator.py       # compatibility re-export
```

Use the new `capabilities/` and `components/` paths in new code and tests.
Keep compatibility re-exports thin.

Do not rename `data_processing/datasets/` to `ingestion/` in drive-by changes.
Processors are source-facing components, but the directory rename should be a
separate migration.

Do not move core objects such as `IDMapper`, `InteractionStore`,
`SelectorExecutor`, or `StructureProvider` unless the task explicitly covers
core-object relocation.

## Graph Layer Boundary

- `PhysicalGraph`: finalized graph facts. Invalid entity / relation / edge
  filtering should happen before finalization.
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
