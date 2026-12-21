# HelixPipe Agent Notes

This file is the always-on repository contract for agents working in this
checkout. Keep it short. Detailed workflows belong in repo-local skills under
`.agents/skills/`; current architecture belongs in `docs/`, not here.

## Restore Current Authority

- Start with `docs/current_focus.md`.
- Use `docs/architecture/decision_map.md` to locate the direct owning ADRs and
  living documents for the active question.
- Treat current authoritative documents as the source of truth. Conversation
  summaries, memory, old replies, handoff notes, and superseded ADR bodies are
  only navigation aids.
- Read the smallest direct owner set that resolves the uncertainty. Do not
  mechanically reread every ADR.
- For a new or cross-cutting semantic boundary, also read
  `docs/architecture/awareness_model.md`.
- Before creating or revising an ADR, read `docs/adr/README.md`.
- Already accepted decisions are premises. Do not reopen them without new
  evidence that changes the established problem or invariant.
- When a design discussion forms a recognizable technical shape, especially
  before it crosses into Schema, API, or implementation commitments, use
  `$helixpipe-architecture-design` for a bounded, question-led prior-art scan when
  mature analogues could help the maintainer articulate intended similarities
  and differences or expose omissions, terminology, and counterexamples. External
  precedent is evidence and a comparison aid, not project authority; it does not
  silently reopen accepted decisions or become a HelixPipe contract.

If the maintainer supplies a checkpoint, branch, commit, or clean-worktree
expectation, verify it before substantive work.

## Route Specialized Work

Use the smallest applicable repo-local skill:

- `$helixpipe-architecture-design` — architecture questions, semantic ownership,
  new or redefined concepts, awareness boundaries, abstraction classification,
  and the transition from semantics toward interfaces.
- `$helixpipe-design-recording` — an explicit request such as “记录一下” to write
  already confirmed design into its authoritative owner and close the minimum
  reference set.
- `$helixpipe-graph-diagnostics` — connectivity, fragmentation, candidate
  research subgraphs, augmentation comparisons, fold validation, graph-aware
  Metrics, Result evidence, or visual scientific evidence.
- `$helixpipe-review` — read-only or adversarial review of code or documentation
  diffs, including submit-readiness judgments.

When more than one skill applies, announce the order and use only the needed
parts. Routine implementation, testing, and narrow repository inspection do not
need a workflow skill.

## Collaboration and Change Authority

- Discuss design with the maintainer in direct Chinese. Explain an English term
  or abbreviation in Chinese when first introduced.
- Ask only when multiple plausible interpretations would materially change the
  root design. Otherwise make the smallest reasonable assumption, state it when
  important, and continue.
- When the maintainer asks what comes next and answering requires safe read-only
  inspection, perform that inspection first and return with evidence. Pause only
  for a material maintainer choice or new write authority; the question itself
  does not authorize edits to code, docs, configuration, or data.
- For design-heavy or boundary-sensitive code changes, stop after inspection
  and a concrete change proposal. Edit implementation files only after the
  maintainer explicitly opens that phase.
- Design discussion is read-only until the maintainer authorizes recording or
  implementation. “记录一下” authorizes only the settled scope preceding it;
  a follow-up question remains discussion.
- A recording request does not imply a new ADR. First classify whether the
  settled content belongs in an existing owner, a note or gap, current focus,
  a Proposed ADR, an Accepted ADR, or no durable change.
- Git commit and ADR acceptance are separate events. Only explicit maintainer
  confirmation makes an architecture decision Accepted.
- Create a new ADR only for a converged, independently meaningful architecture
  answer that passes `docs/adr/README.md`; do not use ADRs for discussion
  checkpoints, applications of accepted rules, evidence, or implementation
  detail.
- Do not silently promote an agent inference into an accepted project contract.
  Distinguish accepted premises, unconfirmed deductions, provisional proposals,
  and deliberately deferred decisions.
- Prefer small, reviewable, reversible changes. Avoid unrelated churn and new
  dependencies unless explicitly requested.
- Primary-maintainer complexity is an architecture constraint. After a root
  abstraction converges, prefer the nearest end-to-end vertical slice over
  speculative framework growth.
- During the current agile design phase, write new local docstrings and code
  comments in Chinese by default.
- Do not push unless the maintainer explicitly asks.

## Delegation and Independent Review

The primary agent retains project context and maintainer decisions. Delegate
implementation within confirmed semantic boundaries. Return unresolved choices
about scientific interpretation, ownership, public vocabulary, experiment
identity, or extension contracts to the primary agent. Preserve the applicable
skills, authoritative documents, and change authority above.

Group related changes for independent read-only review when they materially
affect any of the following:

- Entity or relation identity, mappings, feature alignment, or cache validity.
- Populations, scope, LayerMode, folds, cold-start roles, negative sampling,
  labels, visibility, leakage, or comparability.
- Metric interpretation, denominators, Result identity, Computation dependencies,
  checkpoint reuse, materialization integrity, or provenance.
- Semantic ownership across processing, compilation, diagnostics, Audit,
  Results, and export, or a major architecture decision nearing acceptance.

For design reviews, test whether existing primitives or a simpler alternative
preserve the invariants. For implementation reviews, seek a concrete case
that passes current checks while violating the contract.

Before a data release or paper-ready claim, independently check actual artifacts
and downstream consumption against the claim. Trace applicable source provenance,
effective populations, resolved protocols, mappings, model-visible inputs, and
comparison conditions. Use a different check when repeating the producer's
validation would reproduce its assumptions. Distinguish smoke tests, engineering
validation, diagnostic experiments, and scientific evidence.

## Design Dialogue Cursor

- The maintainer authorizes automatic maintenance of the `当前对话恢复点` section in
  `docs/current_focus.md` as workflow state. This does not authorize recording
  provisional design conclusions as accepted architecture.
- If the maintainer explicitly limits the current continuation to read-only
  work, that narrower instruction overrides the standing cursor authorization;
  do not update `current_focus.md` as part of that continuation.
- Treat the cursor as a semantic checkpoint, not per-turn meeting notes. At the
  end of each substantive design turn, check whether the current mainline,
  active clarification branch, return point, or next question materially
  changed the discussion's return address; update it only when that happened.
  Further explanation, examples, confirmation, or refinement of the same
  conclusion do not warrant an edit.
- Preserve the return point when a correction opens a side branch. After the
  correction is resolved, state the corrected conclusion and resume the saved
  mainline instead of rebuilding the whole design context.
- End correction turns with a short `本轮澄清` and `返回主线` note when it helps the
  maintainer re-enter the discussion.

## Semantic Invariants

These rules remain active even when no skill is loaded.

### Awareness and Ownership

- Derive a semantic boundary from the awareness with authority over the native
  subject and user question. Biology-aware factual validity and
  experiment-aware experimental validity are not containment layers.
- Surface necessary details from another awareness through Audit, provenance,
  or drill-down rather than transferring semantic ownership for convenience.
- Use the vocabulary and current definitions in `docs/glossary.md`:
  `Capability -> Component -> Step -> Pipeline`; a `Core Object` is shared or
  produced long-lived state.
- A Component is the smallest audit responsibility unit. A Step is local
  orchestration. A Pipeline is the independently checkpointable root
  Computation for one semantic artifact. Classify by semantic responsibility and
  terminal effect, not file size or execution cost.
- Policy and execution are one semantic Action even when code is split. Reuse
  the full Action or Component before extracting its policy half; independently
  reuse only genuinely mechanical capabilities.

### Computation, Result, and Expression

- Default to `declaration -> bound Computation -> Result`. A bound Computation
  owns reproducible dependency identity; Result or materialization is indexed
  by that identity but does not define it.
- Dependencies are producer ComputationIDs or non-executing ComputationHubIDs,
  never Result values, storage bindings, display positions, or worker order.
- Parallel and sequential Hubs organize dependency relationships. They do not
  execute or own ResultBundles.
- A `DiagnosticPack` Hub organizes formal Metric evidence or same-domain Hubs.
  Complete producer ancestry may pass through GraphViewComputations without
  mixing those objects into the Pack's allowed-content domain.
- A Metric is the smallest independently meaningful read-only statistic. A
  DiagnosticPack is the default public execution, checkpoint, summary, and
  query boundary while internal MetricComputation identities remain available
  for dependency, reuse, invalidation, and drill-down.
- `GraphScopeDefinition`, `MetricFormula`, and Result Algebra are distinct small
  languages that may share type-checking and compilation mechanics.
- A frozen typed expression tree preserves the author's full derivation
  structure. Promote an expression to a bound Computation only when independent
  dependency, reuse, recovery, replay, or repeated reading requires identity.
- Every MetricResult has a Graph Anchor. Drill-down and exact replay follow the
  frozen expression and producer ancestry; never infer a subgraph from a Set or
  Partition payload.
- View or Metric evidence can inform a data-changing Component, but only that
  owning Component or Pipeline can advance the mainline.
- Concrete API, IR, caching, materialization, backend, and DerivedGraph choices
  remain deferred until their interface-design phase unless a current owner says
  otherwise.

### Graph and Diagnostics

- Metrics begin from canonical nodes and edges after audited
  biology-to-graph compilation. They do not switch among source-record,
  resolved-relation, and topology-edge layers; provenance and Audit provide the
  route back to source records.
- `PhysicalGraph` contains finalized valid graph facts. A candidate research
  subgraph is an experiment artifact, not a set of invalid or dropped facts.
- A frozen research graph fixes the shared base population for comparable
  experiments. `TaskGraph` adds fold, roles, masks, labels, samples, and
  evaluation coordinates.
- `GraphScopeDefinition` is a reusable positive scope independent of
  `LayerMode`. A bound GraphViewComputation may establish a read-only Query Scope
  Transition; only an owning Component or Pipeline can commit a downstream scope.
- Along one comparable mainline, committed scope is preserving or narrowing.
  Augmentation is a sibling graph-world fork and LayerMode difference, not
  in-place scope expansion or a mandatory standalone pipeline.
- After canonical graph compilation, graph-aware validation continues for every
  graph world and applicable LayerMode, committed scope, sampling result, or
  model subgraph. Reuse Metric evidence only when the bound computation identity
  is unchanged; otherwise run the applicable Metric or DiagnosticPack preset.
  Record an explicit skipped or inapplicable reason instead of silently omitting
  the boundary.
- HelixPipe reports queryable evidence and may provide presets or summaries. It
  does not replace scientific judgment with a universal graph-health verdict.

### Audit and Export

- `AuditFact` is Component-authored record-level evidence, not a runtime log or
  summary tree.
- The root run orchestrator owns the shared append-only `AuditLedger`; a
  standalone Pipeline may own a local ledger. Components return facts and do
  not mutate the ledger.
- Summaries are projections over facts plus necessary run metadata, not a
  second fact source.
- If a data-affecting Component keeps, drops, resolves, filters, or materially
  samples a source record, that Component owns the explanation.
- Normal research-scope selection and fold projections belong in provenance,
  manifests, and Metrics; do not rewrite them as drop AuditFacts.
- Exporters are thin external adapters over already committed artifacts. Do not
  hide new graph-member removal, leakage policy, or experiment semantics inside
  an exporter.

## Repository Boundaries

- Follow `docs/project_structure.md` and the current code rather than restoring
  legacy layout from memory.
- Put new low-level reusable abilities under
  `src/helixpipe/data_processing/services/capabilities/` and auditable actions
  under `src/helixpipe/data_processing/services/components/` when those
  classifications apply.
- Do not restore deleted compatibility modules, rename
  `data_processing/datasets/`, or relocate Core Objects such as `IDMapper`,
  `InteractionStore`, `SelectorExecutor`, or `StructureProvider` unless the
  task explicitly covers that migration.
- Keep a small policy computation beside its owning Component. If a complex
  policy is split out, keep its filename visibly paired with the Action owner.
- Prefer mature libraries and backends for mechanical graph algorithms, query
  execution, storage, and drawing. HelixPipe owns experiment identity, scope,
  LayerMode, task projections, provenance, comparison coordinates, and
  reproducible semantics.

## Verification

- Define the claim before choosing checks. Run the smallest targeted validation
  that can prove it, then expand to lint, type checks, broader tests, or static
  analysis in proportion to the change.
- Read the actual output before reporting completion. If a relevant check cannot
  run, say why and use the next-best evidence.
- Inspect the final diff and run `git diff --check` after edits.
- Preserve unrelated worktree changes and report the files actually changed.
- Do not claim completion while known task-scope errors or unverified required
  behavior remain.
