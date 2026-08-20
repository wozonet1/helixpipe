---
name: helixpipe-graph-diagnostics
description: Guide research-oriented HelixPipe graph diagnostics design, including connectivity, fragmentation, candidate research-subgraph comparison, LayerMode augmentation checks, fold validation, Metric evidence, comparison coordinates, and visual evidence. Use for 图诊断、连通性、碎片化、研究子图、增强检查、fold 验证或 graph-aware Metric 科研意义. Do not use for generic graph coding, concrete UI or API design, implementation work, or unrelated architecture questions.
---

# HelixPipe Graph Diagnostics

## Restore the scientific context

1. Read the applicable `AGENTS.md`.
2. Read `docs/current_focus.md`.
3. Read `docs/architecture/decision_map.md`.
4. Read the current direct owner set identified there.
5. For the active diagnostics line, read:
   - `docs/adr/017-programmable-graph-experiment-compiler.md`;
   - `docs/adr/018-research-subgraph-candidates-and-freeze.md`;
   - `docs/adr/019-unified-semantic-view-and-action-boundary.md`;
   - `docs/notes/design/graph_diagnostics.md`;
   - `docs/notes/references/graph_diagnostics_literature.md`;
   - `docs/notes/references/graph_diagnostics_libraries.md`.
6. Read `docs/notes/design/metric_execution.md` only when the question enters Metric execution, calculation-plan, result-query, or replay design.
7. Read the awareness model, glossary, design principles, or additional ADRs only when the question crosses their semantic boundary.

Treat current living docs and accepted ADRs as architecture authority. Treat this skill, working notes, summaries, and memory as workflow or navigation aids only.

If the question creates or redefines a root abstraction, also use `$helixpipe-architecture-design`. If the maintainer asks to record a settled conclusion, also use `$helixpipe-design-recording`.

## Identify the dialogue action

Keep the current request in one lane:

- context restoration;
- scientific design;
- graph-concept clarification;
- end-to-end semantic capability check;
- recording;
- review.

Do not edit during discussion, design concrete UI or implementation interfaces prematurely, or continue designing while recording.

## Start from the scientific question

For each proposed Metric, GraphOperator, preset, comparison, or visual evidence:

1. Explain the observed phenomenon in direct Chinese.
2. Explain why it can change a research decision.
3. Introduce the graph-theory term, formula, or algorithm only after the intuition.
4. Identify the smallest atomic mechanical evidence.
5. Separate atomic evidence from Result Algebra reads, summaries, and default projections.
6. State the bound graph world, GraphView, LayerMode, scope, object projection, traversal rule, and comparison reference.
7. Check that every subject in the declared statistical domain receives a value, membership, explicit zero, or reasoned inapplicable / non-computable result.
8. Distinguish reusable graph mechanics from experiment-aware choice of views, references, comparisons, and interpretations.
9. Exclude concrete biological content, final model scores, and researcher value judgments from a generic graph Formula.
10. Prefer the smallest evidence set that can alter the current scientific decision.

## Preserve the graph-aware boundary

- Resolve the current contracts for GraphView population, Formula-local values,
  Result-rooted replay, mapped application, and Computation promotion from the
  direct owner documents selected through the Decision Map. Use them as
  premises; do not copy their current answers into this workflow.
- Begin from canonical entities and relations after biology-to-graph compilation policy has resolved records.
- Use provenance and Audit to drill back to source records; do not let Metrics switch between record, resolved-relation, and topology-edge layers.
- Require rich, queryable Metric evidence and thin default summaries.
- Include isolated, empty, undefined, and not-applicable cases when they belong to the declared domain.
- Keep graph diagnostics as evidence and comparison coordinates, not a universal health verdict.
- Do not use downstream model performance to select or justify a graph scope inside graph diagnostics.
- Reuse mature libraries for mechanical algorithms, storage, query execution, and drawing. HelixPipe owns experimental identity, scope, LayerMode, provenance, comparison coordinates, and replay semantics.

## Check the active experiment coordinates

Distinguish:

- candidate research-subgraph selection;
- base versus augmented sibling GraphWorldEnvelopes;
- ligand-context versus DTI-only population conditions;
- same-Envelope preserving or narrowing scopes;
- committed per-fold model-input graphs;
- named target, evaluation, and negative-sample projections.

One DiagnosticPackComputation binds one root GraphView and one Envelope. Factory expansion can only produce preserving or narrowing Views within that root. Compare sibling Envelopes through separate Packs and an explicit experiment comparison coordinate.

Only compare results directly when their entity universe, traversal semantics, projection, denominator, and relevant experiment axis align. Treat monotonicity under fixed-universe edge addition as a consistency check, not as evidence that more edges are scientifically better.

## Validate an end-to-end diagnostic slice

When testing whether the architecture covers a real Metric, distinguish:

1. what the author declares;
2. what preset or Factory expansion preserves;
3. the complete Typed Expression Tree;
4. Formula-internal expressions;
5. promoted GraphViewComputations and MetricComputations;
6. Pack evidence Hub membership;
7. Formula ordered returns and MetricResult evidence;
8. Result Algebra and Projection reads;
9. Graph Anchor and exact replay;
10. capabilities already covered versus interface details deliberately deferred.

For replay, local graph expressions, mapped execution, and promotion, apply the
contracts recovered from the direct owners. If the requested slice exposes a
gap between them, route the root question to `$helixpipe-architecture-design`
instead of filling it inside this scientific workflow.

## Structure the response

Use this compact order:

1. understanding and boundary;
2. direct judgment;
3. first-layer scientific consequences;
4. accepted premises, unconfirmed deductions, provisional suggestions, and deferred questions;
5. one to three next questions when useful.

Do not volunteer class layouts, fields, schemas, storage designs, concrete APIs, dashboards, or long implementation plans.

## Finish with a boundary check

Verify:

- the active scientific question remained in scope;
- accepted architecture was not silently reinterpreted;
- atomic evidence, summary, comparison semantics, and researcher judgment stayed distinct;
- existing literature and library indexes were reused before external research;
- no concrete implementation contract was invented prematurely.
