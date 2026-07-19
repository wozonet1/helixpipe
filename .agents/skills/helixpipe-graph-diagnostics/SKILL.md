---
name: helixpipe-graph-diagnostics
description: Guide research-oriented HelixPipe graph diagnostics design, including connectivity, fragmentation, research-subgraph comparison, LayerMode augmentation checks, fold validation, Metric evidence, and visual evidence. Use when discussing 图诊断、连通性、碎片化、候选研究子图、增强检查、fold 验证或 graph-aware Metric 的科研意义. Do not use for generic graph coding, concrete UI or API design, implementation work, or unrelated HelixPipe architecture questions.
---

# HelixPipe Graph Diagnostics

## Establish authority

1. Read the applicable `AGENTS.md` completely before acting.
2. Read `docs/current_focus.md` to locate the active scientific question and
   latest checkpoint.
3. Treat current living docs, accepted ADRs, and
   `docs/architecture/decision_map.md` as architecture authority.
4. Treat this skill as workflow guidance only. Never use it as a second source
   of HelixPipe architecture truth.
5. Accept maintainer-confirmed and currently recorded conclusions as premises.
   Do not reopen them without new evidence.

## Load the smallest sufficient context

1. Follow the diagnostics reading order in `AGENTS.md`.
2. For ordinary diagnostics research, read the active diagnostics design note
   and the existing literature and library indexes.
3. Read the awareness model, design principles, glossary, or additional ADRs
   only when the question crosses one of those semantic boundaries.
4. Read `docs/notes/design/metric_execution.md` only for Metric API, execution
   routing, calculation-plan, or result-query questions.
5. Prefer current owner documents over historical working notes.
6. Do not perform a broad literature or library search. Read an original source
   only when a concrete scientific claim lacks support in the existing indexes.

## Identify the dialogue action

Classify the current request before answering:

- **Context restoration**: rebuild the current accepted position and resume the
  active scientific question.
- **Scientific design**: judge what evidence is useful for candidate research
  subgraphs, LayerModes, committed scopes, or folds.
- **Concept clarification**: explain one graph concept and its experimental
  relevance without expanding the whole design.
- **Recording**: write only maintainer-confirmed conclusions under the
  repository recording rules.
- **Review**: inspect an existing diff for consistency without reopening
  accepted design.

Do not turn one action into another. In particular, do not edit during
discussion and do not continue designing while recording.

## Analyze a diagnostics capability

For each proposed metric, operator, preset, or comparison:

1. Explain in direct Chinese what phenomenon it observes.
2. Explain why that phenomenon matters to the current experiment.
3. Only then introduce the formal graph-theory name, formula, or algorithm.
4. Identify the atomic evidence produced by the mechanical graph computation.
5. Separate that evidence from derived summaries and default projections.
6. State the bound graph world, GraphView, LayerMode, scope, object projection,
   and comparison reference required to interpret the result.
7. Check whether every object in the declared statistical domain contributes,
   is classified, or receives an explicit empty, inapplicable, or
   non-computable result.
8. Distinguish reusable graph-aware mechanics from experiment-aware selection
   of views, projections, references, and comparisons.
9. Identify any proposal that imports concrete biological content, final model
   scores, or researcher value judgments into a generic graph metric.
10. Prefer the smallest evidence set that can change a research decision. Do
    not build a metric catalogue for its own sake.

## Preserve the graph-aware boundary

- Treat graph-aware subjects as formal and statistical objects, not as
  drug-, protein-, disease-, sequence-, or structure-aware objects.
- Use only the information required by the calculation. A connectivity formula
  that needs nodes and edges must not depend on unrelated types or categories.
- Require rich, queryable Metric results; keep default summaries thin.
- Include isolated or empty cases as explicit results when they belong to the
  metric's declared domain.
- Treat HelixPipe diagnostics as evidence and comparison coordinates. Do not
  produce a universal graph-health verdict that replaces scientific judgment.
- Do not use downstream model performance to retroactively select or justify a
  graph scope inside graph diagnostics.

## Structure design responses

Use this compact order unless the maintainer asks for another form:

1. Restate the maintainer's claim and its boundary.
2. Give a direct judgment with the decisive reason.
3. Expand no more than the first layer of scientific consequences.
4. Mark accepted premises, unconfirmed deductions, provisional suggestions,
   and deferred questions clearly enough that they cannot be confused.
5. Propose one to three tightly related next questions when useful.
6. Report coarse checkpoint progress only after a question is genuinely
   settled.

Do not volunteer class layouts, fields, schemas, storage designs, APIs, concrete
interfaces, dashboards, or long implementation plans during semantic research
design.

## Record only on explicit instruction

When the maintainer says `记录一下`:

1. Record only the conclusions already confirmed before that instruction.
2. Follow the recording map, owner selection, minimal authority closure, and
   checkpoint cadence in `AGENTS.md`.
3. Do not add new deductions while writing.
4. Report what was recorded, which files changed, what remains unrecorded, and
   a small reviewable diff.
5. Do not commit or push unless the maintainer separately authorizes it.

## Finish with a boundary check

Before answering or recording, verify:

- the current scientific question remained in scope;
- accepted architecture was not silently reinterpreted;
- atomic evidence, summary, comparison semantics, and researcher judgment stayed
  distinct;
- existing evidence was reused before external research;
- no concrete implementation contract was invented prematurely.
