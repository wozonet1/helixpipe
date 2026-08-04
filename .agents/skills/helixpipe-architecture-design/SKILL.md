---
name: helixpipe-architecture-design
description: Restore authoritative HelixPipe architecture context and guide semantic boundary design. Use for architecture questions, ownership decisions, new or redefined concepts, cross-awareness boundaries, abstraction classification, design tradeoffs, or transitions from accepted semantics toward interfaces. Do not use for routine implementation, generic graph coding, recording an already accepted decision, or code review.
---

# HelixPipe Architecture Design

## Restore authority

1. Read the applicable `AGENTS.md`.
2. Read `docs/current_focus.md`.
3. Read `docs/architecture/decision_map.md`.
4. Identify and read the smallest direct owner set: the current living doc and accepted ADRs for the concept.
5. Read `docs/architecture/awareness_model.md` when the question creates, redefines, or crosses a root semantic boundary.
6. Treat summaries, memory, historical notes, and old replies only as navigation aids.

Classify the recovered state before reasoning:

- accepted premises;
- recent discussion not yet recorded;
- genuinely open questions;
- the smallest useful question for this turn.

Do not reopen accepted decisions without new evidence.

## Maintain the dialogue return point

Read the `当前对话恢复点` section in `docs/current_focus.md` when restoring an
active design discussion. Treat it as a navigation cursor, not architecture
authority.

When the maintainer corrects an interpretation or opens a tightly scoped side
question:

1. Preserve the current mainline as the return point.
2. Isolate the exact misunderstanding and only withdraw deductions affected by
   it.
3. Keep the clarification branch separate from accepted conclusions.
4. Resume the saved mainline after the branch closes unless the clarification
   materially changes the discussion order.

At the end of each substantive design turn, check whether the mainline, active
clarification, return point, or next question materially changed. If so, update
only the compact cursor in `docs/current_focus.md`:

```text
- 当前主线
- 当前澄清分支
- 澄清后返回
- 下一问题
- 状态
```

The maintainer has authorized these cursor updates as workflow-state
maintenance. Do not use that standing authorization to edit ADRs, living
architecture contracts, or glossary definitions. Do not update the cursor when
the response merely adds explanation without changing the return address.

Close a correction turn with a short `本轮澄清` and `返回主线` note when useful.

## Identify the dialogue action

Keep the current action explicit:

- concept clarification;
- semantic design;
- correction of an earlier interpretation;
- interface-readiness check;
- implementation-boundary proposal.

Do not turn discussion into recording or implementation. When the maintainer asks to record a settled decision, use `$helixpipe-design-recording`.

## Derive the semantic boundary

For architecture-level questions:

1. Identify the awareness with semantic authority.
2. State its native subject and the user question it owns.
3. Separate ownership of calculation, dependency, interpretation, presentation, Audit, and provenance.
4. Classify the proposed object using current project vocabulary: Capability, Component, Step, Pipeline, Core Object, Definition, Computation, Result, View, Metric, diagnostics layer, or exporter.
5. Explain why the boundary follows from the accepted invariants, not from implementation cost alone.
6. Surface another awareness's details only through the required provenance, Audit, or drill-down path.

Prefer existing abstractions and mature mechanical tools. Add a core abstraction only when it protects an accepted invariant, resolves a repeated boundary failure, or is required by the nearest end-to-end slice.

## Align a new root model

For a new, redefined, or cross-boundary concept, first present:

1. accepted premises;
2. the proposed root hypothesis;
3. hidden assumptions;
4. two to four direct consequences;
5. one decisive example or counterexample.

Hidden assumptions should cover, when relevant:

- whether the object survives normalization;
- who owns its root input;
- what information it can see;
- whether it computes, depends, interprets, or presents;
- whether it receives a Computation identity or remains an internal expression.

Pause for maintainer review only when different answers would materially change the root design. After the root model is confirmed, derive its immediate identity, dependency, Result, reuse, warning, Projection, and deferred boundaries together.

## Structure ordinary design responses

Use a compact form:

1. Restate the maintainer's claim and implicit boundary.
2. Give a direct judgment and decisive reason.
3. Explain no more than the first layer of consequences.
4. Mark accepted premises, unconfirmed deductions, provisional suggestions, and deferred decisions.
5. Propose one to three tightly related next questions when useful.

Use direct Chinese. Explain an English project term in Chinese on first use. Do not volunteer class layouts, fields, schemas, migrations, complete APIs, or long test matrices unless they can change the decision in front of the maintainer.

## Handle corrections and convergence

When the maintainer corrects an interpretation:

1. State what was misunderstood.
2. State which boundary changes.
3. Withdraw the deductions that no longer follow.
4. Update the shared model before proposing a replacement.

Run a broader consistency pass only at a convergence point: before an ADR, after an identity or dependency model stabilizes, before moving from semantics to interfaces, or when explicitly requested. Search for contradictions without reopening accepted decisions merely for completeness.

## Finish with a boundary check

Before answering, verify:

- current owner documents remained authoritative;
- a new inference was not silently promoted to accepted contract;
- semantic authority and implementation mechanics stayed separate;
- the answer remained at the requested design depth;
- no document or code was changed without the corresponding user action.
