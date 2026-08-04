---
name: helixpipe-design-recording
description: Record maintainer-confirmed HelixPipe design decisions in their authoritative documents. Use when the maintainer explicitly asks to record, write down, document, formalize, or checkpoint a settled design conclusion, including “记录一下”. Handles owner selection, ADR lineage, minimal authority closure, overlap auditing, and reviewable reporting. Do not use to continue open-ended design, invent missing rationale, or modify implementation code.
---

# HelixPipe Design Recording

## Freeze the confirmed scope

1. Read the applicable `AGENTS.md`, `docs/current_focus.md`, and `docs/architecture/decision_map.md`.
2. Restate what was confirmed before the recording request.
3. Separate any follow-up question or new deduction from the recording scope.
4. When the decision revises accepted architecture, name the exact superseded
   owner claim and the invariants explicitly preserved.
5. Separate the confirmed semantic decision from candidate mechanisms, APIs,
   IR, backend choices, and other deferred details.
6. Do not extend the design while writing.

If the confirmed scope is not recoverable from the current discussion and authority documents, stop and ask one concise clarification. Do not manufacture an accepted decision.

## Select the authoritative owner

Choose by semantic ownership:

- current terminology: `docs/glossary.md`;
- cross-decision principle already established repeatedly: `docs/architecture/design_principles.md`;
- a decision that changes an accepted answer: a new ADR;
- current architecture contract: the owning living doc;
- decision location and lineage: `docs/architecture/decision_map.md`;
- unsettled exploration: `docs/notes/design/`;
- current mainline and next checkpoint: `docs/current_focus.md`.

Before creating or revising an ADR, read `docs/adr/README.md`. Preserve historical ADR bodies. When a later decision changes an accepted ADR, create a new ADR and add only the required status and supersession pointer to the old ADR.

Every complex checkpoint must have one full-derivation owner. Other files should contain only the current contract, terminology, status, or navigation pointer.

## Present a Recording Map

Before a complex multi-file record, briefly state:

- confirmed scope;
- the single full-derivation owner;
- expected ADR, living-doc, glossary, Decision Map, and current-focus links;
- the minimal synchronization closure;
- content explicitly not being recorded.

Treat the Recording Map as a visible execution brief, not another approval gate. Pause only if owner selection, supersession, or synchronization scope is genuinely ambiguous.

For a small change with one obvious owner and no lineage impact, one sentence describing the scope is sufficient.

## Preserve the complete decision

The full-derivation owner should preserve, when actually established:

1. decision;
2. concrete problem;
3. invariant;
4. derivation;
5. rejected alternative and its failure mode;
6. revisit condition.

Do not invent rejected alternatives or revisit conditions. Prefer a decisive counterexample over generic benefit language.

## Apply the minimal authority closure

Update only what must remain mutually consistent:

1. the full-derivation owner;
2. directly superseded ADR status pointers;
3. the short Decision Map index;
4. active living docs that currently depend on the decision;
5. the glossary when a core term changes;
6. current focus only when the active mainline or next checkpoint changes.

Allow secondary narrative notes to lag only when their historical status and current owner are explicit. Never leave conflicting current answers for Computation identity, Scope, Audit ownership, leakage, or exporter input boundaries.

## Run an overlap audit

For each new paragraph, identify its unique responsibility in that file. Remove duplicated derivation when ADR, living doc, glossary, design principles, and current focus repeat the same sequence, counterexample, or rationale.

Use links for traceability. Do not make several documents self-contained by copying the same full explanation.

Promote a rule into `design_principles.md` only when it has independently held across at least two accepted decisions or the maintainer explicitly elevates it.

## Verify the record

1. Inspect the complete diff.
2. Search for legacy terms or conflicting current answers affected by the decision.
3. Check ADR numbering, dates, status, forward links, and reverse supersession pointers.
4. Run `git diff --check`.
5. Confirm no implementation files or unrelated documents changed.

Do not commit or push unless the maintainer separately authorizes that action. After the maintainer approves the recorded diff, prefer one focused design-checkpoint commit before starting a new design mainline.

## Report the result

Report:

1. what was recorded;
2. which files changed;
3. which discussed content remained unrecorded;
4. the actual owner and reference relationships;
5. any deviation from the Recording Map;
6. a small reviewable diff summary;
7. verification performed.

If recorded changes remain under review, keep the next design mainline paused unless one or two tightly coupled questions are required to complete the same invariant.
