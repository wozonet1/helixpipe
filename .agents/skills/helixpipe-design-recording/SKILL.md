---
name: helixpipe-design-recording
description: Classify and record maintainer-confirmed HelixPipe design conclusions in their authoritative owners. Use when the maintainer explicitly asks to record, write down, document, formalize, or checkpoint settled content, including “记录一下”. Handles no-change, note, gap, living-doc, Proposed ADR, and Accepted ADR outcomes; creates a new ADR only when its admission gate passes and marks it Accepted only after explicit confirmation. Do not use to continue open-ended design, invent missing rationale, or modify implementation code.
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

## Classify the recording disposition

A recording request authorizes writing the settled scope, but does not imply
that a durable change, a new ADR, or Accepted status is required. Before
selecting files, choose one disposition:

1. no durable change because the current owner already records the same answer;
2. current-focus checkpoint;
3. design note, implementation gap, or documentation gap;
4. update to an existing living owner or glossary;
5. non-semantic clarification or lineage metadata on an existing ADR;
6. Proposed ADR for a concrete decision candidate still under review;
7. new Accepted ADR for a confirmed decision that passes the admission gate.

Respect an explicitly requested target when it is a valid semantic owner. If it
is not, explain the ownership mismatch and use the nearest valid disposition
within the authorized scope.

## Apply the ADR admission and acceptance gate

Create a new ADR, including a Proposed ADR, only when all of the following
admission conditions are true:

1. the exact root architecture question and its semantic owner can be named;
2. the conclusion establishes a new independently meaningful architecture
   answer or changes an existing accepted answer;
3. the conclusion affects a durable boundary such as semantic ownership,
   identity, dependency, lifecycle, public contract, or reproducibility;
4. it is not merely an application of an accepted rule, an example, wording
   clarification, implementation evidence, gap, or a previously deferred API,
   IR, backend, storage, or other mechanism choice;
5. material adjacent forks that could change the root answer are closed or
   explicitly outside this ADR;
6. the candidate decision, key derivation, preserved invariants, decisive
   counterexample or failure path, and deferred scope are stable enough for
   formal review.

If any admission condition fails, do not create an ADR. Use the classified note,
gap, living owner, or no-change outcome instead. If all admission conditions
pass but the maintainer has not explicitly confirmed acceptance, the ADR can
only be Proposed. Mark it Accepted only after the maintainer explicitly
confirms both the architecture answer and its acceptance status. A Git commit,
staged file, completed discussion round, or request for a checkpoint is never
evidence of architectural acceptance.

When new evidence changes the answer of an Accepted ADR, create a new ADR and
preserve the old body. When the answer is unchanged, prefer a permitted local
clarification or the current living owner rather than manufacturing lineage.

## Select the authoritative owner

Choose by semantic ownership:

- current terminology: `docs/glossary.md`;
- cross-decision principle already established repeatedly: `docs/architecture/design_principles.md`;
- a new independent decision that passes the ADR gate: a Proposed or Accepted ADR according to its explicitly confirmed status;
- a decision that changes an accepted answer and passes the ADR gate: a new ADR with explicit supersession lineage;
- current architecture contract: the owning living doc;
- decision location and lineage: `docs/architecture/decision_map.md`;
- unsettled exploration: `docs/notes/design/`;
- verified implementation or documentation mismatch: the applicable gap owner;
- current mainline and next checkpoint: `docs/current_focus.md`.

Before creating or revising an ADR, read `docs/adr/README.md`. Preserve historical ADR bodies. When a later decision changes an accepted ADR, create a new ADR and add only the required status and supersession pointer to the old ADR.

Every complex durable record must reuse or identify one full-derivation owner.
A checkpoint does not require a new full-derivation document when an existing
owner already contains the decision. Other files should contain only the
current contract, terminology, status, or navigation pointer.

## Present a Recording Map

Before a complex multi-file record, briefly state:

- confirmed scope;
- selected recording disposition and, for an ADR, the admission result and explicit status;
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

Do not commit or push unless the maintainer separately authorizes that action.
Git commit and ADR acceptance remain separate events: committing a Proposed ADR
does not make it Accepted, and a focused commit is not admission evidence. After
the maintainer approves the recorded diff, prefer one focused
design-checkpoint commit before starting a new design mainline.

## Report the result

Report:

1. the selected recording disposition and why it passed or did not require the ADR gate;
2. what was recorded;
3. which files changed;
4. which discussed content remained unrecorded;
5. the actual owner and reference relationships;
6. any deviation from the Recording Map;
7. a small reviewable diff summary;
8. verification performed.

If recorded changes remain under review, keep the next design mainline paused unless one or two tightly coupled questions are required to complete the same invariant.
