---
name: helixpipe-review
description: Review HelixPipe code or documentation diffs against the current authoritative architecture, including read-only or adversarial reviews, submit-readiness judgments, unresolved review concerns, and scoped review handoffs. Use when the maintainer asks to review, audit, challenge, or decide whether a HelixPipe change is ready to submit. Do not use to implement fixes unless the maintainer separately asks for changes, or for unrelated generic code review.
---

# HelixPipe Review

Review the actual diff against the current accepted HelixPipe contract. Lead
with the submission verdict and concrete findings; do not use review as an
excuse to reopen accepted design decisions.

## Establish the Review Scope

1. Read the repository `AGENTS.md`.
2. Inspect `git status`, the current branch, and the latest commit.
3. Read the complete active diff, including untracked files in scope.
4. Read `docs/current_focus.md` and
   `docs/architecture/decision_map.md`.
5. Follow the Decision Map to the smallest set of direct owning ADRs and living
   documents needed to judge the change.
6. Distinguish current authority from historical notes, superseded ADR bodies,
   conversation summaries, and old handoff text.

Stay read-only unless the maintainer explicitly asks to fix the findings.

## Set the Review Contract

- Preserve any severity buckets or output format supplied by the maintainer.
- Identify the files and behaviors that make up the active review.
- Treat a deeper architecture discovery as blocking only when it invalidates
  the current diff. Put non-blocking discoveries in a parking lot.
- Do not let a generic best practice outweigh a documented project-specific
  tradeoff without a concrete failure mode.

## Review the Mainline

Check these concerns when they apply:

1. **Behavior change** — Does the diff do what it claims, including failure and
   boundary cases?
2. **Abstraction boundary** — Does semantic ownership remain with the correct
   awareness, Action, Component, Pipeline, View, Metric, or exporter?
3. **Audit and provenance ownership** — Are facts, manifests, graph anchors,
   scope transitions, and drill-down evidence authored by the correct owner?
4. **Computation and Result identity** — Are dependencies still expressed by
   Computation or Hub identity rather than storage bindings or Result values?
5. **Test coverage** — Is the changed contract proved at the narrowest useful
   level, with larger checks only where needed?
6. **Naming and documentation consistency** — Do names and current authority
   describe one model without reviving superseded vocabulary?

For graph diagnostics, Formula, Result Algebra, or scientific-evidence changes,
also use `$helixpipe-graph-diagnostics`. For a newly exposed semantic root
question, use `$helixpipe-architecture-design` to analyze that question, but do
not silently convert an accepted review contract into a redesign.

## Write Actionable Findings

Lead with `submit` or `do not submit`, qualified only when necessary.

For every blocking or actionable issue, include:

- severity;
- exact file and line;
- the two claims, behaviors, or contracts that conflict;
- the concrete consequence;
- the smallest repair that resolves the issue without broad redesign.

Separate direct evidence from inference. Do not report a speculative concern as
an established defect.

If there are no findings, say so plainly and state the remaining validation
gaps or risks. Do not invent low-value findings to make the review look
thorough.

## Maintain a Small Review State

Use a task-local checklist of files in the active diff. Mark a file complete
only after the whole file has been reviewed. If only one concern was checked,
record that under reviewed conclusions instead.

Keep these separate:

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

Do not create a permanent repository review ledger by default. Create a
temporary scoped note only when a review spans sessions or reviewers and cannot
be reconstructed cheaply.

## Verify the Verdict

- Re-read the final diff after any separately authorized fixes.
- Run `git diff --check`.
- Run the smallest targeted tests, type checks, lint, or documentation checks
  needed to support the verdict.
- State explicitly when a relevant check could not be run.
- Confirm that unreviewed files or unrelated worktree changes are not included
  in the verdict.

## Report

Return:

1. submission verdict;
2. findings ordered by severity;
3. files and concerns reviewed;
4. non-blocking parking-lot items;
5. validation performed and remaining gaps.
