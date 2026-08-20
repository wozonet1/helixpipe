# Bounded Prior-Art Workflow

Use this workflow only for one of two modes:

- **Design elicitation:** the maintainer has a recognizable but incompletely
  articulated technical shape, and a mature analogue could turn it into concrete
  “same here / different here / still uncertain” comparisons.
- **Interface check:** a root mechanism or cross-cutting boundary has converged,
  and the next step would commit Schema, API, IR, execution, persistence, or
  implementation structure.

The purpose is to provide comparison vocabulary and expose missing constraints,
established terminology, counterexamples, and known failure modes. It is not a
substitute for discovering the maintainer's intended semantics, and it is not a
general literature review.

## Frame the scan

Before searching:

1. State the mode, exact design question, and one or two uncertainties or risks
   the scan should test.
2. Freeze the current authority ledger so external vocabulary cannot replace
   HelixPipe's accepted semantic ownership.
3. Set a small evidence budget and stop condition. Prefer two to four
   authoritative primary sources such as official documentation, upstream design
   documents, standards, or research papers. Add a contrasting system only when
   it tests a real alternative.

## Separate evidence classes

Report these categories separately:

- accepted HelixPipe premises;
- externally evidenced behavior with direct source attribution;
- agent analogy or inference;
- candidate lessons, risks, terminology, or counterexamples awaiting a project
  decision;
- the exact current owner claim genuinely challenged, or an explicit statement
  that none is challenged.

In design-elicitation mode, use external systems as contrastive probes rather
than proposed answers. Ask which similarities and differences match the
maintainer's intended framework. A response is a maintainer-confirmed working
conclusion until explicitly recorded; accepting one similarity never imports
the rest of the external system.

## Stop and return

Stop when the analogue no longer reveals a meaningful distinction, or when more
sources no longer add boundary-changing evidence. Then return to the saved
HelixPipe mainline.

External precedent is evidence and a comparison aid, not semantic authority. It
never silently reopens an accepted decision, selects an interface, or becomes a
project contract. If evidence challenges an accepted answer, name the owner
claim and unchanged invariants, then resume architecture dialogue before any
recording or implementation.
