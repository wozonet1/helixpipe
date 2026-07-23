# HelixPipe Agent Notes

This file is the repo-local handoff contract for coding agents working in this
checkout. Keep it short and specific to HelixPipe. Do not copy broad runtime or
OMX operating manuals into this file.

## Before Changing Code

- Start by reading `docs/current_focus.md`.
- For design-heavy work, explain the semantic boundary first: who owns the
  concept, why the boundary exists, and whether the object is a capability,
  component, step, pipeline, diagnostics layer, exporter, or core object.
- For architecture-level design, read `docs/architecture/awareness_model.md` and derive the
  boundary from the awareness with semantic authority before proposing objects or APIs.
  Identify the awareness's native subject and user question, then decide whether
  another awareness's native details must explicitly surface through Audit,
  provenance, or drill-down. Biology-aware factual validity and experiment-aware
  experimental validity are not containment layers. Do not use cost or
  implementation convenience as the root reason when the awareness model
  already determines the boundary.
- After canonical graph compilation, treat graph-aware checks as a continuing
  validation line for each graph world and each LayerMode, committed graph
  scope, sampling, or model-subgraph result. Reuse an existing MetricResult
  when the applicable bound computation identity is unchanged; otherwise run
  the applicable DiagnosticPack / Metric preset before model or export consumption. Explicitly
  record an inapplicable / skipped reason instead of silently omitting the
  diagnostics boundary. Augmentation is a sibling graph-world fork, not a
  standalone diagnostics stage.
- For design-heavy or boundary-sensitive code changes, stop after inspection
  and a concrete change proposal; wait for the maintainer's explicit approval
  before editing implementation files. Routine read-only inspection and
  non-code handoff notes may proceed.
- If the user says "记录一下" and then asks a follow-up question, record only
  the settled point before the question. Treat the follow-up question as a
  discussion request, not as permission to edit more files.
- When a design discussion stabilizes into an accepted boundary, record the
  current rule in the owning living doc. If the decision deserves a durable
  decision record, create a new ADR with the full explanation, then add a short
  pointer to `docs/architecture/decision_map.md`. Do not duplicate long rationale there.
- Before creating or revising an ADR, read `docs/adr/README.md`. ADRs preserve
  the problem, derivation, and decision as understood at that time; living docs
  preserve the complete current architecture. If a later decision changes an
  accepted ADR's answer, create a new ADR and add a short status / supersession
  notice to the old ADR. Do not rewrite the old body to make it anticipate the
  newer architecture. Keep ADR numbers stable in formal record order; express
  earlier decision formation through dates and supersession links, not
  renumbering.
- For computation identity and reuse discussions, default to the cross-cutting
  declaration -> bound Computation -> Result model. A Computation binds
  `Data + Action / Policy + thin Context / ComputationHub +
  behavior-affecting conditions`; Result / materialization is indexed by that
  identity but does not define it. Treat policy and execution as one semantic
  action even when their code is split, and do not confuse semantic context
  with a previous physical table, display position, worker order, or storage
  binding.
- A design record is not complete merely because it preserves the final
  decision. The owning document must preserve enough motivation that a future
  reader who did not join the discussion can re-derive the boundary and avoid
  reopening an already-rejected path. Before finishing a design record, check:

  ```text
  1. Decision
     What was decided?

  2. Problem
     What concrete problem required this decision?

  3. Invariant
     What must remain true regardless of implementation?

  4. Derivation
     Why does the decision follow from the constraints?

  5. Rejected alternative
     What attractive alternative was considered, and exactly where does it fail?

  6. Revisit condition
     What new evidence or changed constraint would justify reopening the decision?
  ```

  Do not invent rejected alternatives or revisit conditions that were not
  actually established. Prefer a concrete counterexample or failure mode over
  a generic benefit statement. Keep the full derivation in the owning document;
  `docs/architecture/decision_map.md` and `docs/current_focus.md` should retain only the
  shortest rationale needed to locate and understand that decision.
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
- Treat primary-maintainer complexity as a real architecture constraint. A
  future-compatible semantic boundary does not authorize implementing every
  future capability now. After a root abstraction converges, prefer the nearest
  end-to-end vertical slice and implementation evidence. Add another core
  abstraction only when it protects an established invariant or decisive
  counterexample, removes a repeated boundary failure, or is required by that
  slice; continue to reuse mature tools for mechanical platform abilities.
- During the current agile design phase, write new docstrings and local code
  comments in Chinese by default so the maintainer can review intent quickly.
  A later release-polish pass may translate public-facing docs and docstrings
  into English consistently.

## 上下文恢复与专题切换

- 会话开始、长时间中断后恢复或上下文被压缩时，先用 `docs/current_focus.md` 恢复当前主线，
  再用 `docs/architecture/decision_map.md` 定位当前概念的 owning ADR 与 owning living doc。
  若维护者给出了 checkpoint、branch 或工作区预期，同时核对实际 git 状态。对话摘要、memory、
  旧回复和交接文字只作为定位入口，不能替代当前权威文档成为架构依据。
- Agent 负责判断当前掌握程度是否足以作出实质设计判断，不要求维护者在交接时逐一列出所有
  需要阅读的 ADR。出现以下任一情况时，默认重新阅读最小的直接 owner 集合，不先向维护者询问：
  1. 当前只掌握摘要、二手转述或历史 working note；
  2. 无法清楚区分已经接受的前提、最近未记录的讨论与真正开放的问题；
  3. 话题跨越了根语义边界，例如从科研指标进入 Formula、从 Formula 进入 Comparison / Delta、
     从语义设计进入 API 或实现；
  4. 新方案看起来需要重新定义已有核心概念，或与记忆中的 ADR 结论存在张力；
  5. 上下文压缩、会话切换或较长时间间隔使既有细节可能已经丢失。
- 重读应按不确定性和决策风险选择范围：优先完整阅读直接 owning ADR / living doc，再按其中引用
  补充 glossary、延后设计记录或直接决定链。不要为了形式完整机械重读所有 ADR；若同一专题在
  当前会话中连续推进、直接 owner 已完整阅读且没有新的边界变化，可以继续使用已恢复的上下文。
- 第一次进入或重新进入一个专题时，先在内部完成一次状态归类，并在需要帮助维护者校准时简短
  报告：`已接受前提`、`最近讨论但尚未记录`、`真正开放问题`、`本轮建议`。已经由当前权威文档
  决定的问题应直接改列为前提，不得因为摘要不完整而重新论证；Agent 的新推导不得静默升级为
  accepted contract。
- 话题切换检查是 Agent 的正常工作，不是新的审批关卡。完成必要阅读后应直接给出范围适中的
  判断或方案；只有不同解释会明显改变根设计时，才按本文件的澄清规则暂停询问维护者。

## Design Discussion Output Discipline

- Think as deeply as needed, but expose only what the maintainer needs for the
  current decision. Do not equate stronger reasoning with a longer answer.
- First identify the current dialogue action: concept clarification, design
  discussion, recording, implementation, or review. Do not turn a local design
  judgment into a whole-system plan, or a recording request into permission to
  continue designing beyond the settled scope.
- For ordinary design discussion, default to this compact shape:

  ```text
  1. Understanding
     Restate the maintainer's actual claim and its important implicit boundary.

  2. Judgment
     Say agree, partly agree, or disagree, with the decisive reason.

  3. Direct implications
     Expand only the first layer of consequences, usually no more than three.

  4. Next questions
     When useful, propose one to three tightly related unresolved design
     questions that can be derived directly from the accepted top-level design.

  5. Checkpoint progress
     Report coarse progress only after the maintainer has confirmed that a
     design question is genuinely settled. Use it as occasional encouragement
     toward the next reasonable commit/checkpoint, not as a mandatory status
     field in every response.
  ```

  This is a default output shape, not a requirement to discuss only one fact per
  turn. The preferred rhythm is one to three tightly coupled questions per
  round when their common root is already stable. Do not artificially serialize
  small deductions that follow directly from accepted architecture. The
  checkpoint progress is a motivational orientation signal, not a precise
  project-control metric. Do not report it during clarification, correction of
  an agent misunderstanding, exploration of counterexamples, or rework. Keep
  internal recalibration private instead of announcing percentage regressions.
  When a stable question is completed, report progress coarsely from confirmed
  conclusions and the few remaining design questions.
- 维护者不需要先掌握完整设计地图再决定下一步问什么。Agent 应根据当前权威文档、已经接受的
  前提、尚未记录的讨论和最近的纵向切片，主动选择下一组最值得设计或分析的一至三个同根问题，
  并先说明为什么现在讨论它们，而不是把整个开放问题空间交给维护者自行导航。
- 对新的、重新定义的或跨越根语义边界的概念，采用两阶段的根模型对齐节奏：

  1. **根模型阶段：** 先列出 `已接受前提`、`本轮建议的根假设`、`Agent 正在依赖的隐藏假设`，
     再只向前推导二至四步直接后果，并给出一个足以检验根模型的例子或反例。隐藏假设尤其要
     暴露对象在规范化后是否保留、谁拥有根输入、对象能够看见什么、它负责计算 / 依赖 / 解释 /
     呈现中的哪一部分。此阶段停下来让维护者尽早审阅根模型；不要提前设计坐标、冲突规则、
     class、field、schema、API 或遥远后果。
  2. **展开阶段：** 维护者确认根模型后，Agent 应一次性速通由它直接导出的 identity、依赖、
     Result、复用、警告、Projection 和延后边界等相关后果，不要机械地逐点请求确认。只有新发现
     的歧义会实质改变根设计时，才重新暂停并回到根模型阶段。

  这不是对已经接受架构的重复审批关卡。当前 ADR、living doc 或维护者已确认的根模型应直接列为
  `已接受前提` 并继续推导；只有真正新增、重定义或跨边界的部分需要停下来对齐。
- Distinguish design status explicitly enough that readers can tell apart:
  already accepted premises, direct but unconfirmed deductions, provisional
  suggestions, and deliberately deferred decisions. Never allow a new agent
  inference to silently become an accepted project contract.
- When the maintainer corrects an interpretation, first state exactly what was
  misunderstood, which boundary the correction changes, and which earlier
  deductions no longer follow. Update the shared model before proposing a
  larger replacement design; do not defend or repeat the superseded reading.
- Do not volunteer full class layouts, storage schemas, API fields, migrations,
  test matrices, naming alternatives, or long risk lists during semantic design
  unless one of them can change the current decision or the maintainer asks for
  that level. Acknowledge downstream impact briefly and defer its expansion.
- Recording and discussion are separate operations. On "记录一下", record only
  the accepted scope and its established motivation, invariant, derivation,
  rejected path, and revisit condition. Do not add newly invented design while
  writing. Report what was recorded, where, and what remains deferred.
- Reserve broad consistency or higher-reasoning passes for convergence points:
  before an ADR, after an identity/dependency DAG stabilizes, when several docs
  may conflict, before moving from semantics to interfaces or implementation,
  or when the maintainer explicitly requests an adversarial architecture check.
  These passes search for contradictions and omissions; they do not reopen
  accepted decisions without new evidence.
- Before adding any paragraph to a design response, ask whether it can affect
  the decision currently in front of the maintainer. If not, omit or defer it.

## Design Recording and Checkpoint Cadence

- 默认以一至三个同根设计问题为一轮。讨论得到稳定结论后，只有维护者明确说“记录一下”，
  才修改正式文档；记录时只写已经确认的结论及其既有动机、不变量、推导、拒绝路径和重审
  条件，不在写文档的过程中继续扩展设计。
- 复杂记录在修改前先向维护者给出简短 `Recording Map`，至少说明：本次 confirmed scope、
  唯一的 full-derivation owner、ADR / living doc / glossary / Decision Map 之间预期新增或改变的
  引用关系、最小同步闭包，以及明确不记录的内容。适用情形包括：新增或取代 ADR、同时修改多个
  当前权威文档、改变核心术语或 decision lineage、以及全局一致性收敛点。`Recording Map` 默认是
  执行前的可见说明，不是额外审批关卡；只有文档 owner、取代关系或同步范围存在实质分歧时才
  暂停。
- 每个复杂 design checkpoint 只能有一个保存完整问题、推导、拒绝路径、决定性反例和重审条件的
  `full-derivation owner`。新增 ADR 改变或正式确立已接受答案时，通常由该 ADR 承担；没有 ADR
  时，才由 owning living doc 承担。Living doc 只保存脱离历史仍必须直接看到的当前契约，并链接
  到完整推导；不得为了“自包含”再次按相同顺序复制动机、反例和拒绝路径。
- 新结论只有已经在至少两个相互独立的 accepted decisions 中反复成立，或维护者明确把它提升为
  跨决定原则时，才写入 `docs/architecture/design_principles.md`。单个新 ADR 的直接结论先留在
  ADR 与 owning living doc，不因“以后可能长期成立”提前复制成 design principle。
- 复杂记录结束前执行一次 `overlap audit`：为每个新增段落说明它在当前文件中的独有职责。若 ADR、
  living doc 和 design principle 出现相同的子问题顺序、反例、例子或连续近义段落，保留唯一完整
  owner，把其他文件压缩为当前规则、术语或导航指针。可追溯性通过链接实现，不通过复制完整论证
  实现。
- 简单局部记录按需简化。若只修改一个 owner 明确的文件、不改变 ADR 状态或跨文档引用，也不
  引入新的同步义务，只需一句话说明记录范围即可，不必机械生成完整 `Recording Map`。同样，
  记录后只有复杂记录才需要报告实际引用关系及其相对计划的偏差；单文件小修改继续使用下面的
  普通结果、文件、未记录内容和小 diff 报告。
- 每次记录后立即向维护者说明：
  1. 本次记录了什么；
  2. 修改了哪些文件；
  3. 哪些内容仍然只是讨论、没有写入；
  4. 一份规模较小、便于当场审核的 diff。
- 每次记录默认只完成“最小权威闭环”，不要自动把一次局部决定传播成全局措辞整理。最小闭环
  包括：承载完整决定的 ADR 或 owning living doc、被取代 ADR 顶部的状态 / 指针、
  `docs/architecture/decision_map.md` 的短索引，以及当前仍在直接依赖该结论的活跃设计记录。
  核心术语含义发生变化时，同一 checkpoint 还应更新 `docs/glossary.md`，或至少在那里留下明确的
  supersession 指针。
- 按内容所有权选择记录目标，不要仅因为某个文件刚被打开就把决定写进去：
  - 当前术语定义写入 `docs/glossary.md`；
  - 跨多个决定长期成立的规则写入 `docs/architecture/design_principles.md`；
  - 改变已接受问题答案的决定新建 ADR，并在被直接改变的旧 ADR 顶部标记 amended /
    partially superseded / superseded；
  - 当前决定的位置与 owner 写入 `docs/architecture/decision_map.md`；
  - 尚未稳定的探索留在 `docs/notes/design/`；
  - 当前主线与下一 checkpoint 才写入 `docs/current_focus.md`。
- 具有 ADR 决定历史的核心概念必须保持可双向追溯，但不要建立所有 ADR 之间的全连接引用：
  - 新 ADR 明确链接它直接补充、修订或取代的旧 ADR；
  - 被直接改变的旧 ADR 顶部反向指向新 ADR；
  - glossary 保存当前定义；若定义经过多个 ADR 实质演进，再按时间顺序列出最小 decision
    lineage，只包含引入、正式定义、修订、取代或显著强化语义的里程碑，不收集普通提及；
  - Decision Map 指向当前 owning living docs 与主要决定链，不复制完整历史；
  - 记录结束前检查是否仍有两个当前权威文档给出冲突答案。
- 允许次要叙述性文档暂时落后，但这种脱节必须显式、可定位且有收敛点：旧文档不得继续以当前
  权威答案的姿态给出相反结论；应通过状态、指针或历史说明表明最新决定在哪里。不得让
  Computation identity、Scope、Audit ownership、leakage 或 exporter 输入边界在两个当前权威
  文档中同时保留冲突答案。
- 全局一致性同步只在收敛点进行，例如一个根抽象整体稳定、即将从语义进入 API / 实现、准备
  重要 milestone / merge，旧术语已经持续误导后续工作，或维护者明确要求全局一致性审查。
  此时再集中同步 awareness model、design principles、次要 working notes 和延后实现笔记；
  不把这种全局整理附加到每一次普通“记录一下”。
- 维护者当场审核后，立即修正发现的问题。维护者明确确认当前记录无误后，应先用一个范围
  清楚的 commit 完成该次 design checkpoint，再进入下一组设计问题。一个 commit 应尽量对应
  一个设计根问题，避免在长时间讨论后一次回填大量文档。
- 只要存在“已经记录、但尚未完成审核—修正—提交闭环”的文档改动，原则上暂停新的设计
  主线。先完成当前 checkpoint，避免审核者在脱离刚刚参与的推导上下文后面对不断扩张的 diff。
- 唯一的常规例外是：当前结论单独记录会形成残缺不变量，必须再敲定一至两个紧密相关问题
  才能形成完整设计记录。此时可以暂缓一次提交，但新增讨论必须保持在同一个设计根问题内；
  不得因为尚未提交而继续滚入身份、储存、API 或其他独立主题。

## Current Diagnostics Design Focus

- For this worktree, after `docs/current_focus.md`, read ADR-017, ADR-018,
  ADR-019, `docs/notes/references/graph_diagnostics_literature.md`,
  `docs/notes/references/graph_diagnostics_libraries.md`, and
  `docs/notes/design/graph_diagnostics.md` before continuing design
  work. Read `docs/notes/design/metric_execution.md` only when the
  discussion enters Metric API, execution routing, or result-query design.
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
  `GraphScopeDefinition`, `GraphViewExpression`, `LayerMode`,
  `MetricFormula`, `Result Algebra`, `Graph Anchor`, and the typed expression
  plan are the current conceptual vocabulary. Names and APIs explicitly marked
  deferred in the working notes are not accepted implementation contracts.
- Reuse mature libraries and backends for mechanical graph algorithms, query
  execution, storage, and drawing. HelixPipe owns experimental identity, scope,
  LayerMode, task projections, provenance, comparison coordinates, and
  reproducible semantics.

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

During a review, keep a short task-local checklist:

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

The task-local checklist should include the files in the current diff. Use
Markdown links for file names. When the user says a file has been checked, mark
that file as done. If only a specific concern inside a file has been checked,
record it under reviewed conclusions instead of marking the whole file done.

Do not maintain a permanent repo-level review ledger by default. The current
task, uncommitted diff, and git checkpoint normally preserve enough state for
small review-fix-commit loops. If a review genuinely spans sessions or multiple
reviewers and cannot be reconstructed cheaply, create a temporary scoped review
note; remove or archive it when that review closes.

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
  It may recursively compose components or other steps, but it does not own a
  stable ResultBundle or cross-run reproduction identity. Runtime step returns
  are temporary orchestration values. Stable overviews should be projected from
  facts rather than becoming a second fact source.
- `Pipeline`: the root composite Computation for a semantically self-contained,
  independently checkpointable artifact. It owns run-level flow, artifact
  lifecycle, diagnostics scheduling, and its audit append points/segment. The
  root run orchestrator owns the shared run-level `AuditLedger`; a standalone
  Pipeline may create a local ledger. A downstream pipeline depends on the upstream PipelineComputationID,
  not its internal step/component DAG or ResultBundle.
- `Core Object`: long-lived state or shared domain object such as `IDMapper`,
  `InteractionStore`, `SelectorExecutor`, or `StructureProvider`.

Computation and Result are separate layers. Logical dependency nodes are
producer ComputationIDs or non-executing ComputationHubIDs; FoldPlanID is a
domain-specific ParallelComputationHubID. `ResultRecord` / `ResultBundle` is an execution-time
storage, checkpoint, integrity, and user-reading binding indexed by that ID.
Do not introduce ResultRef or named result outputs as downstream dependency
nodes. A result may be absent, rematerialized, or moved to an equivalent backend
without changing the Computation DAG.

Thin dependency hubs have two distinct relations even if they later share one
implementation family: a parallel hub groups independent keyed computations,
while a sequential hub records causally ordered children inside one root
composition. Hubs do not execute and do not own ResultBundles. Pipeline
definitions canonicalize Step nesting into a Component / hub DAG;
DiagnosticPack hubs organize formal Metric evidence while the full typed
ancestry may also contain GraphViewComputations, including predeclared
Metric -> View -> Metric chains. Their internal hubs do not mix the two
responsibility domains. Data-changing mainline is the Pipeline interpretation
of sequential order, not the generic Hub definition.

`GraphScopeDefinition` defines a reusable read-only positive graph scope and
remains independent of a concrete LayerMode. `GraphViewExpression` is the
broader semantic category for any typed expression that returns a valid
GraphView; a bound GraphViewComputation promotes one such expression when it
needs independent dependency, reuse, or replay identity. A View or Metric can provide policy evidence to a Component,
but only the owning Component can advance the data-changing mainline. When an
owning Pipeline fixes a bound View as the committed downstream model-input
graph, it establishes a Committed Scope Transition, not a second "mainline
View" kind. A scope-bearing GraphViewComputation may also establish a read-only
Query Scope Transition. Both are derived relationship metadata with
`preserving` or `narrowing` kind, not Actions or Computations. Query / Metric
dependency chains remain traceable even when they never advance the mainline.
Do not promote diagnostics results into the mainline by themselves.

Metric is the smallest independently meaningful read-only statistic, not
Diagnostics by itself. DiagnosticPack is the root Metric / hub composition and
the default public execution, dependency, checkpoint, summary, and query
boundary. Internal MetricComputationIDs remain available for Pack-local DAG,
reuse, invalidation, and drill-down. If a Component consumes DiagnosticPack
evidence and changes the data world, that evidence belongs to the Component's
policy workflow rather than a terminal diagnostics branch. Classify the
workflow by its terminal effect; do not use "leaf Computation" as an object
category.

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
- `AuditLedger` is the append-only run-level fact container. The root run
  orchestrator owns the shared ledger; a standalone Pipeline may create a local
  ledger. Pipelines own their append points/segments. Components return facts
  and must not hold or mutate the ledger.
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
- If a source record is kept, dropped, resolved, filtered, or materially sampled
  by a data-affecting Component, that Component owns the AuditFact explanation,
  not an exporter. Normal research-scope selection and fold task projections
  belong in manifest / provenance / Metrics and must not be rewritten as drop
  AuditFacts.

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
  policy selection happen before this freeze boundary. Task-independent
  augmentation layers needed for candidate selection are stored with this
  self-contained artifact; each bound GraphViewComputation resolves a LayerMode
  containing base relations plus selected augmentation relation layers, while
  GraphScopeDefinition remains the reusable positive scope declaration.
- `TaskGraph`: task-specific experimental view: fold, train/test role, masks,
  labels, negative samples, evaluation scope, pool scope, cold-start sets.

There is no required standalone augmentation pipeline. Base and base-plus-
augmentation experiments bind different LayerModes on the same frozen research
graph. Fold-specific or leakage-constrained enhanced edges stay inside the
per-fold task graph pipeline as task-local deltas.

Sample / select / freeze happens before fold split. All folds share one frozen
research graph and use one FoldTaskGraph PipelineDefinition instantiated as
independent per-fold PipelineComputations. FoldPlan is a thin parallel keyed hub
over those computations, not a Pipeline, Result, or dependency of its children.

Per-fold roles come from named QueryViews over a shared split assignment, not
from globally copied row-level role fields or from the Definition formula alone.
Existing canonical positive relations may be exposed as named target Views;
negative samples require an explicit producer Computation. Exporters consume the
already committed model-input graph, named target sets, and diagnostics evidence.
If a format requires further graph-member removal, establish a model-specific
committed scope and applicable diagnostics upstream instead of hiding the change
inside the exporter.

Along one comparable mainline graph layer, scope can only stay equal or narrow.
ScopeState jointly tracks canonical entity and canonical base-relation
membership, and retained relation endpoints must remain in the entity set.
Scope-bearing GraphViewComputations create read-only Query Scope Transitions;
an owning Component / Pipeline creates a Committed Scope Transition only when
it semantically adopts the result ScopeState as an authoritative downstream
scope. Physical materialization does not decide that distinction. Transitions
are `preserving` or `narrowing`, and only Committed Scope Transitions trigger
the downstream diagnostics obligation. Augmentation is modeled as a sibling
fork and LayerMode difference, not in-place scope expansion. Facts rejected
during compilation belong to Audit and never enter PhysicalGraph. Valid
physical facts omitted from one research subgraph, and frozen facts hidden in
one fold, remain valid facts and must not be rewritten as drop AuditFacts.

## Verification

For current audit/entity-validation work, the target regression command is:

```text
env PYTHONPATH=src /e/zhucj/envs/nasnet-gnn/bin/python -m pytest tests/data_processing/services/test_entity_validator.py tests/data_processing/services/test_molecules_by_properties.py tests/data_processing/services/test_id_validation_service.py tests/diagnostics/test_audit.py tests/pipelines/test_main_pipeline.py
```

Known warnings from protobuf, pandas, numpy, and TensorFlow-related imports may
appear in this environment. Do not report completion unless tests pass or you
clearly explain what could not be run.
