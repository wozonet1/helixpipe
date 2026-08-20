# HelixPipe ADR Lifecycle

本目录保存 HelixPipe 的 Architecture Decision Records（架构决策记录）。ADR 的职责是保留
某项决定在当时面对的问题、推导和取舍；它不是当前完整架构的唯一说明书。

当前架构应优先从 living docs 阅读：

- `docs/current_focus.md`
- `docs/architecture/decision_map.md`
- `docs/architecture/awareness_model.md`
- `docs/architecture/design_principles.md`
- `docs/glossary.md`
- `docs/project_structure.md`
- 当前仍有效的最新 ADR

## 编号与日期

ADR 编号是稳定引用身份，按正式记录顺序递增，不因后来发现某项决定形成得更早而重排。
ADR 可以分别记录：

- **决策形成日期**：该决定实际稳定下来的时间；
- **正式补录日期**：该决定被补写成 ADR 的时间。

后续 ADR 可以取代更早形成、但编号更小或更大的决定。时间关系由日期和取代关系表达，不通过
重命名既有 ADR 表达。

## 状态

- **Proposed**：仍在评审，尚未成为项目约束。
- **Accepted**：当前有效。
- **Superseded by ADR-xxx**：核心决定已被后续 ADR 取代；正文保留为历史记录。
- **Partially superseded by ADR-xxx**：部分决定仍有效，部分已由后续 ADR 接管。
- **Amended by ADR-xxx**：原决定仍有效，后续 ADR 增加了新的约束或局部后果。
- **Rejected**：曾正式考虑但没有采用。

若 ADR 被部分或完全取代，应在正文顶部简短列出：

```text
仍然有效：
- ...

已不再有效：
- ...

当前规则：
- 见 ADR-xxx。
```

状态说明只负责导航，不在旧 ADR 中重复后续 ADR 的完整模型。

决定生命周期与实现成熟度是两个正交维度。需要说明落地情况时，可以另写一行
`实现状态：概念性 / 部分实现 / 已实施 / API 延后`，但它不能代替上面的 ADR 状态，也不能因为
代码已经存在就把未经明确接受的决定标成 `Accepted`。实现状态变化通常更新当前 Decision Map、
implementation gap 或这行轻量导航；它不改写已接受 ADR 的历史决定正文。

## ADR 准入与接受

ADR 是独立架构问题及其稳定答案的决策记录，不是对话纪要、设计 checkpoint 日志或 Git 提交
日志。维护者要求“记录一下”只授权持久化已经确认的范围；它不预先指定记录载体，也不自动要求
新建 ADR 或把候选决定标为 Accepted。

新建 ADR（包括 Proposed ADR）前应同时确认：

1. 能准确写出它回答的根问题，以及该问题的语义 owner；
2. 它建立了新的独立架构答案，或者改变了已有 accepted answer；
3. 它影响语义所有权、身份、依赖、生命周期、公共契约、可复现性或其他持久架构边界，而不只是
   既有决定在一个具体实现中的应用；
4. 它不是例子补充、措辞澄清、实现证据、缺口记录，或原 ADR 已明确延后的 API、IR、backend、
   storage 等机制选择；
5. 会改变根答案的相邻分叉已经关闭，或已明确排除在本 ADR 的范围之外；
6. 候选决定、关键推导、保留不变量、决定性反例或失败路径，以及延后范围已经稳定到足以接受
   正式评审。

未通过上述门槛的内容应按责任写入现有 living doc、`docs/notes/design/`、current focus、roadmap、
implementation / documentation gaps，或者在没有新增信息时不产生文件改动。不要为了给一次讨论或
提交分配永久编号而创建 ADR。

通过上述准入门但尚未被明确接受的候选决定，只能标为 `Proposed`。维护者明确确认架构答案及其
接受状态后，才可标为 `Accepted`。`Proposed` ADR 在接受前可以重写、合并、拆分或放弃；只有明确
接受后，正文才进入下面的不可变性规则。创建文件、加入暂存区或形成 Git commit 都不会自动改变
ADR 状态。一个 ADR 一个 focused commit 可以提高可审查性，但它不是 ADR 准入或接受的证据。

## 不可变性规则

Accepted ADR 原则上保持不可变。允许直接修改的内容仅包括：

- 错字、断链和错误引用；
- 不改变原决定的局部澄清；
- 顶部状态、取代关系和一两句后续局部后果。

如果后续决定改变了原问题的答案，应新增 ADR，而不是把新推导回填进旧正文。旧 ADR 应继续
保留当时的术语、约束、拒绝路径和实现背景，即使这些内容已经不再指导当前实现。

新增 ADR 应明确它取代或修订哪些旧决定，并保存足够动机，使没有参与讨论的读者能够重新推导
当前边界。不要为了术语同步让旧 ADR 显得提前知道未来。

## Awareness 关联

ADR-012 及之后的 ADR 应在顶部说明其根问题由哪一种 awareness 主导解释。这个信息用于保存决定
的认识起点，不是给正文每个子结论机械贴标签。ADR-025 起，当前术语使用
`Semantic authority`；历史 ADR 的 `Governing` 标签保持原样。

新 ADR 必须使用：

```text
Awareness basis:
- Semantic authority: 对原生问题拥有最终语义解释权的 awareness
- Supporting: 只有确实改变关键推导时才列出
- Recorded as: decision-time reasoning
```

若 ADR 本身定义 cross-awareness root model，应明确写出它讨论的是 awareness 关系，并逐一说明
参与者保留的原生语义主导权；不得因为 Experiment 是动机根，就把它写成其他 awareness 原生问题
的主导者。

旧 ADR 若当时已经以相同关注方式推导，可以继续使用 `Awareness basis`，并说明当前名称何时
形成。若只是后来能够用 awareness 重新解释，则使用：

```text
Current awareness mapping:
- Semantic authority: ...
- Supporting: ...
- Mapping note: YYYY-MM-DD retrospective index; original body is unchanged.
```

ADR-011 以前默认不回填头部。只有某项旧决定与当前架构的关系对理解不可缺少时，才由
`docs/architecture/decision_map.md` 从当前决定指向它。若一篇 ADR 的多个根决定必须由完全不同的
semantic authority 才能解释，应先检查它是否混合了本应分开的原生问题。

## ADR 与 living docs 的分工

- ADR 回答：“当时为什么作出这个决定，后来由谁改变？”
- living docs 回答：“现在实现和设计应遵守什么？”
- `docs/architecture/decision_map.md` 只保存当前决定的短索引和 owner，不复制完整推导。
- working notes 保存尚未稳定的接口、命名、后端和实现探索。
- roadmap 保存已经认可但尚未进入当前实现主线的未来能力。
- implementation gaps 只保存能够从当前代码或当前契约确认的具体缺口，不保存一般愿景。
