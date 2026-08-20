# HelixPipe Documentation Gaps

> 本文件记录已经由当前仓库文档、代码或 Git 状态证实，但尚未闭合的文档一致性、历史可恢复性与
> fork-readiness 差距。它不重新决定架构，也不把候选修复方案提升为已接受契约。

## 收录边界

一项问题进入本文件，需要同时满足：

1. 当前文档、代码或 Git 状态能够提供具体证据；
2. 问题会让维护者或未来 fork 开发者得到冲突、过时或难以定位的当前答案；
3. 具体修复尚未完成，或修复前仍需一次有范围的确认；
4. 问题不属于 [`implementation_gaps.md`](implementation_gaps.md) 所拥有的实现差距，也不属于
   [`roadmap.md`](roadmap.md) 所拥有的未来能力。

本文件只拥有问题状态。当前架构继续由 living docs、Glossary 与已接受 ADR 拥有；历史推导继续由
ADR 拥有。问题闭合后删除对应条目，由修复 diff、Git 历史和必要测试保存完成证据。

## P2：未来 fork 开发者难以判断实现落点

### Decision Map 的实现成熟度覆盖仍不完整

- **观察到的差距：** [`adr/README.md`](adr/README.md) 已把 ADR 决定状态与实现成熟度明确为两个
  正交维度，Decision Map 的 D38 也已示范在一个当前入口中同时呈现 accepted decision 与
  implemented / migrating 边界；但其余条目仍混用 `Status` 表达决定接受、实现开始、API 延后与
  conceptual contract，尚未完成全量一致化和 code / test anchor 回填。
- **具体后果：** 新 fork 的开发者已经能从 D38 判断 canonical intake 的当前落点，但查询其他
  accepted concepts 时，仍可能需要跨 Glossary、implementation gaps、roadmap 与源码判断实现成熟度。
- **闭合边界：** 后续对 Decision Map 做一次独立 realization audit：保留每项现有决定状态，把实现
  成熟度拆成一致的轻量字段，并只为已经存在的实现附最小 code / test anchor；不要建立第二张
  Decision Map，也不要从“有代码”反推架构已被接受。
- **状态：** mechanism established；全量 realization coverage 尚未完成，不需要新的语义决定。

## 维护规则

- 文档问题进入实际修复批次后，在对应 owner 中完成最小同步闭环，不在本文件复制修复后的当前
  架构正文；
- 如果调查表明问题实际改变了已接受答案，按 [`adr/README.md`](adr/README.md) 新增 ADR；
- 如果问题只是实现没有满足已接受设计，迁入 [`implementation_gaps.md`](implementation_gaps.md)；
- 一次性错字、断链和不影响权威解释的表述不进入本文件；
- 关闭条目时检查相关 current owners、ADR 状态指针、本地链接与 `git diff --check`。
