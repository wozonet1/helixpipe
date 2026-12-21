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

## 当前状态

当前没有未闭合的 documentation gap。Decision Map 已把全部索引条目的决定状态与实现成熟度
拆开，并只为已有直接落点的条目附上最小 code / test anchors；后续新发现的问题仍按本文件的
收录边界加入。

## 维护规则

- 文档问题进入实际修复批次后，在对应 owner 中完成最小同步闭环，不在本文件复制修复后的当前
  架构正文；
- 如果调查表明问题实际改变了已接受答案，按 [`adr/README.md`](adr/README.md) 新增 ADR；
- 如果问题只是实现没有满足已接受设计，迁入 [`implementation_gaps.md`](implementation_gaps.md)；
- 一次性错字、断链和不影响权威解释的表述不进入本文件；
- 关闭条目时检查相关 current owners、ADR 状态指针、本地链接与 `git diff --check`。
