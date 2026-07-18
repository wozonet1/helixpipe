# HelixPipe Implementation Gaps

> 本文件记录：在已经接受、当前承诺覆盖的设计范围内，现有实现仍未完全满足的具体要求。
> 它不是未来能力愿望清单；尚未进入当前设计覆盖的方向属于 [`roadmap.md`](roadmap.md)。

## 收录标准

一项内容进入本文件，需要同时满足：

1. 当前代码、测试或运行证据能够指出具体差距；
2. 目标方向已经明确，不需要先重新决定顶层架构；
3. 问题可以在现有设计边界内局部闭合；
4. 当前尚未进入 `current_focus.md` 的执行批次。

工作量可以较大，但语义边界必须已经关闭。若解决前仍需确定新的科研或架构语义，应先进入
`notes/design/`，而不是把待设计问题伪装成 implementation gap。

## P1：正确性与身份安全

### `slice_embeddings()` 仍假设 protein LogicID 连续偏移

- **观察到的差距：** 部分逻辑仍以 `gid - num_molecules` 推导 protein feature row；加入更多
  node types 后可能发生嵌入错位。
- **已接受目标：** 通过 `IDMapper` 或显式映射解析 feature row，不依赖节点类型排列和连续区间。
- **进入执行的条件：** 修改 feature slicing 或扩展第三种 node type 时一并修复并增加回归测试。

### Canonical ID 类型规范化尚未完全中心化

- **观察到的差距：** Processor、`IDMapper`、`InteractionStore` 和 validator 都可能接触外部 ID；
  integer、float-like string、空值和空格形式仍可能在不同入口漂移。
- **已接受目标：** 外部 ID 在进入 canonical schema 前统一规范化，后续对象只消费稳定 ID 类型。
- **进入执行的条件：** 下一次调整 ingestion / canonicalization 边界时补齐统一入口和混合 ID 测试。

### `canonicalize_smiles()` 返回类型与标注仍不完全一致

- **观察到的差距：** 实际失败表达与静态类型契约不完全一致。
- **已接受目标：** 让标注与真实返回值一致；若需要携带失败原因，使用明确结构。
- **进入执行的条件：** 下一次修改 canonicalization 或启用更严格类型检查时修复。

### 蛋白质序列验证仍偏宽松

- **观察到的差距：** 未知字符、空序列和异常长度的处理尚未形成清晰、可配置的统一策略。
- **已接受目标：** 固定允许 alphabet，并分别表达未知字符、空序列和长度异常。
- **进入执行的条件：** 下一轮 validator 配置或 protein feature pipeline 工作时补齐。

## P2：当前架构尚未贯穿实现

### Edge routing 仍主要位于 `GraphBuilder`

- **观察到的差距：** `RelationRecord -> ResolvedEdge` 的合法性、方向、类型和 score 处理仍主要
  服务于 GraphBuilder，diagnostics 与 exporter 难以共享同一最终图语义。
- **已接受目标：** 建立共享 EdgeResolver / 等价边界，让 GraphBuilder、diagnostics 和 exporter
  消费同一 resolved relation 结果；失败记录由 owning Component 解释。
- **进入执行的条件：** 开始 PhysicalGraph 产物或 resolved-edge diagnostics 实现时处理。

### RelationRecord 尚缺稳定 `record_id`

- **观察到的差距：** 当前主要依赖多个业务字段联合追踪记录，多来源、重复证据和去重后映射不够
  稳定。
- **已接受目标：** canonical relation record 获得稳定身份，并能追溯到 resolved、task 与 exported
  relation。
- **进入执行的条件：** 修改 relation storage schema 或建立跨阶段 provenance 时处理。

### `AuditFact` 尚未覆盖全部 data-affecting Components

- **观察到的差距：** Processor、validator、selector / filter 和 edge routing 尚未全部接入
  component-authored facts。
- **已接受目标：** 真正改变、排除或解析 records 的 owning Component 返回 record-level facts；
  counts、samples 与 overview 由 projection 得到。
- **进入执行的条件：** 对应 Component 下一次进入实现主线时逐个闭环，不做一次性全仓迁移。

### DTI-specific validation / enrichment 仍渗入通用路径

- **观察到的差距：** 部分 validator 规则和 `StructureProvider` 仍围绕 molecule / protein 与特定
  外部服务组织。
- **已接受目标：** DTI 逻辑保留为 reference implementation；通用路径只依赖 canonical schema、
  ontology 与可注册 provider contract。
- **进入执行的条件：** 第一个非 DTI recipe 或第二类 enrichment provider 出现时抽取。

### Normalizer 仍主要是字符串约定

- **观察到的差距：** `normalization_strategy` 已存在，但注册、参数和 provenance 契约尚未完整。
- **已接受目标：** 通过稳定引用表达 normalizer 与参数，输出保留转换 provenance，不把它混入
  `source_dataset`。
- **进入执行的条件：** 第二种用户自定义 score 变换或 exporter 需要稳定解释时处理。

## P3：工程质量与规模

### `InteractionStore` mixed-ID canonicalization 仍触发 dtype warning

- **观察到的差距：** canonical direction swap 可能触发 pandas incompatible-dtype
  `FutureWarning`。
- **已接受目标：** swap 前显式统一端点列的物理 dtype，同时保留 canonical ID 语义。
- **进入执行的条件：** pandas 升级、警告变为错误，或再次修改 canonicalization 时处理。

### `InteractionStore.difference()` 仍有性能余量

- **观察到的差距：** 当前 pandas 差集已满足正确性，但在大规模关系表上可能成为瓶颈。
- **已接受目标：** 只在真实 profile 证明需要后评估索引、merge、Arrow / Polars 或后端替换。
- **进入执行的条件：** 真实 workload 的 profile 显示该操作进入主要耗时路径。

### `InteractionStore` 的逻辑不可变边界尚未完全封闭

- **观察到的差距：** 外部仍可能取得可变 DataFrame 并绕过 store transformation contract。
- **已接受目标：** 明确只读与返回新 store 的方法边界，不承诺物理零拷贝。
- **进入执行的条件：** 调整公开 store API 或出现状态污染回归时处理。

### PPI 入口规模尚无端到端保障

- **观察到的差距：** STRING 阈值过滤已经存在，但 DTI + PPI 的边数预算、内存上限和来源贡献
  还没有形成真实 workload 验收。
- **已接受目标：** reference recipe 固定保守入口条件，并由 diagnostics 展示过滤前后规模和
  source contribution。
- **进入执行的条件：** 下一次真实 DTI + PPI reference run 时建立基线。

## 维护规则

- Gap 进入当前执行批次后，在 `current_focus.md` 记录目标，并从本文件移除或标记已关闭；
- 已解决内容由 commit 和测试保存，不在本文件累计完成历史；
- 未固定的方案进入 `notes/design/`；
- 未来 capability 进入 `roadmap.md`；
- 改变既有架构答案时新增 ADR，而不是把变化隐藏在 gap 修复中。
