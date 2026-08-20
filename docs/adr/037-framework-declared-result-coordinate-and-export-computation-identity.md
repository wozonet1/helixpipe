### **ADR-037: 以框架声明的公共结果坐标确定 Export Computation identity**

**状态：** 已接受（Accepted）

**决策形成日期：** 2026-08-20

**正式记录日期：** 2026-08-20

**Awareness basis：**

- Semantic authority: computation-aware 主导 Export Computation 的 Data、Action、依赖、行为条件、
  Result 与重放身份。
- Supporting:
  - author-aware 主导框架怎样向 Exporter 作者暴露可引用的公共结果位置，以及 Required /
    Projection Contracts 的规范化表达；
  - experiment-aware 继续主导 fold、train / test role、committed scope、label 与上游编译谱系的
    实验含义。
- Recorded as: decision-time reasoning；本决定只固定导出输入的公共引用边界与计算身份，不重新
  决定上游实验语义或具体物理存储。

**修订关系：**

- 补充 ADR-036 明确延后的 Export Computation identity：Required / Projection Contracts 作为
  规范 Action 的组成部分进入身份。
- 应用 ADR-020 的统一 `Data + Action / Policy + thin Context + behavior-affecting conditions`
  分解；不建立 exporter 专用的第二套计算本体。
- 应用 ADR-032 的 expression coordinate、result coordinate 与 source mapping，但只允许消费框架
  预先声明的公共结构位置，不开放任意表达式节点寻址。
- 保留 ADR-035 的单一规范结果词汇与物化独立性；legacy reader 仍只是过渡 materialization
  adapter。

#### **背景 (Context)**

ADR-036 已将导出可行性固定为 `Provided Contract ⊨ Required Contract`，并要求满足后只执行封闭
机械 Projection，但它明确延后了 Contracts 怎样进入 Export Computation identity。

NASNet 纵向切片进一步暴露了两个相关问题。第一，Writer 不能依赖文件名、目录或任意内部表达式
路径来识别 fold 下的 train graph、target relations、labels 或 features；否则生产者内部重构、文件
迁移或等价重物化都会破坏导出。第二，一次导出若只由“Writer 版本 + 若干输入文件”描述，就无法
说明它读取的是哪一个权威数据世界、哪些预先承诺的表达式结果，以及检查和投影规则怎样共同决定
输出。

框架已经具有根 PipelineComputation identity、冻结表达树、result / expression coordinate、source
mapping、Result manifest 与物化完整性边界。需要新增的不是任意节点查询接口，而是一个类似
“知名地址”的受控公共结果面：框架预先确定哪些结构位置可以被外部 Action 引用，再以这些地址
构成 Export Computation 的 Data binding。

#### **决策 (Decision)**

##### **1. Exporter 只消费框架声明的公共结果坐标**

Producer 的结果契约预先声明哪些有类型结构位置是可供下游消费的公共结果坐标。一个公共坐标
可以 source-map 到冻结表达树中的规范位置，但任意内部表达式节点不会因为可下钻、可临时重放或
被贴上便利名称就自动成为 Exporter 输入。

面向作者的短名称或 tag 可以像“知名地址”一样帮助查找，但它只能确定性解析到规范公共坐标；
显示名称、文件名、目录、表达式树的偶然数组下标或可任意附加的 alias 不定义计算身份。公共坐标
的具体名称、namespace、schema 与 registry API 本决定不固定。

若一个尚未公开的内部表达式结果需要被 Exporter 或其他正式 Action 依赖，producer 必须先把它
纳入声明的结果契约；若该值还需要独立依赖、复用、恢复或跨 Action 重放，则继续遵守现有
Computation promotion 边界。Exporter 不用 tag 穿透 producer 封装。

##### **2. 绑定后的输入地址由 producer ComputationID 与公共坐标共同确定**

公共坐标描述 producer 结果中的稳定语义位置，但不单独标识某次具体数据。一次绑定后的输入地址
是：

```text
Bound Public Result Address
  = producer PipelineComputationID
  + framework-declared public result / expression coordinate
```

这里的 producer identity 指逻辑根计算，不是物理执行 `run_id`。相同 PipelineComputation 可以在
不同 run 中缓存命中、恢复或重新物化；这些执行事实进入 provenance，但不改变逻辑输入身份。

Fold 继续是稳定坐标上的 keyed binding：相同 Writer requirement 可以平移到不同 fold 的同类公共
结果位置，而不为每个 fold 建立新的结果类型或 Writer 语义。

##### **3. Export Computation 复用统一计算身份分解**

一次确定的 Export Computation 由以下内容组成：

```text
Export Computation
  = Data:
      root producer PipelineComputationID
      + selected public result / expression coordinate(s)
  + Action:
      normalized Required Contract
      + normalized Projection Contract
  + thin Context / ComputationHub
  + behavior-affecting conditions
```

Required Contract 决定哪些已绑定规范结果和形式关系可被 Writer 接受；Projection Contract 决定
满足后怎样以封闭机械操作生成目标表示。二者共同属于 Export Action，不再由 Writer 版本名称或
一段未受控代码间接代表。

公共坐标只是 root producer Result 内的有类型选择，不取得独立 ComputationID 或 ResultID，也不
成为第二个 dependency node。不同公共坐标会改变 Export Action 实际读取的规范输入，因此必须在
Export binding 中冻结；依赖 DAG 仍只指向 root producer PipelineComputationID。

只有真正改变 acceptance、投影选择或可观察输出的 core policy、算法语义、非确定性条件或实现
条件才进入 behavior-affecting conditions。纯性能优化、错误文案、存储路径、等价 backend、未改变
规范规则的版本号或代码重构只保存为 provenance，不产生新的 ExportComputationID。

##### **4. 规范规则进入身份，便利名称与版本号不替代语义**

Writer requirement 与 projection 的作者版本可以用于发现、迁移和 provenance，但计算身份依赖其
展开后的规范语义。两个版本名称不同但规范化 Contracts 相同，应得到同一个逻辑 Export Action；
同名版本若实际规范语义改变，则必须得到新的身份，并被视为版本管理错误。

Core 不因自己负责检查和规划就整体进入身份。只有其行为条件不能被 Required / Projection
Contracts 与已声明结果等价契约完整吸收、并且会改变可观察行为时，才记录相应语义版本或 policy
条件。

##### **5. Result 与任意一致物化不形成第二套导出身份**

```text
ExportComputationID -> ExportResult / ResultBundle
```

ExportResult 保存实际 input bindings、规范 Contracts、输出 manifest、validation report、provenance
与 artifact bindings。输入和输出文件通过 manifest、content checksum 或等价完整性证据绑定到对应
Result；checksum 证明物化未被修改或暴露隐藏非确定性，不定义科研依赖身份。

CSV、Parquet、数据库表、内存对象、压缩方式、文件分片或存储位置只要满足同一个已声明结果等价
契约，就可以是同一逻辑 Result 的不同物化。若 Projection Contract 要求字节级确定性，字节变化
属于结果不一致；若它只要求解码后的规范内容相同，物理字节差异不产生新的逻辑 ExportResult。

##### **6. 正式 Result 的内容由生产框架担保，Exporter 只复核消费边界**

当公共结果地址、Computation ancestry、Result manifest、所需 contract evidence 与物化完整性均
可验证时，Exporter 信任产生该 Result 的框架 Computation 已履行上游 scope、split、sampling、
label、leakage 与内容验证责任。Exporter 不重新扫描文件来裁决这些科研语义。

Legacy artifacts 尚未建立这条信任链时，Reader 可以重新计算必要的形式证据；这是恢复历史物化
的过渡责任，不改变长期 Export Computation 的输入身份。

#### **不变量 (Invariants)**

1. Exporter 只能消费 producer 结果契约预先声明的公共坐标，不能引用任意内部表达式节点。
2. 绑定输入由单一 root producer ComputationID 与规范公共坐标共同定位；公共坐标不是独立依赖
   节点，文件名、目录、tag 与 run ID 不替代该地址。
3. Required Contract 与 Projection Contract 共同属于 Export Action，并以规范化语义进入身份。
4. 只有影响 acceptance 或可观察输出的 core 条件进入 ExportComputationID。
5. Result、artifact、checksum、backend handle 与 storage path 不形成第二套逻辑依赖身份。
6. 等价物化不改变逻辑 ExportResult；等价边界由已声明输出 contract 决定。
7. Exporter 不借公共坐标、Contract 或 Projection 重新拥有上游实验语义。

#### **拒绝的替代方案 (Rejected Alternatives)**

- **允许 tag 指向任意表达式节点：** 会绕过 producer 的公共结果边界，使内部重构、调试下钻位置
  和临时表达式成为外部依赖契约。
- **用文件路径、目录或物理 run 标识输入：** 会把缓存复用、文件迁移和等价重物化误判为新的科研
  输入，同时不能证明文件属于正确编译谱系。
- **仅用 Writer 或 core 版本号定义导出身份：** 版本号可能改变而规范语义不变，也可能不变而规则
  实际改变；它不能替代规范化 Action。
- **把全部 core 实现版本无条件放入身份：** 会让纯性能优化和等价 backend 破坏复用，却仍不能
  精确指出哪项行为条件真正改变输出。

#### **后果 (Consequences)**

- 一次导出成为可依赖、可重放的正式 Computation，而不是若干文件与 Writer 脚本的偶然组合。
- Producer 必须显式选择稳定公共结果面；内部表达式仍可自由演进，只要公共坐标及其规范语义不变。
- NASNet 与后续 Writers 可以对 fold 坐标复用同一 requirement，并由 binder 解析到各自的 bound
  public result addresses。
- Export manifest 可以完整回答读取了哪个逻辑数据世界、哪些公共结果、采用哪些检查与投影规则，
  同时不绑定具体存储布局。
- v1 可以先用很小的静态坐标表和规范化声明实现该边界，不要求立即建立通用 registry 或表达式
  查询语言。

#### **明确延后 (Deferred)**

- public result coordinate、expression coordinate、result coordinate 与 author-facing tag 的最终
  名称、namespace、schema、规范化和解析 API；
- producer 怎样声明或生成公共坐标，以及 registry / ontology template 的具体联动；
- ExportComputation、ExportResult、manifest、cache 与 checkpoint 的具体 class 和 storage schema；
- v1 Required / Projection Contract IR、满足算法、projection primitive catalog 与执行 backend；
- core behavior conditions 的具体版本字段和兼容性矩阵；
- 签名、纠错码、Merkle tree 或其他物化完整性与长期存储机制；
- 具体 NASNet 与其他 baseline 的公共坐标和文件布局。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本决定：

- 多个真实 Exporter 必须稳定消费无法成为 producer 公共结果、也不满足现有 Computation promotion
  条件的内部表达式值；
- 公共坐标无法在 producer 内部等价重构后保持稳定语义，导致它不能承担长期消费边界；
- Core 出现无法通过规范 Contracts 或有限 behavior conditions 表达的行为选择，使相同
  ExportComputationID 可能产生不等价输出；
- 实际存储或远程执行环境无法为任意一致物化建立可靠的 Result binding 与完整性证据。

#### **总结 (Summary)**

Exporter 只消费框架预先声明的公共结果坐标。一次绑定输入由 producer
`PipelineComputationID + public result / expression coordinate` 确定；公共坐标不形成独立依赖
节点。规范化 Required Contract、Projection Contract、thin Context 与真正影响行为的 core
conditions 共同形成 Export Computation。
Result、物理文件、运行实例、tag 和等价 backend 不建立第二套身份。该边界让一次导出能够被唯一
定位、重放和审计，同时保持 producer 封装、上游实验语义所有权与存储独立性。
