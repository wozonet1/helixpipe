### **ADR-036: 以 Provided–Required Contract 满足关系约束导出投影**

**状态：** 已接受（Accepted；由 ADR-037 补充公共结果坐标与 Export Computation identity）

**决策形成日期：** 2026-08-20

**正式记录日期：** 2026-08-20

**后续补充：** ADR-037 将本文延后的计算身份细化为 framework-declared public result coordinate、
规范化 Required / Projection Contracts 与 behavior-affecting conditions 的统一 Export Computation；
本文的满足关系、封闭 Projection 和上游语义边界保持不变。

**Awareness basis：**

- Semantic authority: author-aware 主导 Reader mapping、Writer requirement、机械投影与错误契约的
  公共表达；这套语言只吸收扩展作者拥有的外部布局和模型输入变化。
- Supporting:
  - biology-aware 与 Ontology Registry 继续主导 entity、relation、endpoint 与领域属性的真实含义；
  - experiment-aware 继续主导 committed scope、fold、task role、label 与 leakage 语义；
  - computation-aware 继续主导 producer、result coordinate、依赖与重放身份。
- Recorded as: decision-time reasoning；本决定只定义形式可消费性的检查与投影，不重新裁决上游
  科研事实。

**修订关系：**

- 补充 ADR-035 明确延后的 result binding：Reader 提供可证明的 Provided Contract，Writer 提供
  Required Contract 与 Projection Contract，Core 机械判断是否满足并执行封闭投影。
- 保留 ADR-035 的端到端信息流与单一规范词汇；不建立独立 converter domain 或 exporter-local
  canonical schema。
- 保留 ADR-023 的实验边界；contract 或 projection 不得重新决定 scope、split、negative sampling、
  LayerMode、masking、label semantics 或 leakage policy。
- 不固定规范术语 schema、DSL 表面语法、Python API、求解算法、Result access 或 Ontology
  template generation。

#### **背景 (Context)**

ADR-035 已确认 HelixPipe 整体承担受控 semantic core：Processor 将外部来源映射为规范事实，内部
Pipelines 形成 committed results，Exporter 再把规范结果投影为模型原生格式。它同时把具体
binding 与 requirement interface 延后。

第一版 NASNet 交付暴露了更具体的问题。当前历史产物中 `nodes.csv` 与
`node_features.npy` 的行数不同；即使行数相同，如果没有顺序身份或映射证据，也不能证明每行
feature 对应哪个 node。另一方面，NASNet 还要求命名 train / test pairs、显式二分类 labels、合法
端点和模型可消费的 committed scope。这些要求不是 Reader 仅凭列名可以证明的，也不应由 Writer
代码分别猜测。

这里可以假设数据的科研内容已经经过 HelixPipe 上游编译、Policy、diagnostics 与 Audit 把关。
Exporter frame 面对的剩余问题是形式可消费性：当前物理材料是否忠实实现了权威结果，已有信息
是否足够满足目标模型要求，以及允许的机械投影能否确定地产生目标布局。

如果只比较字段名或 fingerprint，Core 无法证明跨文件对应关系。如果把每项验证硬编码进具体
Reader / Writer，同一约束会在每个 adapter 中重复并漂移。如果允许 Writer 执行任意转换，又会把
无法静态解释的科学或预处理动作藏回导出阶段。因此需要一套受 HelixPipe 权威词汇约束的小型
contract 与 projection 模型。

#### **决策 (Decision)**

##### **1. 将导出可行性定义为 Provided Contract 对 Required Contract 的满足**

Reader / result access 根据实际输入形成 **Provided Contract（可提供契约）**；Writer 声明
**Required Contract（需求契约）**。Core 在任何目标文件写出前判断：

```text
Provided Contract ⊨ Required Contract
```

这里的 `⊨` 明确定义为：Required 中每一项必要的规范结果、关系与形式限制，都能从 Provided 中
已经建立并带证据的声明机械证明。它不是字符串相等、命名相似或运行时猜测。无法证明等同于不满足；Core 必须报告缺失、冲突或证据不足，不能自动降级为 warning 后继续导出。

##### **2. Reader mapping 说明物理材料怎样实现规范结果，不重新定义语义**

Legacy Reader 只声明物理文件、列、数组轴、key 与 HelixPipe 权威术语之间的 mapping，并读取
支持该 mapping 的实际证据。未来正式 Result access 可以直接产生同一 Provided Contract，而不再
经过历史文件解释。

Reader 不能仅凭两个对象同时存在就声明它们已对齐。例如 `node_features indexed_by nodes` 必须
有可检查的 LogicID、稳定顺序身份、显式 mapping 或等价证据；只有相同行数不足以建立该关系。
Reader 可以聚合多个 recovery issues 形成 preflight 报告，但只有已经证明的声明才能进入有效
Provided Contract。

##### **3. 规范结果不变量与 Writer 存在性要求分开**

HelixPipe 规范结果契约定义一个关系一旦成立必须满足什么。例如：

- Feature artifact 一旦声明 `indexed_by` 某个 NodeSet，其行身份必须唯一对应该 NodeSet；
- RelationSet 的端点必须属于声明的 endpoint universes；
- mapping 的定义域、值域、唯一性与可逆性必须满足其规范类型。

Writer Required Contract 则声明某个模型需要哪些结果与关系必须同时存在，以及额外的形式限制。
NASNet 需要 nodes、node features、train graph、train / test labeled pairs，并不意味着每个合法
HelixPipe PipelineResult 都必须包含 feature artifact。Writer requirement 不能反向成为全局领域
不变量。

##### **4. Writer 以 Projection Contract 声明目标物理表示**

满足 Required Contract 后，Writer 使用 **Projection Contract（投影契约）** 声明规范结果怎样
机械变成模型原生布局，包括目标列、数组轴、局部 ID、dtype、排序、文件和输出约束。

Projection 可以丢弃目标模型不需要的信息，也可以产生新的物理结构；但每项 model-visible 科研
事实仍必须从 committed input results 确定性导出。输出 mapping、manifest 与 provenance 必须足以
恢复权威身份和实际投影过程。

##### **5. v1 只支持框架预先理解的封闭机械操作集合**

第一版 DSL 只允许 HelixPipe 能够完整解释输入条件、执行行为与输出条件的一小组机械操作。可能的
类别包括选择已有字段、重命名、按已声明 key 对齐或连接、排序、精确 dtype 转换、可逆 local ID
编码与目标布局物化；最终 v1 catalog 本决定不固定。

“封闭”表示 Writer 只能组合框架已知操作，不是说所有运算都使用同一种物理 backend。v1 不允许
Writer 注册任意 Python 函数并仅靠自报输入输出就获得 contract 保证。否则 Core 最多能检查函数
签名，不能证明实现保持身份、范围与结果语义。

未来只有在多个真实 Writer 需要固定集合无法表达、且该操作仍是纯机械转换时，才考虑注册新的
有类型 projection primitive。其实现验证、版本、行为条件与输出复查另行设计。

##### **6. Core 是机械的 contract checker 与 projection planner，不形成新领域**

Core 的职责限制为：

1. 规范化 Reader mapping、Provided、Required 与 Projection declarations；
2. 检查规范结果自身不变量；
3. 判断 `Provided ⊨ Required`；
4. 规划并执行允许的机械投影；
5. 验证输出 contract，产生结构化问题与 manifest / provenance evidence。

Core 不判断某种 interaction、label 或 preprocessing 在科学上是否合理，也不补做缺失的实验动作。
若 Writer requirement 需要更窄 scope、新负样本、新 fold 或新 label 语义，contract check 必须失败并
要求上游正式 action 产生新的 committed result。

这些 contracts 是对现有权威结果和目标表示的 authoring declarations，不建立新的 canonical data
domain。它们的最终名称、规范化表示、是否参与 Export computation identity 以及 preflight report
的持久化身份继续延后。

#### **不变量 (Invariants)**

1. Provided、Required 与 Projection 共同引用 HelixPipe 权威规范语义，不各自建立字段本体。
2. Reader mapping 的每项关系必须由实际材料或 provenance 证明；无法证明即不满足。
3. 规范结果不变量与具体 Writer 的存在性 / 表示要求保持分离。
4. 只有在 `Provided ⊨ Required` 成立后才能执行 Projection。
5. Projection 只能组合框架已知的机械操作，并在写出后验证目标 contract。
6. Contract checking 不拥有 scope、split、sampling、label、LayerMode、masking 或 leakage 决策。
7. Legacy Reader 可以替换，规范 contracts 与满足关系不依赖当前 CSV / NPY / Parquet 布局。

#### **拒绝的替代方案 (Rejected Alternatives)**

- **比较字段名、term fingerprint 或两份声明是否相同：** 无法证明跨文件行身份、端点总体和角色
  关系；相同名称不等于实际材料满足同一约束。
- **由每个 Reader / Writer 硬编码完整验证：** 规范关系会随 adapter 重复、漂移，且 Writer requirement
  会反向污染 HelixPipe 全局不变量。
- **把 Writer 需要的所有结果设为全局必备字段：** nodes 可以在没有 feature artifact 的合法
  PipelineResult 中存在；模型存在性要求不能定义所有 HelixPipe 结果。
- **允许 v1 注册任意转换函数：** Core 无法仅凭声明证明函数保持身份、范围和输出语义，contract
  guarantee 会退化为对作者自报签名的信任。
- **检查通过后仍由 Writer 自由解释输入：** 会断开 Required Contract 与实际输出之间的保证；
  Writer 必须通过显式 Projection Contract 或等价的受控机械计划写出。

#### **有边界的外部先例核对 (Bounded Precedent Check)**

- [CUE language specification](https://cuelang.org/docs/reference/spec/) 把数据与约束置于偏序中，并
  正式定义 instance / subsumption；其 validation workflow 通过 constraint unification 检查具体数据。
  这支持使用“满足 / 蕴含”而非文本相等来描述本决定，但 CUE 不拥有 HelixPipe 的 ontology、
  experiment role、跨 artifact identity 或 exporter boundary，因此不直接采用其领域模型。
- [JSON Schema vocabulary guidance](https://json-schema.org/understanding-json-schema/reference/schema)
  明确说明验证器不理解自定义 keyword 时可能无法完成预期验证。这支持 v1 使用框架已知的封闭
  contract vocabulary，而不是允许 Writer 静默引入未知操作。
- [PostgreSQL constraints](https://www.postgresql.org/docs/current/ddl-constraints.html) 区分列、表、
  unique 与 foreign-key constraints，并警告依赖行为会变化的 user-defined function 可能使既有数据
  在函数改变后违反约束。这支持将稳定规范关系与任意自定义执行分开。

这些先例只校准术语与失败边界，没有改变扫描前的 HelixPipe 决定，也不要求采用 CUE、JSON
Schema、SQL 或其实现。

#### **后果 (Consequences)**

- Baseline Writer 可以复用同一套规范结果不变量与 satisfaction checker，只声明模型特有的存在性、
  表示要求和 Projection。
- Preflight 可以在写文件前聚合 recovery、contract 与 output planning failures，避免格式生成到一半
  才发现上游材料不可用。
- 正式 Result access 将来只替换 legacy physical mapping；Provided / Required satisfaction 与 Writer
  Projection contract 可以继续存在。
- 第一版实现可以非常小：面向 NASNet 选择必要的规范术语、约束和固定操作，而不实现通用求解器
  或插件体系。

#### **明确延后 (Deferred)**

- contract、field、typed result、coordinate 与 relation 的最终最小表达单位；
- DSL、Python、YAML 或其他表面语法与规范化 IR；
- constraint entailment / satisfaction 的具体算法、错误码和解释格式；
- v1 固定 projection primitive 的确切 catalog 与执行 backend；
- 自定义 projection primitive 的注册、版本、测试与行为身份；
- contracts 是否以及怎样进入 Export Computation identity、Result、cache 与 checkpoint；
- Ontology Registry + framework-owned template 怎样生成规范 terms、constraints 或 requirements；
- 具体 NASNet、DrugBAN、MolTrans、DeepDTA contract 与文件布局。

#### **重审条件 (Revisit Conditions)**

只有出现以下证据之一，才重新审查本决定：

- 多个真实 baseline 的形式要求无法表达为权威结果、可判定约束和机械 Projection，必须引入具有
  独立语义 owner 的新转换领域；
- v1 封闭操作集合反复阻断纯机械模型适配，且新增操作可以提供稳定、可验证的输入输出行为；
- HelixPipe 上游无法提供足以证明 canonical identity、role 或 correspondence 的结果与 provenance，
  使 Provided Contract 长期只能依赖 Reader 猜测；
- 外部科研数据 / 模型交换标准形成了更强且被实际生态采用的 contract authority，足以取代项目内
  规范词汇的一部分职责。

#### **总结 (Summary)**

HelixPipe Exporter frame 将形式可消费性定义为 `Provided Contract ⊨ Required Contract`。Reader
mapping 证明当前物理材料实现了哪些规范结果和关系；Writer 声明模型需要什么，并以 Projection
Contract 描述规范结果到目标布局的机械映射。Core 只检查规范不变量、契约满足和输出结果，不
重新判断科研语义。v1 使用框架已知的封闭机械操作集合；具体语法、最小类型单位、求解器与扩展
机制继续延后。
