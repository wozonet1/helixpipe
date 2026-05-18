# ADR-011: 模型代码作为 helixpipe 的兄弟包独立放置

**状态：** Accepted

**日期：** 2026-05-18

---

## 背景 (Context)

HelixPipe 的定位是"数据引擎"——负责从多源异构生物数据中构建知识图谱，输出标准化的图结构（CSV 边列表）、节点特征（.npy）和标签文件。项目设计从一开始就遵循数据处理与模型训练分离的原则。

现在需要引入 HGT + alpha-entmax 可解释 DTI 模型，包括：
- 模型定义与训练（HGT, 稀疏注意力）
- 数据格式转换（CSV+.npy → PyG HeteroData）
- 可解释性分析（推理路径提取）
- LLM agent 解释生成

这引发了一个架构决策：**模型相关代码应该放在哪里？**

---

## 决策 (Decision)

我们将模型相关代码放在 `src/helixmodel/`，作为 `src/helixpipe/` 的**兄弟包**。

```
src/
├── helixpipe/    # 数据引擎（不改动）
├── helixmodel/   # 模型与可解释性（新增）
├── helixlib/     # 共享工具库（不改动）
└── analysis/     # 独立分析工具（不改动）
```

两个包共享顶层 `conf/` 目录作为 Hydra 配置入口，model 相关配置新增 `conf/model/` 子目录。

---

## 考虑的备选方案

### 方案 A：完全独立的仓库

将模型代码放在一个独立的 Git 仓库中，通过 pip install 或 git submodule 引用 helixpipe 的输出。

**优点**：最彻底的职责分离，独立的依赖管理和发布周期。

**缺点**：
- 数据格式变更需要跨仓库同步，增加协调成本
- ID 体系（AuthID ↔ LogicID）和配置 schema 需要重复定义或通过共享包维护
- 超参搜索需要同时修改两个仓库的配置
- 对于一个人的研究项目，维护两个仓库的 overhead 过大

### 方案 B：放在 helixpipe 内部（如 src/helixpipe/models/）

将模型作为 helixpipe 的一个子包。

**优点**：最紧密的集成，直接访问内部 API。

**缺点**：
- 违背 helixpipe "纯数据引擎" 的定位
- 模型依赖（PyG, transformers, entmax）会污染数据管线的依赖树
- helixpipe 的 tests 和 CI 会因模型依赖变得复杂
- 违反现有的 ADR-005 精神（管线中心化，职责明确）

### 方案 C（选定）：兄弟包

模型代码作为 helixpipe 的兄弟包放在 `src/helixmodel/`。

**优点**：
- helixpipe 保持纯净，不引入任何模型依赖
- helixmodel 可以直接 import helixpipe 的服务（IDMapper, InteractionStore 等），无需数据格式中转
- 共享 helixlib 工具库和顶层 conf/ 配置，避免重复
- 独立的依赖管理：helixpipe 依赖 pandas/numpy，helixmodel 额外依赖 PyG/transformers
- 一个人维护一个仓库，没有跨仓库协调成本

**缺点**：
- 仍在同一仓库中，如果未来团队扩大可能需要拆分
- helixpipe 的 API 变更会直接影响 helixmodel（但这在同一仓库中反而更容易发现和修复）

---

## 影响 (Consequences)

1. **helixpipe 不受影响**：现有代码、测试、CI 完全不改动
2. **新增 `src/helixmodel/` 包**：包含 convert/, models/, explain/, agent/ 四个子包
3. **新增 `conf/model/` 配置目录**：模型相关的 Hydra 配置
4. **共享配置入口**：两者通过同一个 `conf/` 树配置，支持统一的超参搜索
5. **共享 helixlib**：路径管理、缓存等通用工具复用
6. **analysis/ 不变**：继续作为独立的诊断工具，与 helixmodel/explain/ 不重叠
