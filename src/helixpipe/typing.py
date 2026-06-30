# src/helixpipe/typing.py

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Union

import pandas as pd
import torch

# ==============================================================================
# 1. 基础类型别名 (Primitive Type Aliases)
# ==============================================================================
# 这些别名用于增强代码的可读性，明确区分不同类型的ID。

# 权威ID (Authoritative ID)，可以是来自原始数据源的字符串或整数。
# 例如: 'P05067' (UniProt ID), 2244 (PubChem CID)。
CID = int

PID = str

AuthID = Union[CID, PID]

# 逻辑ID (Logic ID)，是项目中统一分配的、从0开始的连续整数。
LogicID = int

# 局部ID (Local ID)，是当前 fold/子图中 0-based 的连续整数索引（用于 GraphBuilder / PyG Tensor）。
LocalID = int

SMILES = str

ProteinSequence = str

# 数据来源 (Source Dataset)，表示交互来自哪个数据集。
SourceDataset = str

# 边置信度分数 (Edge Score)，归一化到 [0, 1] 的浮点数。
EdgeScore = float

# --- 新增分类学类型别名
NodeCategory = str  # 节点大类，例如: "molecule", "protein"
NodeType = str  # 节点细类，例如: "drug", "ligand", "enzyme"

BaseRelation = str  # 基础关系，例如: "interacts_with", "similar_to"
EdgeTypeName = str  # 终极图边名称，例如: "drug_protein_interaction"

DiagnosticStage = Literal["relation_record", "physical_graph", "task_graph"]


# --- 新增运行时实体档案 ---
@dataclass
class NodeProfile:
    """定义实体在运行时的完整档案（替代旧版的无类型 meta 字典）"""

    node_type: NodeType
    sources: set[SourceDataset]


# ==============================================================================
# 2. 核心数据结构别名 (Core Data Structure Aliases)
# ==============================================================================
# 这些别名定义了项目中核心的数据结构，如交互元组、字典等。

# --- 交互元组 (Interaction Tuples) ---

# 使用【权威ID】表示的交互元组: (source_auth_id, target_auth_id, relation_type)
AuthInteractionTuple = tuple[AuthID, AuthID, BaseRelation]


# 使用【逻辑ID】表示的交互五元组: (source, target, relation_type, source_dataset, score)
# 用于图构建时携带完整的来源和置信度信息。
LogicInteractionQuintuple = tuple[
    LogicID, LogicID, BaseRelation, SourceDataset, EdgeScore
]

# 使用【局部ID】表示的交互五元组: GraphBuilder 接收的是已本地化的五元组。
LocalInteractionQuintuple = tuple[
    LocalID, LocalID, BaseRelation, SourceDataset, EdgeScore
]


# --- 字典类型 (Dictionary Types) ---

# 特征提取器的输出格式: {权威ID: 特征张量}
FeatureDict = dict[AuthID, torch.Tensor]

# 所有 Processor 聚合后的输出格式: {数据集名称: DataFrame}
ProcessorOutputs = dict[SourceDataset, pd.DataFrame]

# ==============================================================================
# 3. 函数签名与复杂组合别名 (Function Signatures & Compositions)
# ==============================================================================
# 这些别名用于注解复杂的函数签名，尤其是那些返回函数或复杂元组的。

# `get_path` 函数返回的路径工厂 (Path Factory) 的类型。
PathFactory = Callable[..., Path]

# `get_path` 函数的联合返回类型。
PathLike = Union[Path, PathFactory]

# `DataSplitter` 的 `__next__` 方法返回的复杂元组类型。
# 注意: 使用字符串'InteractionStore'来避免循环导入问题。
SplitResult = tuple[
    "InteractionStore",  # noqa: F821 # type: ignore
    "InteractionStore",  # noqa: F821 # type: ignore
    "InteractionStore",  # noqa: F821 # type: ignore
    set[LogicID],
]


# ==============================================================================
# 5. TemplateKey (用于 `pathing.py` 的 @overload)
# ==============================================================================
# ATTENTION: MANUAL MAINTENANCE REQUIRED
# -------------------------------------
# 这个Literal类型用于帮助MyPy静态地识别哪些路径键会返回一个Callable。
# 每当你在YAML配置中新增或修改一个【路径模板】(包含"{...}")时，
# 都需要在这里手动更新这个列表。
# -------------------------------------
TemplatePathKey = Literal[
    "processed.specific.graph_template",
    "processed.specific.labels_template",
    "cache.features.template",
]

StaticPathKey = Literal[
    # Raw data files
    "raw.authoritative_dti",
    "raw.raw_tsv",
    "raw.raw_json",
    "raw.dummy_file_to_get_dir",
    "raw.interactions",
    "raw.ligands",
    "raw.protein_links",
    "raw.protein_aliases",
    # Processed common files
    "processed.common.nodes_metadata",
    "processed.common.node_features",
    "processed.common.pure_physical_edges",
    "processed.common.uniprot_whitelist",
    "processed.common.cid_whitelist",
    # Processed common directory paths (for similarity matrices)
    "processed.common.similarity_matrices.molecule_chunks_dir",
    "processed.common.similarity_matrices.protein_chunks_dir",
    # Cache ID files
    "cache.ids.uniprot_whitelist",
    "cache.ids.cid_whitelist",
    "cache.ids.brenda_name_to_cid",
    "cache.ids.enriched_protein_sequences",
    "cache.ids.enriched_molecule_smiles",
    # Asset files
    "assets.uniprot_proteome_tsv",
]
if TYPE_CHECKING:
    from .configs import AppConfig, EntitySelectorConfig, InteractionSelectorConfig
    from .data_processing.services.interaction_store import InteractionStore

__all__ = [
    "AppConfig",
    "EntitySelectorConfig",
    "InteractionSelectorConfig",
    "CID",
    "PID",
    "AuthID",
    "LogicID",
    "LocalID",
    "SMILES",
    "ProteinSequence",
    "SourceDataset",
    "EdgeScore",
    "NodeCategory",
    "NodeType",
    "BaseRelation",
    "EdgeTypeName",
    "DiagnosticStage",
    "NodeProfile",
    "AuthInteractionTuple",
    "LogicInteractionQuintuple",
    "LocalInteractionQuintuple",
    "FeatureDict",
    "ProcessorOutputs",
    "PathFactory",
    "PathLike",
    "SplitResult",
    "TemplatePathKey",
    "StaticPathKey",
]


def __getattr__(name: str) -> Any:
    """Lazy re-export to break circular import: typing → configs → selectors → typing."""
    if name in ("AppConfig", "EntitySelectorConfig", "InteractionSelectorConfig"):
        from .configs import AppConfig, EntitySelectorConfig, InteractionSelectorConfig

        _lazy = {
            "AppConfig": AppConfig,
            "EntitySelectorConfig": EntitySelectorConfig,
            "InteractionSelectorConfig": InteractionSelectorConfig,
        }
        return _lazy[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
