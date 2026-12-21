# 文件: src/helixpipe/data_processing/services/graph_context.py
# 图构建上下文工具函数（原 GraphBuildContext 类拆解为纯函数）

import logging
from typing import TYPE_CHECKING

import pandas as pd
import torch

from helixpipe.typing import (
    LocalID,
    LocalInteractionQuintuple,
    LogicID,
    LogicInteractionQuintuple,
    NodeType,
)

if TYPE_CHECKING:
    from .id_mapper import IDMapper

logger = logging.getLogger(__name__)


def build_local_id_mapping(
    relevant_mol_ids: set[LogicID],
    relevant_prot_ids: set[LogicID],
) -> tuple[dict[LogicID, LocalID], list[LogicID], int]:
    """
    构建全局逻辑ID → 局部0-based ID 的映射。

    排序规则：分子在前，蛋白质在后，各自按 ID 升序。

    Returns:
        (global_to_local, local_to_global, num_local_mols)
    """
    g2l: dict[LogicID, LocalID] = {}
    l2g: list[LogicID] = []
    current = 0

    for gid in sorted(relevant_mol_ids):
        g2l[gid] = current
        l2g.append(gid)
        current += 1
    num_mols = current

    for gid in sorted(relevant_prot_ids):
        g2l[gid] = current
        l2g.append(gid)
        current += 1

    logger.debug(
        f"  [build_local_id_mapping] Molecules: {num_mols}, "
        f"Proteins: {current - num_mols}, Total: {current}"
    )
    return g2l, l2g, num_mols


def slice_embeddings(
    local_to_global: list[LogicID],
    num_mols: int,
    global_mol_embeddings: torch.Tensor,
    global_prot_embeddings: torch.Tensor,
    molecule_row_by_logic_id: dict[LogicID, int],
    protein_row_by_logic_id: dict[LogicID, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    根据显式 LogicID -> feature row binding 切片当前 fold 的 embedding。

    LogicID 是科研身份，不是矩阵位置；即使类别优先级或编号布局变化，也不能
    用连续区间偏移推导 feature row。
    """
    if num_mols > 0:
        missing = [
            logic_id
            for logic_id in local_to_global[:num_mols]
            if logic_id not in molecule_row_by_logic_id
        ]
        if missing:
            raise ValueError(
                f"Missing molecule feature rows for LogicIDs: {missing[:10]}"
            )
        mol_indices = torch.tensor(
            [
                molecule_row_by_logic_id[logic_id]
                for logic_id in local_to_global[:num_mols]
            ],
            dtype=torch.long,
        )
        local_mol = global_mol_embeddings[mol_indices]
    else:
        local_mol = torch.empty(
            0,
            global_mol_embeddings.shape[1] if global_mol_embeddings.numel() > 0 else 0,
        )

    num_prots = len(local_to_global) - num_mols
    if num_prots > 0:
        missing = [
            logic_id
            for logic_id in local_to_global[num_mols:]
            if logic_id not in protein_row_by_logic_id
        ]
        if missing:
            raise ValueError(
                f"Missing protein feature rows for LogicIDs: {missing[:10]}"
            )
        prot_indices = torch.tensor(
            [
                protein_row_by_logic_id[logic_id]
                for logic_id in local_to_global[num_mols:]
            ],
            dtype=torch.long,
        )
        local_prot = global_prot_embeddings[prot_indices]
    else:
        local_prot = torch.empty(
            0,
            global_prot_embeddings.shape[1]
            if global_prot_embeddings.numel() > 0
            else 0,
        )

    logger.debug(
        f"  [slice_embeddings] Molecules: {local_mol.shape}, Proteins: {local_prot.shape}"
    )
    return local_mol, local_prot


def build_feature_row_maps(
    id_mapper: "IDMapper",
) -> tuple[dict[LogicID, int], dict[LogicID, int]]:
    """按 feature pipeline 的规范拼接顺序建立显式行映射。"""
    molecule_logic_ids: list[LogicID] = []
    protein_logic_ids: list[LogicID] = []
    for node_type in id_mapper.node_types:
        target = None
        if id_mapper.is_molecule(node_type):
            target = molecule_logic_ids
        elif id_mapper.is_protein(node_type):
            target = protein_logic_ids
        if target is None:
            continue
        target.extend(
            id_mapper.auth_id_to_logic_id_map[auth_id]
            for auth_id in id_mapper.get_ordered_ids(node_type)
        )
    return (
        {logic_id: row for row, logic_id in enumerate(molecule_logic_ids)},
        {logic_id: row for row, logic_id in enumerate(protein_logic_ids)},
    )


def build_local_id_to_type(
    local_to_global: list[LogicID],
    id_mapper: "IDMapper",
) -> dict[LocalID, NodeType]:
    """根据局部→全局映射，查询 IDMapper 构建局部 ID→类型的字典。"""
    result: dict[LocalID, NodeType] = {}
    for local_id, global_id in enumerate(local_to_global):
        profile = id_mapper.get_profile_by_logic_id(global_id)
        if profile is None:
            raise RuntimeError(f"Failed to get node profile for logic ID: {global_id}")
        result[local_id] = profile.node_type
    return result


def convert_quintuples_to_local(
    global_quintuples: list[LogicInteractionQuintuple],
    g2l: dict[LogicID, LocalID],
) -> list[LocalInteractionQuintuple]:
    """将使用全局ID的五元组列表转换为使用局部ID。只保留两端都在映射中的对。"""
    return [
        (g2l[u], g2l[v], r, src, raw_score)
        for u, v, r, src, raw_score in global_quintuples
        if u in g2l and v in g2l
    ]


def convert_ids_to_local(
    global_ids: set[LogicID],
    g2l: dict[LogicID, LocalID],
) -> set[LocalID]:
    """将全局逻辑ID集合转换为局部ID集合。"""
    return {g2l[gid] for gid in global_ids if gid in g2l}


def convert_dataframe_to_global(
    local_df: pd.DataFrame,
    source_col: str,
    target_col: str,
    local_to_global: list[LogicID],
) -> pd.DataFrame:
    """将使用局部ID的 DataFrame 转换回使用全局ID。"""
    if local_df.empty:
        return local_df
    global_df = local_df.copy()
    reverse_map = pd.Series(local_to_global)
    global_df[source_col] = global_df[source_col].map(reverse_map)
    global_df[target_col] = global_df[target_col].map(reverse_map)
    return global_df
