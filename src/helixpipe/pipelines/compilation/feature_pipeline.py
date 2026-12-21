import hashlib
import json
import logging
from typing import Sequence, cast

import numpy as np
import pandas as pd
import torch

import helixlib as hx
from helixpipe.data_processing import IDMapper
from helixpipe.data_processing.services.graph_context import build_feature_row_maps
from helixpipe.features import extract_features
from helixpipe.typing import (
    CID,
    PID,
    AppConfig,
    AuthID,
    FeatureDict,
    NodeCategory,
)
from helixpipe.utils import get_path
from helixpipe.utils.atomic_io import atomic_save_numpy, atomic_write_json

logger = logging.getLogger(__name__)


def _feature_order_metadata(id_mapper: IDMapper) -> dict[str, object]:
    """生成可复算的 feature row identity 证据。"""
    molecule_rows, protein_rows = build_feature_row_maps(id_mapper)
    molecule_logic_ids = [
        logic_id
        for logic_id, _row in sorted(molecule_rows.items(), key=lambda item: item[1])
    ]
    protein_logic_ids = [
        logic_id
        for logic_id, _row in sorted(protein_rows.items(), key=lambda item: item[1])
    ]
    identities = [
        (
            str(id_mapper.logic_id_to_type_map[key]),
            str(id_mapper.logic_id_to_auth_id_map[key]),
        )
        for key in molecule_logic_ids + protein_logic_ids
    ]
    canonical = json.dumps(
        {
            "molecule_logic_ids": molecule_logic_ids,
            "protein_logic_ids": protein_logic_ids,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "molecule_logic_ids": molecule_logic_ids,
        "protein_logic_ids": protein_logic_ids,
        "entity_identity_sha256": hashlib.sha256(
            json.dumps(identities, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "node_order_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def _stage6_generate_features(
    config: AppConfig,
    id_mapper: IDMapper,
    entities_with_structures: pd.DataFrame,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    【V2 - 通用亚型版】为所有纯净实体生成或加载特征嵌入。

    该函数通过动态查询IDMapper来处理任意数量的分子和蛋白质亚型。
    """
    logger.info(
        "\n--- [Pipeline Stage 6] Generating or loading node features for all subtypes... ---"
    )

    final_features_path = get_path(config, "processed.common.node_features")
    metadata_path = (
        final_features_path.parent / f"{final_features_path.stem}_metadata.json"
    )
    feature_flag = config.runtime.force_regenerate_features
    expected_order = _feature_order_metadata(id_mapper)
    # --- 缓存检查 (含元数据校验) ---
    if final_features_path.exists() and not feature_flag:
        features_np = np.load(final_features_path)
        valid_cache = True

        if len(features_np) != id_mapper.num_total_nodes:
            logger.warning(
                f"    - Cached feature count ({len(features_np)}) != IDMapper count ({id_mapper.num_total_nodes}). Regenerating."
            )
            valid_cache = False
        elif metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            mol_model = config.data_params.feature_extractors["molecule"].model_name
            prot_model = config.data_params.feature_extractors["protein"].model_name
            if (
                metadata.get("molecule_model") != mol_model
                or metadata.get("protein_model") != prot_model
            ):
                logger.warning(
                    "    - Cached feature metadata does not match current config model names. Regenerating."
                )
                valid_cache = False
            elif metadata.get("embedding_dim") != features_np.shape[1]:
                logger.warning(
                    f"    - Cached embedding dim ({features_np.shape[1]}) != expected ({metadata.get('embedding_dim')}). Regenerating."
                )
                valid_cache = False
            elif any(
                metadata.get(key) != value for key, value in expected_order.items()
            ):
                logger.warning(
                    "    - Cached feature row identity does not match the current IDMapper. Regenerating."
                )
                valid_cache = False
        else:
            logger.warning(
                "    - Feature metadata file missing. Cannot verify cache integrity. Regenerating."
            )
            valid_cache = False

        if valid_cache:
            logger.info(
                f"--> [Cache Hit] Loading features from '{final_features_path.name}'. Shape: {features_np.shape}"
            )
            num_molecules = id_mapper.num_molecules
            molecule_embeddings = torch.from_numpy(features_np[:num_molecules])
            protein_embeddings = torch.from_numpy(features_np[num_molecules:])
            return molecule_embeddings, protein_embeddings

    logger.info("--> [Cache Miss/Regenerate] Starting feature calculation process...")

    # --- 1. “分类打包”工作流 ---
    ordered_molecule_ids: list[CID] = []
    ordered_protein_ids: list[PID] = []

    node_types = id_mapper.node_types
    for node_type in node_types:
        if id_mapper.is_molecule(node_type):
            ordered_molecule_ids.extend(
                cast(list[CID], id_mapper.get_ordered_ids(node_type))
            )
        elif id_mapper.is_protein(node_type):
            ordered_protein_ids.extend(
                cast(list[PID], id_mapper.get_ordered_ids(node_type))
            )

    structure_map = entities_with_structures.set_index("entity_id")["structure"]

    ordered_smiles = [structure_map.get(mid) for mid in ordered_molecule_ids]
    ordered_sequences = [structure_map.get(pid) for pid in ordered_protein_ids]

    # --- 2. 调用特征提取器 ---
    device = torch.device(config.runtime.gpu if torch.cuda.is_available() else "cpu")

    molecule_features_dict = {}
    if ordered_molecule_ids:
        molecule_features_dict = extract_features(
            node_type="molecule",
            config=config,
            device=device,
            authoritative_ids=ordered_molecule_ids,
            sequences_or_smiles=ordered_smiles,
            force_regenerate=feature_flag,
        )

    protein_features_dict = {}
    if ordered_protein_ids:
        protein_features_dict = extract_features(
            node_type="protein",
            config=config,
            device=device,
            authoritative_ids=ordered_protein_ids,
            sequences_or_smiles=ordered_sequences,
            force_regenerate=feature_flag,
        )

    # --- 3. 按顺序组装最终的特征矩阵 ---
    def extract_ordered_embeddings(
        ordered_ids: Sequence[AuthID],
        features_dict: FeatureDict,
        node_category: NodeCategory,
    ) -> list[torch.Tensor]:
        ordered_embeddings = []
        for entity_id in ordered_ids:
            feature = features_dict.get(entity_id)
            if feature is None:
                raise RuntimeError(
                    f"Feature extraction failed for {node_category} node with ID: {entity_id}."
                )
            ordered_embeddings.append(feature)
        return ordered_embeddings

    ordered_mol_embeddings = extract_ordered_embeddings(
        ordered_ids=ordered_molecule_ids,
        features_dict=molecule_features_dict,
        node_category="molecule",
    )
    ordered_prot_embeddings = extract_ordered_embeddings(
        ordered_ids=ordered_protein_ids,
        features_dict=protein_features_dict,
        node_category="protein",
    )
    molecule_embeddings = (
        torch.stack(ordered_mol_embeddings)
        if ordered_mol_embeddings
        else torch.empty(0, 0)
    )
    protein_embeddings = (
        torch.stack(ordered_prot_embeddings)
        if ordered_prot_embeddings
        else torch.empty(0, 0)
    )

    # --- 4. 维度对齐与保存 (逻辑不变) ---
    # TODO: Linear 投影使用随机权重且不持久化。如果缓存部分失效（如仅重新提取
    #       分子嵌入），此分支可能执行也可能不执行，导致维度不一致。
    #       应保存投影权重或在配置中强制要求相同维度的模型。
    if (
        molecule_embeddings.numel() > 0
        and protein_embeddings.numel() > 0
        and molecule_embeddings.shape[1] != protein_embeddings.shape[1]
    ):
        logger.warning(
            "    - WARNING: Embedding dimensions differ. Applying linear projection."
        )
        proj = torch.nn.Linear(
            molecule_embeddings.shape[1], protein_embeddings.shape[1]
        ).to(device)
        molecule_embeddings = proj(molecule_embeddings.to(device)).cpu()

    all_feature_embeddings = (
        torch.cat([molecule_embeddings, protein_embeddings], dim=0)
        .cpu()
        .detach()
        .numpy()
    )
    hx.ensure_path_exists(final_features_path)
    # 中断后不能让旧身份元数据被用于新矩阵。
    metadata_path.unlink(missing_ok=True)
    atomic_save_numpy(final_features_path, all_feature_embeddings)

    feat_cfg = config.data_params.feature_extractors
    metadata = {
        "molecule_model": feat_cfg["molecule"].model_name,
        "protein_model": feat_cfg["protein"].model_name,
        "embedding_dim": all_feature_embeddings.shape[1],
        **expected_order,
    }
    atomic_write_json(metadata_path, metadata)

    logger.info(
        f"--> Final aggregated features saved to: '{final_features_path.name}'. Shape: {all_feature_embeddings.shape}"
    )

    return molecule_embeddings, protein_embeddings
