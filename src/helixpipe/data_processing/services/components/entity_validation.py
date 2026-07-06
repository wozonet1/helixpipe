# src/helixpipe/data_processing/services/components/entity_validation.py

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from helixpipe.configs import AppConfig
from helixpipe.configs.graph_ontology import node_types_by_category
from helixpipe.data_processing.services.capabilities.id_validation import (
    get_human_uniprot_whitelist,
    get_valid_pubchem_cids,
)
from helixpipe.data_processing.services.capabilities.structure_validation import (
    validate_protein_structure,
    validate_smiles_structure,
    validate_uniprot_accession,
)
from helixpipe.data_processing.services.components.molecule_property_filtering import (
    MoleculePropertyFilterer,
)
from helixpipe.diagnostics import (
    AuditComponentContext,
    AuditEvent,
    AuditFact,
    AuditPipelineContext,
)
from helixpipe.domain import entity_selector_from_row

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EntityValidationData:
    valid_mask: pd.Series


@dataclass(frozen=True)
class EntityValidationComponentResult:
    data: EntityValidationData
    audit_facts: tuple[AuditFact, ...] = ()


# ==============================================================================
# 1. 分子校验逻辑 (Molecule Validation)
# ==============================================================================


def _validate_molecules(
    id_series: pd.Series,
    structure_series: pd.Series,
    config: AppConfig,
) -> pd.Series:
    """
    分子身份与结构校验：PubChem CID -> SMILES 结构。
    """
    if id_series.empty:
        return pd.Series(dtype=bool)

    # 1. 基础校验 (ID 格式 & SMILES 语法)
    #    pd.to_numeric + astype('Int64') 将 2244.0 / "2244" / "2244.0" 统一为 Int64，
    #    与 get_valid_pubchem_cids 返回的 set[int] 类型一致，解决 BUG-06 的 float 漂移问题。
    valid_cids = get_valid_pubchem_cids(set(id_series), config)
    id_mask = pd.to_numeric(id_series, errors="coerce").astype("Int64").isin(valid_cids)

    canonical_smiles = validate_smiles_structure(structure_series)
    structure_mask = canonical_smiles.notna()

    return id_mask & structure_mask


class MoleculeEntityValidator:
    """Validate molecule-like entities and report molecule validation audit."""

    def __init__(
        self,
        config: AppConfig,
        audit_context: Optional[AuditComponentContext] = None,
    ) -> None:
        self._config = config
        self._audit_context = audit_context or AuditPipelineContext(
            data_layer="relation_record"
        ).for_step("validate_entities").for_component("MoleculeEntityValidator")

    def validate(self, entities_df: pd.DataFrame) -> EntityValidationComponentResult:
        valid_mask = _validate_molecules(
            id_series=entities_df["entity_id"],
            structure_series=entities_df["structure"],
            config=self._config,
        )
        return EntityValidationComponentResult(
            data=EntityValidationData(valid_mask=valid_mask),
            audit_facts=self._build_audit_facts(
                entities_df=entities_df,
                valid_mask=valid_mask,
            ),
        )

    def _build_audit_facts(
        self, *, entities_df: pd.DataFrame, valid_mask: pd.Series
    ) -> tuple[AuditFact, ...]:
        return _build_entity_validation_facts(
            audit_context=self._audit_context,
            config=self._config,
            rejected_df=entities_df.loc[~valid_mask],
            event_code="failed_molecule_identity_or_structure",
            condition_code="failed_molecule_identity_or_structure",
        )


# ==============================================================================
# 2. 蛋白质校验逻辑 (Protein Validation)
# ==============================================================================


def _is_purely_string_source(sources: object) -> bool:
    """判断实体是否仅来自 STRING 数据源。"""
    if isinstance(sources, (list, set, frozenset)):
        return all(s == "stringdb" for s in sources)
    return False


def _validate_proteins(
    id_series: pd.Series,
    structure_series: pd.Series,
    source_series: pd.Series,
    config: AppConfig,
) -> pd.Series:
    """
    蛋白质校验流水线（来源感知分层过滤）：
    - 非 STRING 来源：严格白名单验证（reviewed human proteome）
    - 纯 STRING 来源：仅 UniProt ID 格式验证（STRING 9606 已由数据源保证人类蛋白）
    - 两组都经过序列结构字符集检查
    """
    if id_series.empty:
        return pd.Series(dtype=bool)

    df = pd.DataFrame(
        {
            "id": id_series,
            "structure": structure_series,
            "sources": source_series,
        }
    )

    # 分组：纯 STRING 来源 vs 其他
    is_string_only = df["sources"].apply(_is_purely_string_source)
    string_mask = is_string_only
    strict_mask = ~is_string_only

    # 初始化结果列
    df["id_is_valid"] = False

    # --- 非 STRING 蛋白：白名单验证 ---
    if strict_mask.any():
        strict_ids = set(df.loc[strict_mask, "id"])
        valid_pids = get_human_uniprot_whitelist(strict_ids, config)
        if not valid_pids:
            raise RuntimeError(
                "UniProt whitelist is empty after loading — the proteome TSV is missing or corrupt. "
                "Check data/assets/uniprotkb_proteome_UP000005640.tsv."
            )
        df.loc[strict_mask, "id_is_valid"] = df.loc[strict_mask, "id"].isin(valid_pids)

    # --- 纯 STRING 蛋白：仅格式验证 ---
    if string_mask.any():
        string_ids = set(df.loc[string_mask, "id"])
        valid_formatted = validate_uniprot_accession(string_ids)
        df.loc[string_mask, "id_is_valid"] = df.loc[string_mask, "id"].isin(
            valid_formatted
        )

    # --- 序列结构验证（两组都做）---
    df["structure_is_valid"] = validate_protein_structure(df["structure"])

    return df["id_is_valid"] & df["structure_is_valid"]


class ProteinEntityValidator:
    """Validate protein entities and report protein validation audit."""

    def __init__(
        self,
        config: AppConfig,
        audit_context: Optional[AuditComponentContext] = None,
    ) -> None:
        self._config = config
        self._audit_context = audit_context or AuditPipelineContext(
            data_layer="relation_record"
        ).for_step("validate_entities").for_component("ProteinEntityValidator")

    def validate(self, entities_df: pd.DataFrame) -> EntityValidationComponentResult:
        valid_mask = _validate_proteins(
            id_series=entities_df["entity_id"],
            structure_series=entities_df["structure"],
            source_series=entities_df["source_dataset"],
            config=self._config,
        )
        return EntityValidationComponentResult(
            data=EntityValidationData(valid_mask=valid_mask),
            audit_facts=self._build_audit_facts(
                entities_df=entities_df,
                valid_mask=valid_mask,
            ),
        )

    def _build_audit_facts(
        self, *, entities_df: pd.DataFrame, valid_mask: pd.Series
    ) -> tuple[AuditFact, ...]:
        return _build_entity_validation_facts(
            audit_context=self._audit_context,
            config=self._config,
            rejected_df=entities_df.loc[~valid_mask],
            event_code="failed_protein_validation",
            condition_code="failed_protein_validation",
        )


def _build_entity_validation_facts(
    *,
    audit_context: AuditComponentContext,
    config: AppConfig,
    rejected_df: pd.DataFrame,
    event_code: str,
    condition_code: str,
) -> tuple[AuditFact, ...]:
    return tuple(
        audit_context.make_fact(
            subject_selector=entity_selector_from_row(row, config.knowledge_graph),
            event=AuditEvent(
                event_type="dropped",
                event_code=event_code,
                condition_code=condition_code,
                detail={"drop_reason": event_code},
            ),
        )
        for _, row in rejected_df.iterrows()
    )


# ==============================================================================
# 4. 主入口 (Main Entry Point)
# ==============================================================================


def validate_and_filter_entities(
    entities_df: pd.DataFrame, config: AppConfig
) -> pd.DataFrame:
    """
    中心化的实体校验与过滤服务入口。

    Args:
        entities_df: 包含 'entity_id', 'entity_type', 'structure', 'source_dataset' 的 DataFrame。
        config: 全局配置。

    Returns:
        pd.DataFrame: 过滤后的纯净 DataFrame。
    """
    if config.runtime.verbose > 0:
        logger.info(
            "\n--- [Entity Validator] Starting unified entity validation service... ---"
        )

    if entities_df.empty:
        return pd.DataFrame()

    validated_indices = []

    # --- 分子部分 ---
    molecule_types = node_types_by_category(config.knowledge_graph, "molecule")
    molecule_mask = entities_df["entity_type"].isin(molecule_types)

    # --- 蛋白质部分 ---
    protein_types = node_types_by_category(config.knowledge_graph, "protein")
    protein_mask = entities_df["entity_type"].isin(protein_types)
    _require_dti_entity_categories(molecule_mask, protein_mask)

    if config.runtime.verbose > 0:
        logger.info(f"  -> Validating {molecule_mask.sum()} molecule entities...")
    molecule_df = entities_df[molecule_mask]

    molecule_result = MoleculeEntityValidator(config=config).validate(molecule_df)
    valid_molecule_mask = molecule_result.data.valid_mask
    property_result = MoleculePropertyFilterer(config=config).filter(
        molecule_df.loc[valid_molecule_mask].copy()
    )
    valid_property_mask = property_result.data.valid_mask
    validated_indices.extend(valid_property_mask[valid_property_mask].index.tolist())

    if config.runtime.verbose > 0:
        logger.info(f"  -> Validating {protein_mask.sum()} protein entities...")

    protein_df = entities_df[protein_mask]

    protein_result = ProteinEntityValidator(config=config).validate(protein_df)
    valid_protein_mask = protein_result.data.valid_mask
    validated_indices.extend(valid_protein_mask[valid_protein_mask].index.tolist())

    # --- 重新组装 ---
    final_df = entities_df.loc[validated_indices].copy()

    if config.runtime.verbose > 0:
        logger.info(
            f"--- [Entity Validator] Complete. {len(final_df)} / {len(entities_df)} entities passed validation. ---"
        )

    return final_df


def _require_dti_entity_categories(
    molecule_mask: pd.Series, protein_mask: pd.Series
) -> None:
    missing_categories = []
    if not molecule_mask.any():
        missing_categories.append("molecule")
    if not protein_mask.any():
        missing_categories.append("protein")
    if missing_categories:
        missing = ", ".join(missing_categories)
        raise ValueError(
            "DTI entity validation requires both molecule and protein entity "
            f"categories; missing: {missing}. Use a dedicated pipeline for "
            "non-DTI graph compilation."
        )
