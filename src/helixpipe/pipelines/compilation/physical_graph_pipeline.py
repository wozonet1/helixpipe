import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from helixpipe.configs.graph_ontology import node_types_by_category
from helixpipe.data_processing import (
    IDMapper,
    InteractionStore,
    StructureProvider,
)
from helixpipe.data_processing.services.components.entity_validation import (
    MoleculeEntityValidator,
    ProteinEntityValidator,
)
from helixpipe.diagnostics import (
    AuditComponentSummary,
    AuditStepContext,
    AuditStepSummary,
    AuditTrail,
    AuditWarning,
    ensure_audit_trail,
)
from helixpipe.typing import AppConfig, ProcessorOutputs
from helixpipe.utils import get_path

from .physical_graph_audit import validate_entities_audit_context

logger = logging.getLogger(__name__)


@dataclass
class PhysicalGraphPrepareResult:
    success: bool
    id_mapper: Optional[IDMapper] = None
    relation_store: Optional[InteractionStore] = None
    valid_entities_df: Optional[pd.DataFrame] = None
    audit_trail: Optional[AuditTrail] = None
    message: Optional[str] = None


@dataclass(frozen=True)
class ValidateEntitiesData:
    valid_entities_df: pd.DataFrame


@dataclass(frozen=True)
class ValidateEntitiesStepResult:
    data: ValidateEntitiesData
    audit_summary: AuditStepSummary


def prepare_physical_graph(
    config: AppConfig,
    processor_outputs: ProcessorOutputs,
    audit_trail: Optional[AuditTrail] = None,
) -> PhysicalGraphPrepareResult:
    """
    【核心编排器: Stage 1 ~ Stage 5】
    执行数据聚合、中心化校验和最终物理底图的过滤。
    执行完毕后，自动触发快照落盘。
    """
    audit_trail = _resolve_physical_graph_audit_trail(config, audit_trail)
    provider = StructureProvider(config, proxies=None)

    # === STAGE 1: 数据聚合 (Aggregation) ===
    id_mapper = IDMapper(processor_outputs=processor_outputs, config=config)
    interaction_store = InteractionStore(
        processor_outputs=processor_outputs, config=config
    )

    # === STAGE 2: 实体清单构建 (Entity Manifest Construction) ===
    raw_entities_df = id_mapper.build_entity_manifest()
    if raw_entities_df.empty:
        message = "No entities found after aggregation. Halting pipeline."
        logger.warning("\n⚠️  %s", message)
        return PhysicalGraphPrepareResult(
            success=False, audit_trail=audit_trail, message=message
        )

    # === STAGE 3: 实体丰富化 ===
    enriched_entities_df = _stage3_enrich_entities(raw_entities_df, config, provider)

    # === STAGE 4: 中心化校验 ===
    validate_result = run_validate_entities_step(enriched_entities_df, config)
    valid_entities_df = validate_result.data.valid_entities_df
    if audit_trail is not None:
        audit_trail.add_step(validate_result.audit_summary)
    if valid_entities_df.empty:
        message = "No entities passed validation. Halting pipeline."
        logger.warning("\n⚠️  %s", message)
        return PhysicalGraphPrepareResult(
            success=False,
            valid_entities_df=valid_entities_df,
            audit_trail=audit_trail,
            message=message,
        )

    # === STAGE 5: 最终交互过滤 ===
    valid_entity_ids = set(valid_entities_df["entity_id"])

    # a. IDMapper 最终化
    id_mapper.finalize_with_valid_entities(valid_entity_ids)
    id_mapper.save_maps_to_csv(valid_entities_df)

    # b. InteractionStore 最终化 (过滤)
    pure_interaction_store = interaction_store.filter_by_valid_entities(
        valid_entity_ids
    )

    if len(pure_interaction_store) == 0:
        message = "No relation records remained after filtering. Halting pipeline."
        logger.warning(message)
        return PhysicalGraphPrepareResult(
            success=False,
            id_mapper=id_mapper,
            relation_store=pure_interaction_store,
            valid_entities_df=valid_entities_df,
            audit_trail=audit_trail,
            message=message,
        )

    # ========================================================
    # 快照落盘 (Checkpointing)
    # ========================================================
    if config.runtime.dump_physical_graph:
        edges_dump_path = get_path(config, "processed.common.pure_physical_edges")
        pure_interaction_store.dump_to_parquet(edges_dump_path)

    return PhysicalGraphPrepareResult(
        success=True,
        id_mapper=id_mapper,
        relation_store=pure_interaction_store,
        valid_entities_df=valid_entities_df,
        audit_trail=audit_trail,
    )


def _resolve_physical_graph_audit_trail(
    config: AppConfig, audit_trail: Optional[AuditTrail]
) -> Optional[AuditTrail]:
    if audit_trail is not None:
        return audit_trail
    if not config.diagnostics.create_standalone_physical_graph_audit:
        return None
    return ensure_audit_trail(
        metadata={
            "run_scope": "standalone_physical_graph_compilation",
            "data_structure": config.data_structure.name,
            "data_params": config.data_params.name,
            "relations": config.relations.name,
            "seed": config.runtime.seed,
        }
    )


def _stage3_enrich_entities(
    raw_entities_df: pd.DataFrame, config: AppConfig, provider: StructureProvider
) -> pd.DataFrame:
    logger.info(
        "\n--- [Pipeline Stage 3] Enriching entities with missing structures... ---"
    )
    enriched_df = raw_entities_df.copy()

    # 筛选出需要丰富化的实体 (structure 列为空)
    to_enrich_mask = enriched_df["structure"].isna()
    if not to_enrich_mask.any():
        logger.info("No missing structures to enrich. Skipping.")
        return enriched_df

    entities_to_enrich = enriched_df[to_enrich_mask]
    logger.info(
        f"Found {len(entities_to_enrich)} entities requiring structure enrichment."
    )

    refetch_flag = config.runtime.force_refetch_structures

    # --- 丰富化分子 (SMILES) ---
    mol_mask = entities_to_enrich["entity_type"].str.contains(
        "molecule|drug|ligand", na=False
    )
    if mol_mask.any():
        cids_series = entities_to_enrich.loc[mol_mask, "entity_id"]
        cids_numeric = pd.to_numeric(cids_series, errors="coerce")
        cids_cleaned = cids_numeric.dropna()
        cids_to_fetch = [int(cid) for cid in cids_cleaned.unique()]

        logger.debug(f"Found {len(cids_to_fetch)} unique, valid integer CIDs to fetch.")

        if cids_to_fetch:
            smiles_map = provider.get_smiles(cids_to_fetch, force_restart=refetch_flag)
            if smiles_map:
                mapped_smiles = enriched_df.loc[to_enrich_mask, "entity_id"].map(
                    smiles_map
                )
                enriched_df["structure"] = enriched_df["structure"].fillna(
                    mapped_smiles
                )

    # --- 丰富化蛋白质 (Sequences) ---
    prot_mask = entities_to_enrich["entity_type"] == "protein"
    if prot_mask.any():
        pids_to_fetch = (
            entities_to_enrich.loc[prot_mask, "entity_id"].dropna().unique().tolist()
        )
        if pids_to_fetch:
            sequence_map = provider.get_sequences(
                pids_to_fetch, force_restart=refetch_flag
            )
            if sequence_map:
                mapped_sequences = enriched_df.loc[to_enrich_mask, "entity_id"].map(
                    sequence_map
                )
                enriched_df["structure"] = enriched_df["structure"].fillna(
                    mapped_sequences
                )

    final_with_structure = enriched_df["structure"].notna().sum()
    logger.info(
        f"Enrichment complete. {final_with_structure} / {len(enriched_df)} entities now have structures."
    )
    return enriched_df


def _stage4_validate_entities(
    enriched_df: pd.DataFrame, config: AppConfig
) -> pd.DataFrame:
    """
    【Pipeline Stage 4】中心化校验。
    应用所有过滤规则（全局 + 来源感知）并执行在线一致性检查。
    """
    logger.info("\n--- [Pipeline Stage 4] Validating and filtering entities... ---")

    valid_df = run_validate_entities_step(enriched_df, config).data.valid_entities_df

    total_input = len(enriched_df)
    total_valid = len(valid_df)
    removed = total_input - total_valid

    if total_valid == 0:
        logger.warning("⚠️  Validation resulted in 0 valid entities!")
    else:
        logger.info(
            f"Validation complete.\n"
            f"    - Input: {total_input}\n"
            f"    - Valid: {total_valid}\n"
            f"    - Removed: {removed} ({removed / total_input:.1%} rejection rate)"
        )

    return valid_df


def run_validate_entities_step(
    enriched_df: pd.DataFrame,
    config: AppConfig,
    audit_context: Optional[AuditStepContext] = None,
) -> ValidateEntitiesStepResult:
    """Validate enriched entities and build the step-level audit overview."""

    context = audit_context or validate_entities_audit_context()
    validated_indices: list = []
    component_summaries: list[AuditComponentSummary] = []

    molecule_types = node_types_by_category(config.knowledge_graph, "molecule")
    molecule_mask = enriched_df["entity_type"].isin(molecule_types)
    protein_types = node_types_by_category(config.knowledge_graph, "protein")
    protein_mask = enriched_df["entity_type"].isin(protein_types)
    _require_dti_entity_categories(molecule_mask, protein_mask)
    unrouted_mask = ~(molecule_mask | protein_mask)
    warnings: list[AuditWarning] = []
    if unrouted_mask.any():
        unrouted_df = enriched_df[unrouted_mask]
        warnings.append(
            AuditWarning.from_affected_records(
                code="unrouted_entity_type",
                affected_records=unrouted_df,
                message=(
                    "Some entities were not routed to molecule or protein validation. "
                    "This indicates an upstream ontology or entity-manifest contract gap."
                ),
                owner="validate_entities",
                metadata={
                    "expected_entity_types": {
                        "molecule": sorted(str(value) for value in molecule_types),
                        "protein": sorted(str(value) for value in protein_types),
                    },
                    "unrouted_entity_type_counts": _value_counts(
                        unrouted_df, "entity_type"
                    ),
                },
            )
        )

    molecule_df = enriched_df[molecule_mask]
    molecule_result = MoleculeEntityValidator(
        config=config,
        audit_context=context.for_component("MoleculeEntityValidator"),
    ).validate(molecule_df)
    molecule_valid_mask = molecule_result.data.valid_mask
    validated_indices.extend(molecule_valid_mask[molecule_valid_mask].index.tolist())
    component_summaries.append(molecule_result.audit_summary)

    protein_df = enriched_df[protein_mask]
    protein_result = ProteinEntityValidator(
        config=config,
        audit_context=context.for_component("ProteinEntityValidator"),
    ).validate(protein_df)
    protein_valid_mask = protein_result.data.valid_mask
    validated_indices.extend(protein_valid_mask[protein_valid_mask].index.tolist())
    component_summaries.append(protein_result.audit_summary)

    valid_df = enriched_df.loc[validated_indices].copy()
    return ValidateEntitiesStepResult(
        data=ValidateEntitiesData(valid_entities_df=valid_df),
        audit_summary=build_validate_entities_audit_summary(
            component_summaries=component_summaries,
            enriched_df=enriched_df,
            valid_df=valid_df,
            audit_context=context,
            warnings=warnings,
        ),
    )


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
            "DTI validate_entities step requires both molecule and protein "
            f"entity categories; missing: {missing}. Use a dedicated pipeline "
            "for non-DTI graph compilation."
        )


def build_validate_entities_audit_summary(
    *,
    component_summaries: list[AuditComponentSummary],
    enriched_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    audit_context: Optional[AuditStepContext] = None,
    warnings: Optional[list[AuditWarning]] = None,
) -> AuditStepSummary:
    """Build the user-facing entity validation overview projection."""

    context = audit_context or validate_entities_audit_context()
    return context.from_components(
        component_summaries=component_summaries,
        input_count=len(enriched_df),
        output_count=len(valid_df),
        dropped_count=max(len(enriched_df) - len(valid_df), 0),
        warnings=warnings,
        metadata={
            "view_kind": "entity_validation_overview",
            "entity_type_counts": _value_counts(enriched_df, "entity_type"),
            "valid_entity_type_counts": _value_counts(valid_df, "entity_type"),
        },
    )


def _value_counts(dataframe: pd.DataFrame, column: str) -> dict[str, int]:
    if dataframe.empty or column not in dataframe.columns:
        return {}
    return {
        str(value): int(count)
        for value, count in dataframe[column].astype(object).value_counts().items()
    }
