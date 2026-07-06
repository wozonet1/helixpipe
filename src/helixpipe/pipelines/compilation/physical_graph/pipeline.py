import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from helixpipe.data_processing import (
    IDMapper,
    InteractionStore,
    StructureProvider,
)
from helixpipe.diagnostics import (
    AuditLedger,
)
from helixpipe.typing import AppConfig, ProcessorOutputs
from helixpipe.utils import get_path

from .validate_entities_step import run_validate_entities_step

logger = logging.getLogger(__name__)


@dataclass
class PhysicalGraphPrepareResult:
    success: bool
    id_mapper: Optional[IDMapper] = None
    relation_store: Optional[InteractionStore] = None
    valid_entities_df: Optional[pd.DataFrame] = None
    audit_ledger: Optional[AuditLedger] = None
    message: Optional[str] = None


def prepare_physical_graph(
    config: AppConfig,
    processor_outputs: ProcessorOutputs,
    audit_ledger: Optional[AuditLedger] = None,
) -> PhysicalGraphPrepareResult:
    """
    【核心编排器: Stage 1 ~ Stage 5】
    执行数据聚合、中心化校验和最终物理底图的过滤。
    执行完毕后，自动触发快照落盘。
    """
    audit_ledger = _resolve_physical_graph_audit_ledger(config, audit_ledger)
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
            success=False, audit_ledger=audit_ledger, message=message
        )

    # === STAGE 3: 实体丰富化 ===
    enriched_entities_df = _stage3_enrich_entities(raw_entities_df, config, provider)

    # === STAGE 4: 中心化校验 ===
    validate_result = run_validate_entities_step(enriched_entities_df, config)
    valid_entities_df = validate_result.data.valid_entities_df
    if audit_ledger is not None:
        audit_ledger.extend_facts(validate_result.audit_facts)
        if validate_result.metadata:
            audit_ledger.metadata.setdefault("step_overviews", {})[
                "validate_entities"
            ] = validate_result.metadata
    if valid_entities_df.empty:
        message = "No entities passed validation. Halting pipeline."
        logger.warning("\n⚠️  %s", message)
        return PhysicalGraphPrepareResult(
            success=False,
            valid_entities_df=valid_entities_df,
            audit_ledger=audit_ledger,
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
            audit_ledger=audit_ledger,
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
        audit_ledger=audit_ledger,
    )


def _resolve_physical_graph_audit_ledger(
    config: AppConfig, audit_ledger: Optional[AuditLedger]
) -> Optional[AuditLedger]:
    if audit_ledger is not None:
        return audit_ledger
    if not config.diagnostics.create_standalone_physical_graph_audit:
        return None
    return AuditLedger(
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
