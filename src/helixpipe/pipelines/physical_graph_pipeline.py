import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from helixpipe.data_processing import (
    IDMapper,
    InteractionStore,
    StructureProvider,
    validate_and_filter_entities,
)
from helixpipe.typing import AppConfig, ProcessorOutputs
from helixpipe.utils import get_path

from .diagnostics_pipeline import maybe_run_physical_graph_diagnostics

logger = logging.getLogger(__name__)


@dataclass
class PhysicalGraphPrepareResult:
    success: bool
    id_mapper: Optional[IDMapper] = None
    relation_store: Optional[InteractionStore] = None
    valid_entities_df: Optional[pd.DataFrame] = None
    message: Optional[str] = None
    diagnostics_report_paths: list[Path] = field(default_factory=list)


def prepare_physical_graph(
    config: AppConfig, processor_outputs: ProcessorOutputs
) -> PhysicalGraphPrepareResult:
    """
    【核心编排器: Stage 1 ~ Stage 5】
    执行数据聚合、中心化校验和最终物理底图的过滤。
    执行完毕后，自动触发快照落盘。
    """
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
        return PhysicalGraphPrepareResult(success=False, message=message)

    # === STAGE 3: 实体丰富化 ===
    enriched_entities_df = _stage3_enrich_entities(raw_entities_df, config, provider)

    # === STAGE 4: 中心化校验 ===
    valid_entities_df = _stage4_validate_entities(enriched_entities_df, config)
    if valid_entities_df.empty:
        message = "No entities passed validation. Halting pipeline."
        logger.warning("\n⚠️  %s", message)
        return PhysicalGraphPrepareResult(success=False, message=message)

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
        return PhysicalGraphPrepareResult(success=False, message=message)

    # ========================================================
    # 快照落盘 (Checkpointing)
    # ========================================================
    if config.runtime.dump_physical_graph:
        edges_dump_path = get_path(config, "processed.common.pure_physical_edges")
        pure_interaction_store.dump_to_parquet(edges_dump_path)

    diagnostics_report_paths = maybe_run_physical_graph_diagnostics(
        config=config,
        id_mapper=id_mapper,
        pure_interaction_store=pure_interaction_store,
        valid_entities_df=valid_entities_df,
    )

    return PhysicalGraphPrepareResult(
        success=True,
        id_mapper=id_mapper,
        relation_store=pure_interaction_store,
        valid_entities_df=valid_entities_df,
        diagnostics_report_paths=diagnostics_report_paths,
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

    valid_df = validate_and_filter_entities(enriched_df, config)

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
