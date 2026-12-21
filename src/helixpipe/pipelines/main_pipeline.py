import logging

from helixpipe.diagnostics import AuditLedger
from helixpipe.typing import AppConfig, ProcessorOutputs

from .compilation import (
    PhysicalGraphPrepareResult,
    _stage3_enrich_entities,
    _stage4_validate_entities,
    _stage6_generate_features,
    _stage7_split_and_build_graphs,
    prepare_physical_graph,
)
from .compilation.artifacts import compilation_artifacts
from .compilation.materialization import MaterializationRun
from .diagnostics import (
    run_physical_graph_diagnostics,
    should_run_diagnostics,
)

logger = logging.getLogger(__name__)


def process_data(config: AppConfig, processor_outputs: ProcessorOutputs) -> AuditLedger:
    """
    【V5 - 最终完整编排版】数据处理的总编排器。
    """
    if not processor_outputs:
        raise ValueError(
            "Cannot process data: Input processor_outputs dictionary is empty."
        )
    with MaterializationRun(config, compilation_artifacts(config)) as materialization:
        audit_ledger = AuditLedger(
            metadata={
                "run_scope": "main_data_compilation",
                "materialization_run_id": materialization.run_id,
                "data_structure": config.data_structure.name,
                "data_params": config.data_params.name,
                "relations": config.relations.name,
                "seed": config.runtime.seed,
            }
        )

        # === STAGE 1 ~ 5: 物理底图构建 & 落盘 ===
        prepare_result = prepare_physical_graph(
            config, processor_outputs, audit_ledger=audit_ledger
        )
        if not prepare_result.success:
            raise RuntimeError(
                f"Cannot continue data processing: {prepare_result.message}"
            )

        id_mapper = prepare_result.id_mapper
        pure_interaction_store = prepare_result.relation_store
        valid_entities_df = prepare_result.valid_entities_df
        if (
            id_mapper is None
            or pure_interaction_store is None
            or valid_entities_df is None
        ):
            raise RuntimeError(
                "Physical graph preparation succeeded without required result fields."
            )

        if should_run_diagnostics(config, "physical_graph"):
            run_physical_graph_diagnostics(
                config=config,
                id_mapper=id_mapper,
                pure_interaction_store=pure_interaction_store,
                valid_entities_df=valid_entities_df,
            )

        molecule_embeddings, protein_embeddings = _stage6_generate_features(
            config=config,
            id_mapper=id_mapper,
            entities_with_structures=valid_entities_df,
        )

        audit_ledger = _stage7_split_and_build_graphs(
            config=config,
            id_mapper=id_mapper,
            pure_interaction_store=pure_interaction_store,
            molecule_embeddings=molecule_embeddings,
            protein_embeddings=protein_embeddings,
            audit_ledger=audit_ledger,
        )
        materialization.bind_split_plan(audit_ledger.metadata.get("step_overviews", {}))

    logger.info(
        "\n✅ All data processing stages (up to dispatching) completed successfully!"
    )
    return audit_ledger


__all__ = [
    "PhysicalGraphPrepareResult",
    "_stage3_enrich_entities",
    "_stage4_validate_entities",
    "_stage6_generate_features",
    "_stage7_split_and_build_graphs",
    "prepare_physical_graph",
    "process_data",
]
