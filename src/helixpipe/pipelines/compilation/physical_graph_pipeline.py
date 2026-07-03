"""Compatibility re-export for the physical graph pipeline."""

from .physical_graph.pipeline import (
    PhysicalGraphPrepareResult,
    _stage3_enrich_entities,
    _stage4_validate_entities,
    prepare_physical_graph,
    run_validate_entities_step,
)

__all__ = [
    "PhysicalGraphPrepareResult",
    "_stage3_enrich_entities",
    "_stage4_validate_entities",
    "prepare_physical_graph",
    "run_validate_entities_step",
]
