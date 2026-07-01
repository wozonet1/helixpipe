"""Compatibility re-export for the physical graph compilation pipeline."""

from .compilation.physical_graph_pipeline import (
    PhysicalGraphPrepareResult,
    _stage3_enrich_entities,
    _stage4_validate_entities,
    prepare_physical_graph,
)

__all__ = [
    "PhysicalGraphPrepareResult",
    "_stage3_enrich_entities",
    "_stage4_validate_entities",
    "prepare_physical_graph",
]
