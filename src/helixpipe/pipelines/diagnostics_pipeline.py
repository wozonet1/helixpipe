"""Compatibility re-export for diagnostics orchestration."""

from .diagnostics.diagnostics_pipeline import (
    run_physical_graph_diagnostics,
    should_run_diagnostics,
)

__all__ = [
    "run_physical_graph_diagnostics",
    "should_run_diagnostics",
]
