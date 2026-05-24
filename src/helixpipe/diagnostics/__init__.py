"""Diagnostics core APIs."""

from helixpipe.typing import DiagnosticStage

from .context import DiagnosticContext
from .registry import DEFAULT_REGISTRY, run_diagnostics
from .renderers import render_report_json, render_report_markdown
from .report import DiagnosticPlot, DiagnosticReport, MetricResult

__all__ = [
    "DEFAULT_REGISTRY",
    "DiagnosticContext",
    "DiagnosticPlot",
    "DiagnosticReport",
    "DiagnosticStage",
    "MetricResult",
    "render_report_json",
    "render_report_markdown",
    "run_diagnostics",
]
