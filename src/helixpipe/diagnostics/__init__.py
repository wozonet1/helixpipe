"""Diagnostics core APIs."""

from helixpipe.domain import EntitySelector, RelationSelector, SubjectSelector
from helixpipe.typing import DiagnosticStage

from .audit import (
    AuditComponentContext,
    AuditEvent,
    AuditFact,
    AuditLedger,
    AuditPipelineContext,
    AuditStepContext,
    AuditWarning,
)
from .context import DiagnosticContext
from .registry import DEFAULT_REGISTRY, run_diagnostics
from .renderers import render_report_json, render_report_markdown
from .report import DiagnosticPlot, DiagnosticReport, MetricResult

__all__ = [
    "AuditComponentContext",
    "AuditEvent",
    "AuditFact",
    "AuditLedger",
    "AuditPipelineContext",
    "AuditStepContext",
    "AuditWarning",
    "DEFAULT_REGISTRY",
    "DiagnosticContext",
    "DiagnosticPlot",
    "DiagnosticReport",
    "DiagnosticStage",
    "EntitySelector",
    "MetricResult",
    "RelationSelector",
    "SubjectSelector",
    "render_report_json",
    "render_report_markdown",
    "run_diagnostics",
]
