"""Diagnostics core APIs."""

from helixpipe.typing import DiagnosticStage

from .audit import (
    AuditCollector,
    AuditComponentContext,
    AuditComponentSummary,
    AuditPipelineContext,
    AuditStepContext,
    AuditStepSummary,
    AuditTrail,
    AuditWarning,
    DropEvent,
    DropReasonSpec,
    ensure_audit_trail,
)
from .context import DiagnosticContext
from .registry import DEFAULT_REGISTRY, run_diagnostics
from .renderers import render_report_json, render_report_markdown
from .report import DiagnosticPlot, DiagnosticReport, MetricResult

__all__ = [
    "AuditCollector",
    "AuditComponentContext",
    "AuditComponentSummary",
    "AuditPipelineContext",
    "AuditStepContext",
    "AuditStepSummary",
    "AuditTrail",
    "AuditWarning",
    "DEFAULT_REGISTRY",
    "DiagnosticContext",
    "DiagnosticPlot",
    "DiagnosticReport",
    "DiagnosticStage",
    "DropEvent",
    "DropReasonSpec",
    "MetricResult",
    "ensure_audit_trail",
    "render_report_json",
    "render_report_markdown",
    "run_diagnostics",
]
