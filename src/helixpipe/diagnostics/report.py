from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from helixpipe.typing import DiagnosticStage

Severity = Literal["info", "warning", "error"]


@dataclass
class MetricResult:
    """Structured output from a single diagnostic metric."""

    name: str
    stage: DiagnosticStage
    summary: dict[str, Any] = field(default_factory=dict)
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    severity: Severity = "info"


@dataclass
class DiagnosticReport:
    """Collection of metric results for one diagnostic stage."""

    title: str
    stage: DiagnosticStage
    results: list[MetricResult]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def warnings(self) -> list[str]:
        warnings: list[str] = []
        for result in self.results:
            warnings.extend(result.warnings)
        return warnings

    @property
    def has_errors(self) -> bool:
        return any(result.severity == "error" for result in self.results)
