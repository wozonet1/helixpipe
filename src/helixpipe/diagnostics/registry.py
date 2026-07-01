from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from helixpipe.typing import DiagnosticStage

from .context import DiagnosticContext
from .metrics import (
    base_relation_distribution,
    basic_counts,
    node_type_distribution,
    relation_record_connectivity,
    relation_record_degree_summary,
    relation_record_score_summary,
    source_dataset_distribution,
)
from .report import DiagnosticReport, MetricResult

DiagnosticMetric = Callable[[DiagnosticContext], MetricResult]


@dataclass(frozen=True)
class MetricSpec:
    name: str
    stage: DiagnosticStage
    fn: DiagnosticMetric
    enabled_by_default: bool = True


class MetricRegistry:
    def __init__(self) -> None:
        self._metrics: dict[str, MetricSpec] = {}

    def register(self, spec: MetricSpec) -> None:
        if spec.name in self._metrics:
            raise ValueError(f"Diagnostic metric already registered: {spec.name}")
        self._metrics[spec.name] = spec

    def get_enabled(
        self, stage: DiagnosticStage, names: Optional[list[str]] = None
    ) -> list[MetricSpec]:
        if names is not None:
            missing = [name for name in names if name not in self._metrics]
            if missing:
                raise KeyError(f"Unknown diagnostic metrics: {missing}")
            specs = [self._metrics[name] for name in names]
        else:
            specs = [spec for spec in self._metrics.values() if spec.enabled_by_default]
        return [spec for spec in specs if spec.stage == stage]


def _build_default_registry() -> MetricRegistry:
    registry = MetricRegistry()
    for metric in [
        basic_counts,
        node_type_distribution,
        base_relation_distribution,
        source_dataset_distribution,
        relation_record_degree_summary,
        relation_record_score_summary,
        relation_record_connectivity,
    ]:
        registry.register(
            MetricSpec(
                name=metric.__name__,
                stage="physical_graph",
                fn=metric,
            )
        )
    return registry


DEFAULT_REGISTRY = _build_default_registry()


def run_diagnostics(
    ctx: DiagnosticContext,
    metric_names: Optional[list[str]] = None,
    registry: MetricRegistry = DEFAULT_REGISTRY,
    title: str = "HelixPipe Diagnostic Report",
) -> DiagnosticReport:
    specs = registry.get_enabled(ctx.stage, names=metric_names)
    results = [spec.fn(ctx) for spec in specs]
    return DiagnosticReport(
        title=title,
        stage=ctx.stage,
        results=results,
        metadata=dict(ctx.metadata),
    )
