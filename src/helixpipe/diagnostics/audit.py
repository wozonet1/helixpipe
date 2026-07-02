from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional, cast

import pandas as pd

AuditSeverity = Literal["info", "warning", "error"]


def _merge_counts(count_maps: list[dict[str, int]]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for count_map in count_maps:
        for key, value in count_map.items():
            merged[key] = merged.get(key, 0) + int(value)
    return merged


def _merge_nested_counts(
    count_maps: list[dict[str, dict[str, int]]],
) -> dict[str, dict[str, int]]:
    merged: dict[str, dict[str, int]] = {}
    for count_map in count_maps:
        for group_name, group_counts in count_map.items():
            target = merged.setdefault(group_name, {})
            for group_value, count in group_counts.items():
                target[group_value] = target.get(group_value, 0) + int(count)
    return merged


def _merge_dropped_group_counts(
    count_maps: list[dict[str, dict[str, dict[str, int]]]],
) -> dict[str, dict[str, dict[str, int]]]:
    merged: dict[str, dict[str, dict[str, int]]] = {}
    for count_map in count_maps:
        for group_name, group_values in count_map.items():
            target_values = merged.setdefault(group_name, {})
            for group_value, reason_counts in group_values.items():
                target_reasons = target_values.setdefault(group_value, {})
                for reason_code, count in reason_counts.items():
                    target_reasons[reason_code] = target_reasons.get(
                        reason_code, 0
                    ) + int(count)
    return merged


def _sample_audit_records(
    dataframe: Optional[pd.DataFrame], *, max_samples: int = 20
) -> list[dict[str, Any]]:
    """Return a small JSON-friendly sample of records for audit payloads."""

    if dataframe is None or dataframe.empty or max_samples <= 0:
        return []
    records = dataframe.head(max_samples).to_dict(orient="records")
    return [
        {str(key): value for key, value in record.items()}
        for record in cast(list[dict[Any, Any]], records)
    ]


@dataclass(frozen=True)
class DropReasonSpec:
    """Stable metadata for a machine-readable drop reason code."""

    code: str
    label: str
    description: str = ""
    severity: AuditSeverity = "info"
    owner: str = "core"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DropEvent:
    """Aggregated dropped-record event for reporting and JSON output."""

    data_layer: str
    pipeline_step: str
    component: str
    reason_code: str
    count: int
    message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditWarning:
    """Step-level warning for orchestration or contract boundary issues."""

    code: str
    message: str = ""
    owner: str = "step"
    count: int = 0
    affected_record_samples: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_affected_records(
        cls,
        *,
        code: str,
        affected_records: Optional[pd.DataFrame],
        message: str = "",
        owner: str = "step",
        count: Optional[int] = None,
        max_samples: int = 20,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "AuditWarning":
        resolved_count = (
            count
            if count is not None
            else len(affected_records)
            if affected_records is not None
            else 0
        )
        return cls(
            code=code,
            message=message,
            owner=owner,
            count=resolved_count,
            affected_record_samples=_sample_audit_records(
                affected_records, max_samples=max_samples
            ),
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AuditComponentSummary:
    """Audit summary for one responsibility source inside a pipeline step."""

    data_layer: str
    pipeline_step: str
    component: str
    input_count: int
    output_count: int
    dropped_count: int
    drop_reason_counts: dict[str, int] = field(default_factory=dict)
    drop_events: list[DropEvent] = field(default_factory=list)
    output_group_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    dropped_group_counts: dict[str, dict[str, dict[str, int]]] = field(
        default_factory=dict
    )
    sample_records: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["drop_events"] = [event.to_dict() for event in self.drop_events]
        return payload


@dataclass
class AuditStepSummary:
    """Audit summary for one user-visible pipeline action."""

    data_layer: str
    pipeline_step: str
    input_count: int
    output_count: int
    dropped_count: int
    drop_reason_counts: dict[str, int] = field(default_factory=dict)
    drop_events: list[DropEvent] = field(default_factory=list)
    output_group_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    dropped_group_counts: dict[str, dict[str, dict[str, int]]] = field(
        default_factory=dict
    )
    sample_records: list[dict[str, Any]] = field(default_factory=list)
    component_summaries: list[AuditComponentSummary] = field(default_factory=list)
    warnings: list[AuditWarning] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_components(
        cls,
        *,
        data_layer: str,
        pipeline_step: str,
        component_summaries: list[AuditComponentSummary],
        input_count: Optional[int] = None,
        output_count: Optional[int] = None,
        dropped_count: Optional[int] = None,
        warnings: Optional[list[AuditWarning]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> "AuditStepSummary":
        """Build a step summary from component summaries.

        Explicit counts can override simple summation for tightly coupled or
        sequential components where summing component input/output would mislead.
        """

        return cls(
            data_layer=data_layer,
            pipeline_step=pipeline_step,
            input_count=(
                input_count
                if input_count is not None
                else sum(summary.input_count for summary in component_summaries)
            ),
            output_count=(
                output_count
                if output_count is not None
                else sum(summary.output_count for summary in component_summaries)
            ),
            dropped_count=(
                dropped_count
                if dropped_count is not None
                else sum(summary.dropped_count for summary in component_summaries)
            ),
            drop_reason_counts=_merge_counts(
                [summary.drop_reason_counts for summary in component_summaries]
            ),
            drop_events=[
                event
                for summary in component_summaries
                for event in summary.drop_events
            ],
            output_group_counts=_merge_nested_counts(
                [summary.output_group_counts for summary in component_summaries]
            ),
            dropped_group_counts=_merge_dropped_group_counts(
                [summary.dropped_group_counts for summary in component_summaries]
            ),
            sample_records=[
                record
                for summary in component_summaries
                for record in summary.sample_records
            ],
            component_summaries=component_summaries,
            warnings=warnings or [],
            metadata=metadata or {},
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["drop_events"] = [event.to_dict() for event in self.drop_events]
        payload["component_summaries"] = [
            summary.to_dict() for summary in self.component_summaries
        ]
        payload["warnings"] = [warning.to_dict() for warning in self.warnings]
        return payload


@dataclass
class AuditTrail:
    """Container for audit summaries from one pipeline run."""

    steps: list[AuditStepSummary] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_step(self, summary: AuditStepSummary) -> None:
        self.steps.append(summary)

    def steps_for(
        self,
        *,
        data_layer: Optional[str] = None,
        pipeline_step: Optional[str] = None,
    ) -> list[AuditStepSummary]:
        return [
            step
            for step in self.steps
            if (data_layer is None or step.data_layer == data_layer)
            and (pipeline_step is None or step.pipeline_step == pipeline_step)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "steps": [summary.to_dict() for summary in self.steps],
        }


def ensure_audit_trail(
    audit_trail: Optional[AuditTrail] = None,
    *,
    metadata: Optional[dict[str, Any]] = None,
) -> AuditTrail:
    """Return the caller-owned audit trail, or create one for standalone runs."""

    if audit_trail is not None:
        return audit_trail
    return AuditTrail(metadata=metadata or {})


@dataclass(frozen=True)
class AuditPipelineContext:
    """Typed audit coordinate for a data layer."""

    data_layer: str

    def for_step(self, pipeline_step: str) -> "AuditStepContext":
        return AuditStepContext(
            data_layer=self.data_layer,
            pipeline_step=pipeline_step,
        )


@dataclass(frozen=True)
class AuditStepContext:
    """Typed audit coordinate for one pipeline step."""

    data_layer: str
    pipeline_step: str

    def for_component(self, component: str) -> "AuditComponentContext":
        return AuditComponentContext(
            data_layer=self.data_layer,
            pipeline_step=self.pipeline_step,
            component=component,
        )

    def from_components(
        self,
        *,
        component_summaries: list[AuditComponentSummary],
        input_count: Optional[int] = None,
        output_count: Optional[int] = None,
        dropped_count: Optional[int] = None,
        warnings: Optional[list[AuditWarning]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AuditStepSummary:
        return AuditStepSummary.from_components(
            data_layer=self.data_layer,
            pipeline_step=self.pipeline_step,
            component_summaries=component_summaries,
            input_count=input_count,
            output_count=output_count,
            dropped_count=dropped_count,
            warnings=warnings,
            metadata=metadata,
        )


@dataclass(frozen=True)
class AuditComponentContext:
    """Typed audit coordinate for one responsibility source."""

    data_layer: str
    pipeline_step: str
    component: str

    def collect_filter_result(
        self,
        *,
        input_df: Optional[pd.DataFrame] = None,
        output_df: Optional[pd.DataFrame] = None,
        rejected_df: Optional[pd.DataFrame] = None,
        input_count: Optional[int] = None,
        output_count: Optional[int] = None,
        drop_reason_col: str = "drop_reason",
        group_by: Optional[list[str]] = None,
        max_samples: int = 20,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AuditComponentSummary:
        summary = AuditCollector.collect_filter_result(
            data_layer=self.data_layer,
            pipeline_step=self.pipeline_step,
            component=self.component,
            input_df=input_df,
            output_df=output_df,
            rejected_df=rejected_df,
            input_count=input_count,
            output_count=output_count,
            drop_reason_col=drop_reason_col,
            group_by=group_by,
            max_samples=max_samples,
            metadata=metadata,
        )
        return summary.component_summaries[0]


class AuditCollector:
    """Small helpers for turning kept/rejected tables into audit summaries."""

    UNKNOWN_REASON = "unknown"

    @classmethod
    def collect_filter_result(
        cls,
        *,
        data_layer: str,
        pipeline_step: str,
        component: str,
        input_df: Optional[pd.DataFrame] = None,
        output_df: Optional[pd.DataFrame] = None,
        rejected_df: Optional[pd.DataFrame] = None,
        input_count: Optional[int] = None,
        output_count: Optional[int] = None,
        drop_reason_col: str = "drop_reason",
        group_by: Optional[list[str]] = None,
        max_samples: int = 20,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AuditStepSummary:
        """Collect a one-component filter/drop audit step."""

        resolved_input_count = cls._resolve_count(input_count, input_df)
        resolved_output_count = cls._resolve_count(output_count, output_df)
        rejected_count = len(rejected_df) if rejected_df is not None else 0

        if resolved_input_count is None:
            if resolved_output_count is not None:
                resolved_input_count = resolved_output_count + rejected_count
            else:
                resolved_input_count = rejected_count

        if resolved_output_count is None:
            resolved_output_count = max(resolved_input_count - rejected_count, 0)

        dropped_count = (
            rejected_count
            if rejected_df is not None
            else max(resolved_input_count - resolved_output_count, 0)
        )
        groups = group_by or []
        drop_reason_counts = cls._drop_reason_counts(
            rejected_df, drop_reason_col=drop_reason_col
        )

        component_summary = AuditComponentSummary(
            data_layer=data_layer,
            pipeline_step=pipeline_step,
            component=component,
            input_count=resolved_input_count,
            output_count=resolved_output_count,
            dropped_count=dropped_count,
            drop_reason_counts=drop_reason_counts,
            drop_events=cls._drop_events(
                data_layer=data_layer,
                pipeline_step=pipeline_step,
                component=component,
                drop_reason_counts=drop_reason_counts,
            ),
            output_group_counts=cls._output_group_counts(output_df, groups),
            dropped_group_counts=cls._dropped_group_counts(
                rejected_df, group_by=groups, drop_reason_col=drop_reason_col
            ),
            sample_records=cls._sample_records(rejected_df, max_samples=max_samples),
            metadata=metadata or {},
        )
        return AuditStepSummary.from_components(
            data_layer=data_layer,
            pipeline_step=pipeline_step,
            component_summaries=[component_summary],
            input_count=resolved_input_count,
            output_count=resolved_output_count,
            dropped_count=dropped_count,
        )

    @staticmethod
    def _resolve_count(
        explicit_count: Optional[int], dataframe: Optional[pd.DataFrame]
    ) -> Optional[int]:
        if explicit_count is not None:
            return explicit_count
        if dataframe is not None:
            return len(dataframe)
        return None

    @classmethod
    def _drop_reason_counts(
        cls, rejected_df: Optional[pd.DataFrame], *, drop_reason_col: str
    ) -> dict[str, int]:
        if rejected_df is None or rejected_df.empty:
            return {}
        if drop_reason_col not in rejected_df.columns:
            return {cls.UNKNOWN_REASON: len(rejected_df)}
        reasons = cls._normalized_string_series(
            rejected_df[drop_reason_col], unknown_value=cls.UNKNOWN_REASON
        )
        return {
            str(reason): int(count) for reason, count in reasons.value_counts().items()
        }

    @staticmethod
    def _drop_events(
        *,
        data_layer: str,
        pipeline_step: str,
        component: str,
        drop_reason_counts: dict[str, int],
    ) -> list[DropEvent]:
        return [
            DropEvent(
                data_layer=data_layer,
                pipeline_step=pipeline_step,
                component=component,
                reason_code=reason_code,
                count=count,
            )
            for reason_code, count in sorted(drop_reason_counts.items())
        ]

    @staticmethod
    def _output_group_counts(
        output_df: Optional[pd.DataFrame], group_by: list[str]
    ) -> dict[str, dict[str, int]]:
        if output_df is None or output_df.empty:
            return {}

        counts: dict[str, dict[str, int]] = {}
        for group_col in group_by:
            if group_col not in output_df.columns:
                continue
            values = AuditCollector._normalized_string_series(output_df[group_col])
            counts[group_col] = {
                str(group_value): int(count)
                for group_value, count in values.value_counts().items()
            }
        return counts

    @classmethod
    def _dropped_group_counts(
        cls,
        rejected_df: Optional[pd.DataFrame],
        *,
        group_by: list[str],
        drop_reason_col: str,
    ) -> dict[str, dict[str, dict[str, int]]]:
        if rejected_df is None or rejected_df.empty:
            return {}

        reason_series = (
            rejected_df[drop_reason_col]
            if drop_reason_col in rejected_df.columns
            else pd.Series(
                [cls.UNKNOWN_REASON] * len(rejected_df), index=rejected_df.index
            )
        )
        reason_series = cls._normalized_string_series(
            reason_series, unknown_value=cls.UNKNOWN_REASON
        )

        result: dict[str, dict[str, dict[str, int]]] = {}
        for group_col in group_by:
            if group_col not in rejected_df.columns:
                continue
            group_series = cls._normalized_string_series(rejected_df[group_col])

            group_counts: dict[str, dict[str, int]] = {}
            for group_value, reason_code in zip(
                group_series.tolist(), reason_series.tolist()
            ):
                reason_counts = group_counts.setdefault(group_value, {})
                reason_counts[reason_code] = reason_counts.get(reason_code, 0) + 1
            result[group_col] = group_counts
        return result

    @staticmethod
    def _normalized_string_series(
        series: pd.Series, *, unknown_value: str = "unknown"
    ) -> pd.Series:
        values = series.astype(object).where(series.notna(), unknown_value).astype(str)
        return values.replace("", unknown_value)

    @staticmethod
    def _sample_records(
        rejected_df: Optional[pd.DataFrame], *, max_samples: int
    ) -> list[dict[str, Any]]:
        return _sample_audit_records(rejected_df, max_samples=max_samples)
