from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional, cast

import pandas as pd

from helixpipe.domain import SubjectSelector

AuditSeverity = Literal["info", "warning", "error"]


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


def _normalize_detail_values(values: Any) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        return (values,) if values else ()
    if isinstance(values, (list, tuple, set, frozenset, pd.Index)):
        return tuple(str(value) for value in values if pd.notna(value))
    if pd.isna(values):
        return ()
    return (str(values),)


@dataclass(frozen=True)
class AuditEvent:
    """component 内部对某个 subject 发生事件的结构化描述。"""

    event_type: str
    event_code: str
    condition_code: Optional[str] = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditFact:
    """auditable component 产生的一条 record-level 事实。"""

    context: "AuditComponentContext"
    subject_selector: SubjectSelector
    event: AuditEvent
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "context": asdict(self.context),
            "subject_selector": self.subject_selector.to_dict(),
            "event": self.event.to_dict(),
            "metadata": self.metadata,
        }


@dataclass
class AuditLedger:
    """一次 pipeline run 的 append-only record-level 事实账本。"""

    facts: list[AuditFact] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_fact(self, fact: AuditFact) -> None:
        self.facts.append(fact)

    def extend_facts(self, facts: list[AuditFact] | tuple[AuditFact, ...]) -> None:
        self.facts.extend(facts)

    def facts_for(
        self,
        *,
        data_layer: Optional[str] = None,
        pipeline_step: Optional[str] = None,
        component: Optional[str] = None,
        event_type: Optional[str] = None,
        event_code: Optional[str] = None,
        condition_code: Optional[str] = None,
    ) -> list[AuditFact]:
        return [
            fact
            for fact in self.facts
            if (data_layer is None or fact.context.data_layer == data_layer)
            and (pipeline_step is None or fact.context.pipeline_step == pipeline_step)
            and (component is None or fact.context.component == component)
            and (event_type is None or fact.event.event_type == event_type)
            and (event_code is None or fact.event.event_code == event_code)
            and (condition_code is None or fact.event.condition_code == condition_code)
        ]

    def event_counts(
        self,
        *,
        by: Literal["event_type", "event_code", "condition_code"] = "event_code",
        data_layer: Optional[str] = None,
        pipeline_step: Optional[str] = None,
        component: Optional[str] = None,
        event_type: Optional[str] = None,
        event_code: Optional[str] = None,
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for fact in self.facts_for(
            data_layer=data_layer,
            pipeline_step=pipeline_step,
            component=component,
            event_type=event_type,
            event_code=event_code,
        ):
            value = getattr(fact.event, by) or "unknown"
            counts[str(value)] = counts.get(str(value), 0) + 1
        return counts

    def detail_value_counts(
        self,
        detail_key: str,
        *,
        data_layer: Optional[str] = None,
        pipeline_step: Optional[str] = None,
        component: Optional[str] = None,
        event_type: Optional[str] = None,
        event_code: Optional[str] = None,
    ) -> dict[str, int]:
        counts: dict[str, int] = {}
        for fact in self.facts_for(
            data_layer=data_layer,
            pipeline_step=pipeline_step,
            component=component,
            event_type=event_type,
            event_code=event_code,
        ):
            values = fact.event.detail.get(detail_key)
            for value in _normalize_detail_values(values):
                counts[value] = counts.get(value, 0) + 1
        return counts

    def sample_facts(
        self,
        *,
        max_samples: int = 20,
        data_layer: Optional[str] = None,
        pipeline_step: Optional[str] = None,
        component: Optional[str] = None,
        event_type: Optional[str] = None,
        event_code: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        return [
            fact.to_dict()
            for fact in self.facts_for(
                data_layer=data_layer,
                pipeline_step=pipeline_step,
                component=component,
                event_type=event_type,
                event_code=event_code,
            )[:max_samples]
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "metadata": self.metadata,
            "facts": [fact.to_dict() for fact in self.facts],
        }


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
        facts: list[AuditFact] | tuple[AuditFact, ...],
        metadata: Optional[dict[str, Any]] = None,
    ) -> AuditLedger:
        return AuditLedger(facts=list(facts), metadata=metadata or {})


@dataclass(frozen=True)
class AuditComponentContext:
    """Typed audit coordinate for one responsibility source."""

    data_layer: str
    pipeline_step: str
    component: str

    def make_fact(
        self,
        *,
        subject_selector: SubjectSelector,
        event: AuditEvent,
        metadata: Optional[dict[str, Any]] = None,
    ) -> AuditFact:
        return AuditFact(
            context=self,
            subject_selector=subject_selector,
            event=event,
            metadata=metadata or {},
        )
