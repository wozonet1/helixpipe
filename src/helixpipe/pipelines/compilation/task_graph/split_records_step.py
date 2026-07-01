from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Optional

from helixpipe.data_processing import (
    IDMapper,
    InteractionStore,
    SelectorExecutor,
)
from helixpipe.data_processing.services.background_leakage_filter import (
    BackgroundLeakageFilter,
    BackgroundLeakageFilterResult,
)
from helixpipe.data_processing.services.evaluable_label_splitter import (
    EvaluableLabelSplitResult,
    EvaluableLabelSplitter,
)
from helixpipe.data_processing.services.task_record_partitioner import (
    TaskRecordPartitioner,
    TaskRecordPartitionResult,
)
from helixpipe.diagnostics import (
    AuditComponentSummary,
    AuditPipelineContext,
    AuditStepContext,
    AuditStepSummary,
)
from helixpipe.typing import (
    AppConfig,
    LogicID,
)


@dataclass(frozen=True)
class FoldContext:
    fold_idx: int
    fold_count: int

    @property
    def view_id(self) -> str:
        return f"fold_{self.fold_idx}"


@dataclass(frozen=True)
class SplitRecordsData:
    train_graph_store: InteractionStore
    train_labels_store: InteractionStore
    test_store: InteractionStore
    cold_start_entity_ids_logic: set[LogicID]


@dataclass(frozen=True)
class SplitRecordsStepResult:
    data: SplitRecordsData
    audit_summary: AuditStepSummary


class SplitRecordsStep:
    """Stateful task-graph split step.

    The task graph pipeline owns FoldContext creation. This step owns the
    split component lifecycle and turns component outputs into a standard
    step result.
    """

    def __init__(
        self,
        *,
        config: AppConfig,
        store: InteractionStore,
        id_mapper: IDMapper,
        executor: SelectorExecutor,
        seed: int,
        audit_context: Optional[AuditStepContext] = None,
    ) -> None:
        self._config = config
        self._id_mapper = id_mapper
        self._seed = seed
        self._audit_context = audit_context or AuditPipelineContext(
            data_layer="task_graph"
        ).for_step("split_records")
        self._partition_result = TaskRecordPartitioner(
            config=config,
            store=store,
            id_mapper=id_mapper,
            audit_context=self._audit_context.for_component("TaskRecordPartitioner"),
        ).partition()
        self._evaluable_splitter = EvaluableLabelSplitter(
            config=config,
            evaluable_store=self._partition_result.evaluable_store,
            id_mapper=id_mapper,
            executor=executor,
            seed=seed,
            audit_context=self._audit_context.for_component("EvaluableLabelSplitter"),
        )
        self._fold_iter: Iterator[EvaluableLabelSplitResult] = iter(
            self._evaluable_splitter
        )
        self._background_filter = BackgroundLeakageFilter(
            config=config,
            background_store=self._partition_result.background_store,
            seed=seed,
            audit_context=self._audit_context.for_component("BackgroundLeakageFilter"),
        )
        self._next_fold_idx = 1

    def run(self, fold_context: FoldContext) -> SplitRecordsStepResult:
        if fold_context.fold_idx != self._next_fold_idx:
            raise RuntimeError(
                "SplitRecordsStep received fold_context out of order: "
                f"expected fold_idx={self._next_fold_idx}, "
                f"got fold_idx={fold_context.fold_idx}."
            )

        evaluable_result = next(self._fold_iter)
        background_result = self._background_filter.filter(
            cold_start_entity_ids_auth=evaluable_result.cold_start_entity_ids_auth
        )
        self._next_fold_idx += 1
        return build_split_records_step_result(
            fold_context=fold_context,
            partition_result=self._partition_result,
            evaluable_result=evaluable_result,
            background_result=background_result,
            id_mapper=self._id_mapper,
            config=self._config,
            audit_context=self._audit_context,
            split_protocol=self._config.training.coldstart.mode,
            random_seed=self._seed,
        )


def build_split_records_step_result(
    *,
    fold_context: FoldContext,
    partition_result: TaskRecordPartitionResult,
    evaluable_result: EvaluableLabelSplitResult,
    background_result: BackgroundLeakageFilterResult,
    id_mapper: IDMapper,
    config: AppConfig,
    split_protocol: str,
    audit_context: Optional[AuditStepContext] = None,
    random_seed: Optional[int] = None,
) -> SplitRecordsStepResult:
    """Build the split step result for one fold-scoped split output."""

    train_graph_stores = [evaluable_result.train_labels_store]
    if len(background_result.train_graph_background_store) > 0:
        train_graph_stores.append(background_result.train_graph_background_store)
    train_graph_store = InteractionStore.concat(train_graph_stores, config)
    cold_start_entity_ids_logic = {
        id_mapper.auth_id_to_logic_id_map[auth_id]
        for auth_id in evaluable_result.cold_start_entity_ids_auth
        if auth_id in id_mapper.auth_id_to_logic_id_map
    }

    return SplitRecordsStepResult(
        data=SplitRecordsData(
            train_graph_store=train_graph_store,
            train_labels_store=evaluable_result.train_labels_store,
            test_store=evaluable_result.test_store,
            cold_start_entity_ids_logic=cold_start_entity_ids_logic,
        ),
        audit_summary=build_split_records_audit_summary(
            component_summaries=[
                partition_result.component_summary,
                evaluable_result.component_summary,
                background_result.component_summary,
            ],
            fold_context=fold_context,
            audit_context=audit_context,
            input_count=partition_result.component_summary.input_count,
            output_count=(
                len(evaluable_result.train_labels_store)
                + len(evaluable_result.test_store)
                + len(background_result.train_graph_background_store)
            ),
            dropped_count=background_result.component_summary.dropped_count,
            split_protocol=split_protocol,
            random_seed=random_seed,
        ),
    )


def build_split_records_audit_summary(
    *,
    component_summaries: list[AuditComponentSummary],
    fold_context: FoldContext,
    split_protocol: str,
    audit_context: Optional[AuditStepContext] = None,
    input_count: Optional[int] = None,
    output_count: Optional[int] = None,
    dropped_count: Optional[int] = None,
    random_seed: Optional[int] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> AuditStepSummary:
    """Build the fold-scoped audit summary for task graph splitting.

    Top-level counts are a step overview projection. Component summaries keep
    the internal flow counts, which may include sequential intermediate views.
    """

    summary_metadata = {
        "view_kind": "fold",
        "view_id": fold_context.view_id,
        "fold_idx": fold_context.fold_idx,
        "fold_count": fold_context.fold_count,
        "split_protocol": split_protocol,
    }
    if random_seed is not None:
        summary_metadata["random_seed"] = random_seed
    if metadata:
        summary_metadata.update(metadata)

    context = audit_context or AuditPipelineContext(data_layer="task_graph").for_step(
        "split_records"
    )
    return context.from_components(
        component_summaries=component_summaries,
        input_count=input_count,
        output_count=output_count,
        dropped_count=dropped_count,
        metadata=summary_metadata,
    )
