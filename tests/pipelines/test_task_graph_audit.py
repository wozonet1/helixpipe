from types import SimpleNamespace

import pytest

from helixpipe.data_processing.services.background_leakage_filter import (
    BackgroundLeakageFilterResult,
)
from helixpipe.data_processing.services.evaluable_label_splitter import (
    EvaluableLabelSplitResult,
)
from helixpipe.data_processing.services.task_record_partitioner import (
    TaskRecordPartitionResult,
)
from helixpipe.diagnostics import AuditComponentSummary
from helixpipe.pipelines.compilation.task_graph import split_records_step
from helixpipe.pipelines.compilation.task_graph.split_records_step import (
    FoldContext,
    SplitRecordsData,
    SplitRecordsStep,
    build_split_records_audit_summary,
    build_split_records_step_result,
)


def _evaluable_component_summary() -> AuditComponentSummary:
    return AuditComponentSummary(
        data_layer="task_graph",
        pipeline_step="split_records",
        component="EvaluableLabelSplitter",
        input_count=2,
        output_count=2,
        dropped_count=0,
        output_group_counts={
            "split": {
                "train_label": 2,
            }
        },
    )


def _partition_component_summary() -> AuditComponentSummary:
    return AuditComponentSummary(
        data_layer="task_graph",
        pipeline_step="split_records",
        component="TaskRecordPartitioner",
        input_count=5,
        output_count=5,
        dropped_count=0,
        output_group_counts={
            "split": {
                "evaluable": 2,
                "background": 3,
            }
        },
    )


def _background_component_summary() -> AuditComponentSummary:
    return AuditComponentSummary(
        data_layer="task_graph",
        pipeline_step="split_records",
        component="BackgroundLeakageFilter",
        input_count=3,
        output_count=2,
        dropped_count=1,
        drop_reason_counts={"leaky_background_edge": 1},
        output_group_counts={
            "split": {
                "train_graph_background": 2,
            }
        },
        dropped_group_counts={
            "split": {"dropped_background": {"leaky_background_edge": 1}}
        },
        metadata={
            "strictness": "strict",
        },
    )


def _component_summaries() -> list[AuditComponentSummary]:
    return [
        _partition_component_summary(),
        _evaluable_component_summary(),
        _background_component_summary(),
    ]


class _FakeStore:
    def __init__(self, size: int = 1) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size


def _evaluable_result() -> EvaluableLabelSplitResult:
    return EvaluableLabelSplitResult(
        train_labels_store=_FakeStore(),
        test_store=_FakeStore(),
        cold_start_entity_ids_auth={"d1"},
        component_summary=_evaluable_component_summary(),
    )


def _background_result() -> BackgroundLeakageFilterResult:
    return BackgroundLeakageFilterResult(
        train_graph_background_store=_FakeStore(size=2),
        component_summary=_background_component_summary(),
    )


def _partition_result() -> TaskRecordPartitionResult:
    return TaskRecordPartitionResult(
        evaluable_store=_FakeStore(),
        background_store=_FakeStore(),
        component_summary=_partition_component_summary(),
    )


def _fold_data() -> SplitRecordsData:
    return SplitRecordsData(
        train_graph_store=_FakeStore(),
        train_labels_store=_FakeStore(),
        test_store=_FakeStore(),
        cold_start_entity_ids_logic=set(),
    )


def test_build_split_records_audit_summary_records_fold_view_metadata():
    summary = build_split_records_audit_summary(
        component_summaries=_component_summaries(),
        fold_context=FoldContext(fold_idx=1, fold_count=5),
        input_count=5,
        output_count=4,
        dropped_count=1,
        split_protocol="cold",
    )

    assert summary.data_layer == "task_graph"
    assert summary.pipeline_step == "split_records"
    assert summary.input_count == 5
    assert summary.output_count == 4
    assert summary.dropped_count == 1
    assert summary.drop_reason_counts == {"leaky_background_edge": 1}
    assert summary.metadata == {
        "view_kind": "fold",
        "view_id": "fold_1",
        "fold_idx": 1,
        "fold_count": 5,
        "split_protocol": "cold",
    }
    assert summary.component_summaries[0].metadata == {}
    assert summary.component_summaries[1].metadata == {}
    assert summary.component_summaries[2].metadata == {
        "strictness": "strict",
    }
    assert summary.output_group_counts["split"] == {
        "evaluable": 2,
        "background": 3,
        "train_label": 2,
        "train_graph_background": 2,
    }
    assert summary.dropped_group_counts["split"] == {
        "dropped_background": {"leaky_background_edge": 1}
    }
    assert len(summary.component_summaries) == 3
    assert [component.component for component in summary.component_summaries] == [
        "TaskRecordPartitioner",
        "EvaluableLabelSplitter",
        "BackgroundLeakageFilter",
    ]


def test_build_split_records_step_result_uses_component_results(monkeypatch):
    train_graph_store = _FakeStore()
    monkeypatch.setattr(
        split_records_step.InteractionStore,
        "concat",
        lambda stores, config: train_graph_store,
    )
    id_mapper = SimpleNamespace(
        auth_id_to_logic_id_map={"d1": 7},
    )

    result = build_split_records_step_result(
        fold_context=FoldContext(fold_idx=1, fold_count=5),
        partition_result=_partition_result(),
        evaluable_result=_evaluable_result(),
        background_result=_background_result(),
        id_mapper=id_mapper,
        config=object(),
        split_protocol="cold",
    )

    assert result.data.train_graph_store is train_graph_store
    assert result.data.cold_start_entity_ids_logic == {7}
    assert result.audit_summary.metadata["view_id"] == "fold_1"
    assert result.audit_summary.metadata["fold_count"] == 5
    assert result.audit_summary.input_count == 5
    assert result.audit_summary.output_count == 4
    assert result.audit_summary.dropped_count == 1
    assert result.audit_summary.component_summaries == _component_summaries()


def test_split_records_step_runs_stateful_components_with_order_guard(monkeypatch):
    source_dataset_col = "source_dataset"
    relation_type_col = "rel_type"
    config = SimpleNamespace(
        training=SimpleNamespace(
            coldstart=SimpleNamespace(
                mode="cold",
                pool_scope=SimpleNamespace(
                    node_types=[],
                    node_categories=[],
                    from_sources=[],
                ),
                evaluation_scope=None,
            ),
        ),
        data_structure=SimpleNamespace(primary_dataset="db1"),
    )
    store = SimpleNamespace(
        _schema=SimpleNamespace(
            source_dataset=source_dataset_col,
            relation_type=relation_type_col,
        )
    )

    train_graph_store = _FakeStore()
    monkeypatch.setattr(
        split_records_step.InteractionStore,
        "concat",
        lambda stores, config: train_graph_store,
    )

    class FakeEvaluableLabelSplitter:
        init_count = 0

        def __init__(self, **kwargs):
            type(self).init_count += 1
            self.kwargs = kwargs

        def __iter__(self):
            yield _evaluable_result()

    class FakeBackgroundLeakageFilter:
        init_count = 0

        def __init__(self, **kwargs):
            type(self).init_count += 1
            self.kwargs = kwargs

        def filter(self, **kwargs):
            return _background_result()

    class FakeTaskRecordPartitioner:
        init_count = 0

        def __init__(self, **kwargs):
            type(self).init_count += 1
            self.kwargs = kwargs

        def partition(self):
            return _partition_result()

    monkeypatch.setattr(
        split_records_step, "TaskRecordPartitioner", FakeTaskRecordPartitioner
    )
    monkeypatch.setattr(
        split_records_step, "EvaluableLabelSplitter", FakeEvaluableLabelSplitter
    )
    monkeypatch.setattr(
        split_records_step, "BackgroundLeakageFilter", FakeBackgroundLeakageFilter
    )

    step = SplitRecordsStep(
        config=config,
        store=store,
        id_mapper=SimpleNamespace(auth_id_to_logic_id_map={"d1": 7}),
        executor=object(),
        seed=42,
    )
    result = step.run(FoldContext(fold_idx=1, fold_count=1))

    assert FakeTaskRecordPartitioner.init_count == 1
    assert FakeEvaluableLabelSplitter.init_count == 1
    assert FakeBackgroundLeakageFilter.init_count == 1
    assert result.data.train_graph_store is train_graph_store
    assert result.audit_summary.metadata["view_id"] == "fold_1"
    assert result.audit_summary.input_count == 5
    assert result.audit_summary.output_count == 4

    with pytest.raises(RuntimeError, match="out of order"):
        step.run(FoldContext(fold_idx=1, fold_count=1))
