from types import SimpleNamespace

import pytest

from helixpipe.data_processing.services.components.task_graph_split import (
    BackgroundLeakageFilterResult,
    EvaluableLabelSplitResult,
    TaskRecordPartitionResult,
)
from helixpipe.pipelines.compilation.task_graph import split_records_step
from helixpipe.pipelines.compilation.task_graph.split_records_step import (
    FoldContext,
    SplitRecordsData,
    SplitRecordsStep,
    build_split_records_metadata,
    build_split_records_step_result,
)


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
    )


def _background_result() -> BackgroundLeakageFilterResult:
    return BackgroundLeakageFilterResult(
        train_graph_background_store=_FakeStore(size=2),
        dropped_count=1,
    )


def _partition_result() -> TaskRecordPartitionResult:
    return TaskRecordPartitionResult(
        evaluable_store=_FakeStore(size=2),
        background_store=_FakeStore(size=3),
    )


def _fold_data() -> SplitRecordsData:
    return SplitRecordsData(
        train_graph_store=_FakeStore(),
        train_labels_store=_FakeStore(),
        test_store=_FakeStore(),
        cold_start_entity_ids_logic=set(),
    )


def test_build_split_records_metadata_records_fold_view_metadata():
    metadata = build_split_records_metadata(
        fold_context=FoldContext(fold_idx=1, fold_count=5),
        input_count=5,
        output_count=4,
        dropped_count=1,
        split_protocol="cold",
        split_contract={
            "split_unit": "entity",
            "assignment": "k_fold",
        },
    )

    assert metadata == {
        "view_kind": "fold",
        "view_id": "fold_1",
        "fold_idx": 1,
        "fold_count": 5,
        "split_protocol": "cold",
        "resolved_split_contract": {
            "split_unit": "entity",
            "assignment": "k_fold",
        },
        "input_count": 5,
        "output_count": 4,
        "dropped_count": 1,
    }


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
    assert result.metadata["view_id"] == "fold_1"
    assert result.metadata["fold_count"] == 5
    assert result.metadata["input_count"] == 5
    assert result.metadata["output_count"] == 4
    assert result.metadata["dropped_count"] == 1


def test_split_records_step_runs_stateful_components_with_order_guard(monkeypatch):
    source_dataset_col = "source_dataset"
    relation_type_col = "rel_type"
    config = SimpleNamespace(
        training=SimpleNamespace(
            protocol_id="cv2",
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

        @property
        def resolved_split_contract(self):
            return {
                "split_unit": "entity",
                "assignment": "k_fold",
            }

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
    assert result.metadata["view_id"] == "fold_1"
    assert result.metadata["input_count"] == 5
    assert result.metadata["output_count"] == 4
    assert result.metadata["split_protocol"] == "cv2"

    with pytest.raises(RuntimeError, match="out of order"):
        step.run(FoldContext(fold_idx=1, fold_count=1))
