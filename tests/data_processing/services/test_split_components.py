from types import SimpleNamespace

from helixpipe.data_processing.services.evaluable_label_splitter import (
    EvaluableLabelSplitter,
)
from helixpipe.data_processing.services.task_record_partitioner import (
    TaskRecordPartitioner,
)
from helixpipe.diagnostics import AuditComponentSummary, AuditPipelineContext

_SPLIT_STEP_CONTEXT = AuditPipelineContext(data_layer="task_graph").for_step(
    "split_records"
)


def _component_summary(component: str) -> AuditComponentSummary:
    return AuditComponentSummary(
        data_layer="task_graph",
        pipeline_step="split_records",
        component=component,
        input_count=0,
        output_count=0,
        dropped_count=0,
    )


def test_task_record_partitioner_owns_default_evaluation_scope(monkeypatch):
    captured = {}
    config = SimpleNamespace(
        training=SimpleNamespace(
            coldstart=SimpleNamespace(mode="cold", evaluation_scope=None)
        ),
        data_structure=SimpleNamespace(primary_dataset="db1"),
    )

    class FakeStore:
        dataframe = None

        def query(self, selector, id_mapper):
            captured["selector"] = selector
            captured["id_mapper"] = id_mapper
            return SimpleNamespace(dataframe=None, name="evaluable")

        def difference(self, other):
            captured["background_input"] = other
            return SimpleNamespace(dataframe=None, name="background")

    monkeypatch.setattr(
        TaskRecordPartitioner,
        "_build_component_summary",
        lambda self, **kwargs: _component_summary("TaskRecordPartitioner"),
    )

    result = TaskRecordPartitioner(
        config=config,
        store=FakeStore(),
        id_mapper=object(),
        audit_context=_SPLIT_STEP_CONTEXT.for_component("TaskRecordPartitioner"),
    ).partition()

    assert result.evaluable_store.name == "evaluable"
    assert result.background_store.name == "background"
    assert captured["selector"] is config.training.coldstart.evaluation_scope
    assert captured["selector"].source_selector.node_categories == ["molecule"]
    assert captured["selector"].source_selector.from_sources == ["db1"]
    assert captured["selector"].target_selector.node_categories == ["protein"]
    assert captured["selector"].target_selector.from_sources == ["db1"]


def test_evaluable_label_splitter_owns_default_pool_scope():
    captured = {}
    pool_scope = SimpleNamespace(
        node_types=[],
        node_categories=[],
        from_sources=[],
    )
    config = SimpleNamespace(
        training=SimpleNamespace(
            k_folds=1,
            coldstart=SimpleNamespace(
                mode="cold",
                pool_scope=pool_scope,
            ),
        )
    )

    class FakeExecutor:
        def select_entities(self, selector):
            captured["selector"] = selector
            return set()

    EvaluableLabelSplitter(
        config=config,
        evaluable_store=SimpleNamespace(dataframe=None),
        id_mapper=object(),
        executor=FakeExecutor(),
        seed=42,
        audit_context=_SPLIT_STEP_CONTEXT.for_component("EvaluableLabelSplitter"),
    )

    assert pool_scope.node_categories == ["molecule"]
    assert captured["selector"] is pool_scope
