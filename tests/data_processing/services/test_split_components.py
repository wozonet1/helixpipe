from types import SimpleNamespace

import pandas as pd

from helixpipe.data_processing.services.components.task_graph_split import (
    EvaluableLabelSplitter,
    TaskRecordPartitioner,
)
from helixpipe.diagnostics import AuditPipelineContext

_SPLIT_STEP_CONTEXT = AuditPipelineContext(data_layer="task_graph").for_step(
    "split_records"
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


def _warm_splitter_for_strategy_test(targets, *, k_folds=2):
    splitter = EvaluableLabelSplitter.__new__(EvaluableLabelSplitter)
    splitter.num_folds = k_folds
    splitter.is_cold_start = False
    splitter._items_to_split = pd.DataFrame({"target": targets})
    splitter.evaluable_store = SimpleNamespace(
        _schema=SimpleNamespace(target_id="target")
    )
    splitter.seed = 42
    splitter._iterator = None
    splitter._resolved_split_contract = {
        "split_unit": "evaluable_relation",
        "assignment": "unresolved",
        "shuffle": True,
        "stratification": "none",
        "fallback": "none",
        "fallback_applied": False,
    }
    return splitter


def test_cv1_records_target_stratified_k_fold_when_feasible():
    splitter = _warm_splitter_for_strategy_test(["p1", "p1", "p2", "p2"])

    splitter._prepare_iterator()

    assert splitter.resolved_split_contract == {
        "split_unit": "evaluable_relation",
        "assignment": "k_fold",
        "shuffle": True,
        "stratification": "target_entity",
        "fallback": "none",
        "fallback_applied": False,
    }


def test_cv1_records_unstratified_fallback_when_target_counts_are_small():
    splitter = _warm_splitter_for_strategy_test(["p1", "p2", "p3", "p4"])

    splitter._prepare_iterator()

    assert splitter.resolved_split_contract["assignment"] == "k_fold"
    assert splitter.resolved_split_contract["stratification"] == "none"
    assert splitter.resolved_split_contract["fallback"] == "unstratified_k_fold"
    assert splitter.resolved_split_contract["fallback_applied"] is True
