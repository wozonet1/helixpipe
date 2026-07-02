from __future__ import annotations

import pandas as pd

from helixpipe.diagnostics import (
    AuditCollector,
    AuditComponentSummary,
    AuditPipelineContext,
    AuditStepSummary,
    AuditTrail,
    AuditWarning,
    DropEvent,
)


def test_collect_filter_result_counts_reasons_groups_and_samples():
    input_df = pd.DataFrame(
        {
            "record_id": [1, 2, 3, 4, 5],
            "source_dataset": ["bindingdb", "bindingdb", "brenda", "brenda", "brenda"],
            "relation_type": ["binds", "binds", "catalyzes", "catalyzes", "binds"],
        }
    )
    output_df = input_df.iloc[:2].copy()
    rejected_df = input_df.iloc[2:].copy()
    rejected_df["drop_reason"] = [
        "unresolved_node",
        "invalid_edge_ontology",
        "unresolved_node",
    ]

    summary = AuditCollector.collect_filter_result(
        data_layer="relation_record",
        pipeline_step="resolve_edges",
        component="EdgeResolver",
        input_df=input_df,
        output_df=output_df,
        rejected_df=rejected_df,
        group_by=["source_dataset", "relation_type"],
        max_samples=2,
    )

    assert summary.input_count == 5
    assert summary.output_count == 2
    assert summary.dropped_count == 3
    assert summary.drop_reason_counts == {
        "unresolved_node": 2,
        "invalid_edge_ontology": 1,
    }
    assert [event.reason_code for event in summary.drop_events] == [
        "invalid_edge_ontology",
        "unresolved_node",
    ]
    assert summary.output_group_counts == {
        "source_dataset": {"bindingdb": 2},
        "relation_type": {"binds": 2},
    }
    assert summary.dropped_group_counts == {
        "source_dataset": {
            "brenda": {
                "invalid_edge_ontology": 1,
                "unresolved_node": 2,
            }
        },
        "relation_type": {
            "binds": {"unresolved_node": 1},
            "catalyzes": {
                "invalid_edge_ontology": 1,
                "unresolved_node": 1,
            },
        },
    }
    assert len(summary.sample_records) == 2
    assert len(summary.component_summaries) == 1
    assert summary.component_summaries[0].component == "EdgeResolver"


def test_collect_filter_result_handles_categorical_group_columns():
    input_df = pd.DataFrame(
        {
            "record_id": [1, 2],
            "source_dataset": pd.Categorical(["bindingdb", None]),
        }
    )

    summary = AuditCollector.collect_filter_result(
        data_layer="task_graph",
        pipeline_step="split_records",
        component="EvaluableLabelSplitter",
        input_df=input_df,
        output_df=input_df,
        group_by=["source_dataset"],
    )

    assert summary.output_group_counts == {
        "source_dataset": {"bindingdb": 1, "unknown": 1}
    }


def test_step_summary_merges_parallel_component_summaries():
    bindingdb = AuditComponentSummary(
        data_layer="relation_record",
        pipeline_step="load_records",
        component="BindingDBProcessor",
        input_count=10,
        output_count=8,
        dropped_count=2,
        drop_reason_counts={"missing_required_field": 2},
        drop_events=[
            DropEvent(
                data_layer="relation_record",
                pipeline_step="load_records",
                component="BindingDBProcessor",
                reason_code="missing_required_field",
                count=2,
            )
        ],
        output_group_counts={"source_dataset": {"bindingdb": 8}},
        dropped_group_counts={
            "source_dataset": {"bindingdb": {"missing_required_field": 2}}
        },
    )
    brenda = AuditComponentSummary(
        data_layer="relation_record",
        pipeline_step="load_records",
        component="BRENDAProcessor",
        input_count=6,
        output_count=5,
        dropped_count=1,
        drop_reason_counts={"missing_required_field": 1},
        drop_events=[
            DropEvent(
                data_layer="relation_record",
                pipeline_step="load_records",
                component="BRENDAProcessor",
                reason_code="missing_required_field",
                count=1,
            )
        ],
        output_group_counts={"source_dataset": {"brenda": 5}},
        dropped_group_counts={
            "source_dataset": {"brenda": {"missing_required_field": 1}}
        },
    )

    summary = AuditStepSummary.from_components(
        data_layer="relation_record",
        pipeline_step="load_records",
        component_summaries=[bindingdb, brenda],
    )

    assert summary.input_count == 16
    assert summary.output_count == 13
    assert summary.dropped_count == 3
    assert summary.drop_reason_counts == {"missing_required_field": 3}
    assert summary.output_group_counts == {
        "source_dataset": {"bindingdb": 8, "brenda": 5}
    }
    assert summary.dropped_group_counts == {
        "source_dataset": {
            "bindingdb": {"missing_required_field": 2},
            "brenda": {"missing_required_field": 1},
        }
    }
    assert len(summary.drop_events) == 2


def test_step_summary_allows_explicit_counts_for_tightly_coupled_components():
    first = AuditComponentSummary(
        data_layer="task_graph",
        pipeline_step="sample_label_pairs",
        component="PositivePairSelector",
        input_count=100,
        output_count=80,
        dropped_count=20,
    )
    second = AuditComponentSummary(
        data_layer="task_graph",
        pipeline_step="sample_label_pairs",
        component="TypedNegativeSampler",
        input_count=80,
        output_count=160,
        dropped_count=0,
    )

    summary = AuditStepSummary.from_components(
        data_layer="task_graph",
        pipeline_step="sample_label_pairs",
        component_summaries=[first, second],
        input_count=100,
        output_count=160,
        dropped_count=20,
    )

    assert summary.input_count == 100
    assert summary.output_count == 160
    assert summary.dropped_count == 20
    assert [component.component for component in summary.component_summaries] == [
        "PositivePairSelector",
        "TypedNegativeSampler",
    ]


def test_step_summary_carries_step_level_warnings():
    component = AuditComponentSummary(
        data_layer="relation_record",
        pipeline_step="validate_entities",
        component="MoleculeEntityValidator",
        input_count=1,
        output_count=1,
        dropped_count=0,
    )
    warning = AuditWarning.from_affected_records(
        code="unrouted_entity_type",
        affected_records=pd.DataFrame([{"entity_id": "X1", "entity_type": "disease"}]),
        message="Entity type was not routed to a validator.",
        metadata={"unrouted_entity_type_counts": {"disease": 1}},
    )

    summary = AuditStepSummary.from_components(
        data_layer="relation_record",
        pipeline_step="validate_entities",
        component_summaries=[component],
        warnings=[warning],
    )

    assert summary.warnings == [warning]
    assert summary.drop_reason_counts == {}
    payload = summary.to_dict()
    assert payload["warnings"][0]["code"] == "unrouted_entity_type"
    assert payload["warnings"][0]["affected_record_samples"] == [
        {"entity_id": "X1", "entity_type": "disease"}
    ]


def test_audit_contexts_fill_coordinate_fields():
    pipeline_context = AuditPipelineContext(data_layer="task_graph")
    step_context = pipeline_context.for_step("split_records")
    component_context = step_context.for_component("EvaluableLabelSplitter")

    component_summary = component_context.collect_filter_result(
        input_count=3,
        output_count=2,
        metadata={"pool_size": 5},
    )
    step_summary = step_context.from_components(
        component_summaries=[component_summary],
        metadata={"view_id": "fold_1"},
    )

    assert component_summary.data_layer == "task_graph"
    assert component_summary.pipeline_step == "split_records"
    assert component_summary.component == "EvaluableLabelSplitter"
    assert component_summary.metadata == {"pool_size": 5}
    assert step_summary.data_layer == "task_graph"
    assert step_summary.pipeline_step == "split_records"
    assert step_summary.metadata == {"view_id": "fold_1"}


def test_audit_trail_filters_and_serializes_steps():
    resolve_edges = AuditCollector.collect_filter_result(
        data_layer="relation_record",
        pipeline_step="resolve_edges",
        component="EdgeResolver",
        input_count=5,
        output_count=5,
    )
    split_task_graph = AuditCollector.collect_filter_result(
        data_layer="task_graph",
        pipeline_step="split_records",
        component="EvaluableLabelSplitter",
        input_count=5,
        output_count=5,
    )

    trail = AuditTrail(metadata={"run_id": "unit"})
    trail.add_step(resolve_edges)
    trail.add_step(split_task_graph)

    assert trail.steps_for(data_layer="relation_record") == [resolve_edges]
    assert trail.steps_for(pipeline_step="split_records") == [split_task_graph]

    payload = trail.to_dict()
    assert payload["metadata"] == {"run_id": "unit"}
    assert payload["steps"][0]["data_layer"] == "relation_record"
    assert payload["steps"][0]["component_summaries"][0]["component"] == "EdgeResolver"
