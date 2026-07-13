from __future__ import annotations

import pandas as pd

from helixpipe.diagnostics import (
    AuditEvent,
    AuditLedger,
    AuditPipelineContext,
    AuditWarning,
    EntitySelector,
)


def test_audit_contexts_make_record_level_facts():
    context = (
        AuditPipelineContext(data_layer="relation_record")
        .for_step("validate_entities")
        .for_component("MoleculePropertyFilterer")
    )

    fact = context.make_fact(
        subject_selector=EntitySelector(
            auth_ids=("CID:1",),
            node_types=("drug",),
            node_categories=("molecule",),
            sources=("bindingdb",),
        ),
        event=AuditEvent(
            event_type="dropped",
            event_code="molecule_property_criteria_failed",
            condition_code="MW_above_max",
            detail={
                "failures": [
                    {
                        "code": "MW_above_max",
                        "observed_value": 600.0,
                        "threshold": 500.0,
                        "policy_sources": ["global"],
                    }
                ]
            },
        ),
    )

    assert fact.context.data_layer == "relation_record"
    assert fact.context.pipeline_step == "validate_entities"
    assert fact.context.component == "MoleculePropertyFilterer"
    assert fact.subject_selector.node_types == ("drug",)
    assert fact.event.condition_code == "MW_above_max"


def test_audit_ledger_filters_counts_and_serializes_record_level_facts():
    context = (
        AuditPipelineContext(data_layer="relation_record")
        .for_step("validate_entities")
        .for_component("MoleculePropertyFilterer")
    )
    fact = context.make_fact(
        subject_selector=EntitySelector(
            auth_ids=("CID:1",),
            node_types=("drug",),
            node_categories=("molecule",),
            sources=("bindingdb",),
        ),
        event=AuditEvent(
            event_type="dropped",
            event_code="molecule_property_criteria_failed",
            condition_code=None,
            detail={
                "failures": [
                    {"code": "MW_above_max"},
                    {"code": "is_pains"},
                ]
            },
        ),
    )

    ledger = AuditLedger(metadata={"run_id": "unit"})
    ledger.add_fact(fact)

    assert ledger.facts_for(component="MoleculePropertyFilterer") == [fact]
    assert ledger.facts_for(event_type="warned") == []
    assert ledger.event_counts(by="event_type") == {"dropped": 1}
    assert ledger.event_counts(by="condition_code") == {"unknown": 1}

    payload = ledger.to_dict()
    assert payload["metadata"] == {"run_id": "unit"}
    assert payload["facts"][0]["subject_selector"] == {
        "selector_kind": "entity",
        "auth_ids": ["CID:1"],
        "node_types": ["drug"],
        "node_categories": ["molecule"],
        "sources": ["bindingdb"],
    }
    assert payload["facts"][0]["event"]["event_code"] == (
        "molecule_property_criteria_failed"
    )


def test_audit_warning_remains_step_contract_metadata():
    warning = AuditWarning.from_affected_records(
        code="unrouted_entity_type",
        affected_records=pd.DataFrame([{"entity_id": "X1", "entity_type": "disease"}]),
        message="Entity type was not routed to a validator.",
        metadata={"unrouted_entity_type_counts": {"disease": 1}},
    )

    assert warning.code == "unrouted_entity_type"
    assert warning.count == 1
    assert warning.affected_record_samples == [
        {"entity_id": "X1", "entity_type": "disease"}
    ]
    assert warning.to_dict()["metadata"] == {
        "unrouted_entity_type_counts": {"disease": 1}
    }
