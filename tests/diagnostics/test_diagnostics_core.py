from __future__ import annotations

from typing import cast

import pandas as pd
from omegaconf import OmegaConf

from helixpipe.data_processing.services import IDMapper, InteractionStore
from helixpipe.diagnostics import (
    DiagnosticContext,
    DiagnosticPlot,
    render_report_json,
    render_report_markdown,
    run_diagnostics,
)
from helixpipe.typing import AppConfig

MOCK_CONFIG: AppConfig = cast(
    AppConfig,
    OmegaConf.create(
        {
            "runtime": {"verbose": 0},
            "knowledge_graph": {
                "node_ontology": {
                    "drug": {"category": "molecule", "priority": 0},
                    "ligand": {"category": "molecule", "priority": 1},
                    "protein": {"category": "protein", "priority": 10},
                }
            },
            "data_structure": {
                "schema": {
                    "internal": {
                        "canonical_interaction": {
                            "source_id": "source_id",
                            "source_type": "source_type",
                            "target_id": "target_id",
                            "target_type": "target_type",
                            "relation_type": "relation_type",
                            "source_dataset": "source_dataset",
                            "raw_score": "raw_score",
                        }
                    }
                }
            },
        }
    ),
)


def _processor_outputs() -> dict[str, pd.DataFrame]:
    return {
        "bindingdb": pd.DataFrame(
            {
                "source_id": [101, 102],
                "source_type": ["drug", "drug"],
                "target_id": ["P01", "P01"],
                "target_type": ["protein", "protein"],
                "relation_type": ["interacts_with", "interacts_with"],
                "source_dataset": ["bindingdb", "bindingdb"],
                "raw_score": [50.0, None],
            }
        ),
        "stringdb": pd.DataFrame(
            {
                "source_id": ["P01"],
                "source_type": ["protein"],
                "target_id": ["P02"],
                "target_type": ["protein"],
                "relation_type": ["associated_with"],
                "source_dataset": ["stringdb"],
                "raw_score": [900.0],
            }
        ),
        "brenda": pd.DataFrame(
            {
                "source_id": [101],
                "source_type": ["ligand"],
                "target_id": ["P02"],
                "target_type": ["protein"],
                "relation_type": ["inhibits"],
                "source_dataset": ["brenda"],
                "raw_score": ["not_numeric"],
            }
        ),
    }


def _context() -> DiagnosticContext:
    outputs = _processor_outputs()
    id_mapper = IDMapper(outputs, MOCK_CONFIG)
    id_mapper.finalize_with_valid_entities({101, 102, "P01", "P02"})
    store = InteractionStore(outputs, MOCK_CONFIG)
    return DiagnosticContext(
        stage="physical_graph",
        config=MOCK_CONFIG,
        id_mapper=id_mapper,
        relation_store=store,
        metadata={"fixture": "diagnostics_unit"},
    )


def _result_by_name(report, name):
    for result in report.results:
        if result.name == name:
            return result
    raise AssertionError(f"Metric result not found: {name}")


def test_run_diagnostics_with_native_context_returns_default_metrics():
    report = run_diagnostics(_context())

    assert report.stage == "physical_graph"
    assert len(report.results) == 7

    basic = _result_by_name(report, "basic_counts")
    assert basic.summary["num_nodes"] == 4
    assert basic.summary["num_relation_records"] == 4

    node_dist = _result_by_name(report, "node_type_distribution")
    node_counts = node_dist.tables["node_type_counts"].set_index("node_type")["count"]
    assert node_counts["drug"] == 2
    assert node_counts["protein"] == 2

    relation_dist = _result_by_name(report, "base_relation_distribution")
    relation_counts = relation_dist.tables["base_relation_counts"].set_index(
        "base_relation"
    )["count"]
    assert relation_counts["interacts_with"] == 2
    assert relation_counts["associated_with"] == 1
    assert relation_counts["inhibits"] == 1


def test_source_score_degree_and_connectivity_metrics():
    report = run_diagnostics(_context())

    source_dist = _result_by_name(report, "source_dataset_distribution")
    source_counts = source_dist.tables["source_dataset_counts"].set_index(
        "source_dataset"
    )["count"]
    assert source_counts["bindingdb"] == 2
    assert source_counts["stringdb"] == 1
    assert source_counts["brenda"] == 1

    degree = _result_by_name(report, "relation_record_degree_summary")
    assert degree.summary["num_nodes_with_degree"] == 4
    assert degree.summary["max_degree"] == 3
    assert degree.summary["isolated_final_nodes"] == 0

    score = _result_by_name(report, "relation_record_score_summary")
    assert score.summary["missing_count"] == 1
    assert score.summary["non_numeric_count"] == 1
    assert score.severity == "warning"

    connectivity = _result_by_name(report, "relation_record_connectivity")
    assert connectivity.summary["num_components"] == 1
    assert connectivity.summary["largest_component_nodes"] == 4
    assert connectivity.summary["isolated_nodes"] == 0


def test_renderers_emit_markdown_and_json():
    report = run_diagnostics(_context(), title="Unit Diagnostic Report")
    basic_result = _result_by_name(report, "basic_counts")
    basic_result.plots.append(
        DiagnosticPlot(
            name="node_type_bar",
            title="Node Type Distribution",
            path="assets/node_type_distribution.png",
            alt_text="Bar chart of node type counts",
            kind="bar",
        )
    )

    markdown = render_report_markdown(report)
    assert "# Unit Diagnostic Report" in markdown
    assert "## basic_counts" in markdown
    assert "## relation_record_score_summary" in markdown
    assert (
        "![Bar chart of node type counts](assets/node_type_distribution.png)"
        in markdown
    )

    payload = render_report_json(report)
    assert payload["title"] == "Unit Diagnostic Report"
    assert payload["stage"] == "physical_graph"
    assert payload["metadata"]["fixture"] == "diagnostics_unit"
    assert payload["table_rendering"] == {
        "preview_rows": 20,
        "include_full_tables": False,
    }
    assert any(result["name"] == "basic_counts" for result in payload["results"])
    basic_payload = next(
        result for result in payload["results"] if result["name"] == "basic_counts"
    )
    assert basic_payload["plots"][0]["kind"] == "bar"

    node_dist_payload = next(
        result
        for result in payload["results"]
        if result["name"] == "node_type_distribution"
    )
    node_type_table = node_dist_payload["tables"]["node_type_counts"]
    assert node_type_table["row_count"] == 2
    assert node_type_table["column_count"] == len(node_type_table["columns"])
    assert {"node_type", "count"}.issubset(set(node_type_table["columns"]))
    assert "records" not in node_type_table

    preview_payload = render_report_json(
        report,
        table_preview_rows=1,
        include_full_tables=True,
    )
    preview_node_dist = next(
        result
        for result in preview_payload["results"]
        if result["name"] == "node_type_distribution"
    )
    preview_table = preview_node_dist["tables"]["node_type_counts"]
    assert len(preview_table["preview"]) == 1
    assert preview_table["truncated"] is True
    assert len(preview_table["records"]) == 2


def test_metrics_generate_plot_artifacts_when_artifact_dir_is_available(tmp_path):
    ctx = _context()
    ctx.artifact_dir = tmp_path / "assets"
    ctx.artifact_relative_dir = "assets"
    ctx.artifact_format = "png"

    report = run_diagnostics(
        ctx,
        metric_names=[
            "node_type_distribution",
            "base_relation_distribution",
            "source_dataset_distribution",
        ],
    )

    for result in report.results:
        assert result.plots
        plot = result.plots[0]
        assert plot.path.startswith("assets/")
        assert (tmp_path / plot.path).exists()


def test_missing_relation_store_returns_warning_not_exception():
    outputs = _processor_outputs()
    id_mapper = IDMapper(outputs, MOCK_CONFIG)
    id_mapper.finalize_with_valid_entities({101, 102, "P01", "P02"})

    ctx = DiagnosticContext(
        stage="physical_graph",
        config=MOCK_CONFIG,
        id_mapper=id_mapper,
    )
    report = run_diagnostics(ctx, metric_names=["base_relation_distribution"])

    result = report.results[0]
    assert result.severity == "warning"
    assert "relation_store is missing" in result.warnings[0]
