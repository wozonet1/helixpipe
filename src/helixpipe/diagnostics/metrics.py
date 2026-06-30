from __future__ import annotations

from typing import Any, Optional

import networkx as nx
import pandas as pd

from helixpipe.typing import DiagnosticStage

from .context import DiagnosticContext
from .plot_utils import render_bar_plot, render_histogram
from .report import MetricResult


def _schema_attr(ctx: DiagnosticContext, name: str, fallback: str) -> str:
    if ctx.config is None:
        return fallback
    schema = ctx.config.data_structure.schema.internal.canonical_interaction
    return getattr(schema, name, fallback)


def _relation_df(ctx: DiagnosticContext) -> Optional[pd.DataFrame]:
    return ctx.relation_records_df


def _missing_store_result(name: str, stage: DiagnosticStage) -> MetricResult:
    return MetricResult(
        name=name,
        stage=stage,
        warnings=["relation_store is missing; metric skipped."],
        severity="warning",
    )


def _node_profiles_df(ctx: DiagnosticContext) -> pd.DataFrame:
    if ctx.id_mapper is None:
        return pd.DataFrame(columns=["auth_id", "logic_id", "node_type", "sources"])

    rows: list[dict[str, Any]] = []
    auth_to_logic = ctx.id_mapper.auth_id_to_logic_id_map
    for auth_id in ctx.id_mapper.get_all_final_node_auth_ids():
        profile = ctx.id_mapper.get_profile_by_auth_id(auth_id)
        if profile is None:
            continue
        rows.append(
            {
                "auth_id": auth_id,
                "logic_id": auth_to_logic.get(auth_id),
                "node_type": profile.node_type,
                "sources": "|".join(sorted(profile.sources)),
            }
        )
    return pd.DataFrame(rows)


def basic_counts(ctx: DiagnosticContext) -> MetricResult:
    df = _relation_df(ctx)
    num_relation_records = 0 if df is None else len(df)
    num_nodes = None
    num_node_types = None
    if ctx.id_mapper is not None:
        num_nodes = ctx.id_mapper.num_total_nodes
        num_node_types = len(ctx.id_mapper.node_types)

    warnings: list[str] = []
    if ctx.id_mapper is None:
        warnings.append("id_mapper is missing; node counts unavailable.")
    if df is None:
        warnings.append("relation_store is missing; relation counts unavailable.")

    return MetricResult(
        name="basic_counts",
        stage=ctx.stage,
        summary={
            "num_nodes": num_nodes,
            "num_node_types": num_node_types,
            "num_relation_records": num_relation_records,
        },
        warnings=warnings,
        severity="warning" if warnings else "info",
    )


def node_type_distribution(ctx: DiagnosticContext) -> MetricResult:
    nodes_df = _node_profiles_df(ctx)
    if nodes_df.empty:
        return MetricResult(
            name="node_type_distribution",
            stage=ctx.stage,
            warnings=["id_mapper has no finalized nodes or is missing."],
            severity="warning",
        )

    counts = (
        nodes_df["node_type"]
        .value_counts()
        .rename_axis("node_type")
        .reset_index(name="count")
    )
    counts["ratio"] = counts["count"] / counts["count"].sum()
    plots, plot_warnings = render_bar_plot(
        ctx,
        counts,
        name="node_type_distribution",
        x="count",
        y="node_type",
        title="Node Type Distribution",
        xlabel="Count",
        ylabel="Node type",
        sort_by="count",
    )

    return MetricResult(
        name="node_type_distribution",
        stage=ctx.stage,
        summary={
            "num_node_types": len(counts),
            "total_nodes": int(counts["count"].sum()),
        },
        tables={"node_type_counts": counts},
        plots=plots,
        warnings=plot_warnings,
        severity="warning" if plot_warnings else "info",
    )


def base_relation_distribution(ctx: DiagnosticContext) -> MetricResult:
    df = _relation_df(ctx)
    if df is None:
        return _missing_store_result("base_relation_distribution", ctx.stage)

    relation_col = _schema_attr(ctx, "relation_type", "relation_type")
    if relation_col not in df.columns:
        return MetricResult(
            name="base_relation_distribution",
            stage=ctx.stage,
            warnings=[f"relation column '{relation_col}' is missing."],
            severity="warning",
        )

    counts = (
        df[relation_col]
        .astype(str)
        .value_counts(dropna=False)
        .rename_axis("base_relation")
        .reset_index(name="count")
    )
    counts["ratio"] = counts["count"] / counts["count"].sum()
    plots, plot_warnings = render_bar_plot(
        ctx,
        counts,
        name="base_relation_distribution",
        x="count",
        y="base_relation",
        title="Base Relation Distribution",
        xlabel="Count",
        ylabel="Base relation",
        sort_by="count",
    )

    return MetricResult(
        name="base_relation_distribution",
        stage=ctx.stage,
        summary={
            "num_base_relations": len(counts),
            "total_relation_records": int(counts["count"].sum()),
        },
        tables={"base_relation_counts": counts},
        plots=plots,
        warnings=plot_warnings,
        severity="warning" if plot_warnings else "info",
    )


def source_dataset_distribution(ctx: DiagnosticContext) -> MetricResult:
    df = _relation_df(ctx)
    if df is None:
        return _missing_store_result("source_dataset_distribution", ctx.stage)

    source_col = _schema_attr(ctx, "source_dataset", "source_dataset")
    if source_col not in df.columns:
        return MetricResult(
            name="source_dataset_distribution",
            stage=ctx.stage,
            warnings=[f"source dataset column '{source_col}' is missing."],
            severity="warning",
        )

    source_values = (
        df[source_col].astype(object).where(df[source_col].notna(), "unknown")
    )
    exploded = source_values.astype(str).str.split("|").explode().replace("", "unknown")
    counts = (
        exploded.value_counts(dropna=False)
        .rename_axis("source_dataset")
        .reset_index(name="count")
    )
    counts["ratio"] = counts["count"] / counts["count"].sum()
    plots, plot_warnings = render_bar_plot(
        ctx,
        counts,
        name="source_dataset_distribution",
        x="count",
        y="source_dataset",
        title="Source Dataset Distribution",
        xlabel="Count",
        ylabel="Source dataset",
        sort_by="count",
    )

    return MetricResult(
        name="source_dataset_distribution",
        stage=ctx.stage,
        summary={
            "num_source_datasets": len(counts),
            "total_source_assignments": int(counts["count"].sum()),
        },
        tables={"source_dataset_counts": counts},
        plots=plots,
        warnings=plot_warnings,
        severity="warning" if plot_warnings else "info",
    )


def relation_record_degree_summary(ctx: DiagnosticContext) -> MetricResult:
    df = _relation_df(ctx)
    if df is None:
        return _missing_store_result("relation_record_degree_summary", ctx.stage)
    if df.empty:
        return MetricResult(
            name="relation_record_degree_summary",
            stage=ctx.stage,
            summary={"num_nodes_with_degree": 0},
        )

    s_col = _schema_attr(ctx, "source_id", "source_id")
    t_col = _schema_attr(ctx, "target_id", "target_id")
    missing_cols = [col for col in [s_col, t_col] if col not in df.columns]
    if missing_cols:
        return MetricResult(
            name="relation_record_degree_summary",
            stage=ctx.stage,
            warnings=[f"missing endpoint columns: {missing_cols}"],
            severity="warning",
        )

    endpoints = pd.concat([df[s_col], df[t_col]], ignore_index=True)
    degree_counts = endpoints.value_counts(dropna=False)
    degree_df = degree_counts.rename_axis("auth_id").reset_index(name="degree")

    node_profile_df = _node_profiles_df(ctx)
    if not node_profile_df.empty:
        degree_df = degree_df.merge(node_profile_df, on="auth_id", how="left")
        typed = degree_df.dropna(subset=["node_type"])
        by_type = (
            typed.groupby("node_type")["degree"]
            .agg(["count", "mean", "median", "max"])
            .reset_index()
        )
    else:
        by_type = pd.DataFrame(columns=["node_type", "count", "mean", "median", "max"])

    isolated_nodes = None
    if ctx.id_mapper is not None:
        all_nodes = set(ctx.id_mapper.get_all_final_node_auth_ids())
        observed_nodes = set(degree_counts.index.tolist())
        isolated_nodes = len(all_nodes - observed_nodes)
    plots, plot_warnings = render_histogram(
        ctx,
        degree_counts.rename("degree"),
        name="degree_distribution",
        title="Relation Record Degree Distribution",
        xlabel="Degree",
        bins=50,
        log_y=True,
    )

    return MetricResult(
        name="relation_record_degree_summary",
        stage=ctx.stage,
        summary={
            "num_nodes_with_degree": int(len(degree_counts)),
            "mean_degree": float(degree_counts.mean()),
            "median_degree": float(degree_counts.median()),
            "max_degree": int(degree_counts.max()),
            "isolated_final_nodes": isolated_nodes,
        },
        tables={
            "degree_by_node": degree_df.sort_values("degree", ascending=False),
            "degree_by_node_type": by_type,
        },
        plots=plots,
        warnings=plot_warnings,
        severity="warning" if plot_warnings else "info",
    )


def relation_record_score_summary(ctx: DiagnosticContext) -> MetricResult:
    df = _relation_df(ctx)
    if df is None:
        return _missing_store_result("relation_record_score_summary", ctx.stage)

    score_col = _schema_attr(ctx, "raw_score", "raw_score")
    if score_col not in df.columns:
        return MetricResult(
            name="relation_record_score_summary",
            stage=ctx.stage,
            summary={"has_raw_score": False},
            warnings=[f"raw score column '{score_col}' is missing."],
            severity="warning",
        )

    raw = df[score_col]
    numeric = pd.to_numeric(raw, errors="coerce")
    missing_count = int(raw.isna().sum())
    non_numeric_count = int(numeric.isna().sum() - raw.isna().sum())
    valid = numeric.dropna()

    summary: dict[str, Any] = {
        "has_raw_score": True,
        "total_records": int(len(df)),
        "missing_count": missing_count,
        "non_numeric_count": non_numeric_count,
        "numeric_count": int(len(valid)),
    }
    if not valid.empty:
        summary |= {
            "min": float(valid.min()),
            "max": float(valid.max()),
            "mean": float(valid.mean()),
            "median": float(valid.median()),
        }

    warnings = []
    if missing_count:
        warnings.append(f"{missing_count} relation records have missing raw_score.")
    if non_numeric_count:
        warnings.append(f"{non_numeric_count} raw_score values are non-numeric.")
    plots, plot_warnings = render_histogram(
        ctx,
        valid.rename("raw_score"),
        name="raw_score_distribution",
        title="Raw Score Distribution",
        xlabel="Raw score",
        bins=60,
        log_y=True,
    )
    warnings.extend(plot_warnings)

    return MetricResult(
        name="relation_record_score_summary",
        stage=ctx.stage,
        summary=summary,
        plots=plots,
        warnings=warnings,
        severity="warning" if warnings else "info",
    )


def relation_record_connectivity(ctx: DiagnosticContext) -> MetricResult:
    df = _relation_df(ctx)
    if df is None:
        return _missing_store_result("relation_record_connectivity", ctx.stage)

    s_col = _schema_attr(ctx, "source_id", "source_id")
    t_col = _schema_attr(ctx, "target_id", "target_id")
    missing_cols = [col for col in [s_col, t_col] if col not in df.columns]
    if missing_cols:
        return MetricResult(
            name="relation_record_connectivity",
            stage=ctx.stage,
            warnings=[f"missing endpoint columns: {missing_cols}"],
            severity="warning",
        )

    graph: nx.Graph = nx.Graph()
    if ctx.id_mapper is not None:
        graph.add_nodes_from(ctx.id_mapper.get_all_final_node_auth_ids())
    graph.add_edges_from(df[[s_col, t_col]].dropna().itertuples(index=False, name=None))

    if graph.number_of_nodes() == 0:
        return MetricResult(
            name="relation_record_connectivity",
            stage=ctx.stage,
            summary={
                "num_components": 0,
                "largest_component_nodes": 0,
                "largest_component_ratio": 0.0,
                "isolated_nodes": 0,
            },
        )

    component_sizes = sorted(
        (len(component) for component in nx.connected_components(graph)), reverse=True
    )
    component_df = pd.DataFrame(
        {
            "component_rank": range(1, len(component_sizes) + 1),
            "num_nodes": component_sizes,
        }
    )
    largest = component_sizes[0]
    plots, plot_warnings = render_bar_plot(
        ctx,
        component_df.head(20),
        name="component_sizes",
        x="num_nodes",
        y="component_rank",
        title="Connected Component Sizes",
        xlabel="Number of nodes",
        ylabel="Component rank",
        horizontal=True,
        log_x=True,
    )

    return MetricResult(
        name="relation_record_connectivity",
        stage=ctx.stage,
        summary={
            "num_components": len(component_sizes),
            "largest_component_nodes": largest,
            "largest_component_ratio": largest / graph.number_of_nodes(),
            "isolated_nodes": nx.number_of_isolates(graph),
        },
        tables={"component_sizes": component_df.head(20)},
        plots=plots,
        warnings=plot_warnings,
        severity="warning" if plot_warnings else "info",
    )
