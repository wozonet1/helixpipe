from __future__ import annotations

from dataclasses import asdict
from typing import Any

import pandas as pd

from .report import DiagnosticPlot, DiagnosticReport, MetricResult


def _json_value(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if hasattr(value, "item"):
        return value.item()
    return value


def render_report_json(report: DiagnosticReport) -> dict[str, Any]:
    return {
        "title": report.title,
        "stage": report.stage,
        "metadata": report.metadata,
        "warnings": report.warnings,
        "results": [
            {
                "name": result.name,
                "stage": result.stage,
                "severity": result.severity,
                "summary": {
                    key: _json_value(value) for key, value in result.summary.items()
                },
                "warnings": result.warnings,
                "plots": [asdict(plot) for plot in result.plots],
                "tables": {
                    name: table.to_dict(orient="records")
                    for name, table in result.tables.items()
                },
            }
            for result in report.results
        ],
    }


def _render_summary(summary: dict[str, Any]) -> list[str]:
    if not summary:
        return []
    lines = []
    for key, value in summary.items():
        lines.append(f"- `{key}`: {value}")
    return lines


def _render_table_preview(table: pd.DataFrame, max_rows: int = 10) -> str:
    if table.empty:
        return "_Empty table._"
    preview = table.head(max_rows)
    columns = [str(col) for col in preview.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in preview.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def _render_plot(plot: DiagnosticPlot) -> list[str]:
    title = plot.title or plot.name
    alt_text = plot.alt_text or title
    return [f"#### {title}", "", f"![{alt_text}]({plot.path})"]


def _render_metric(result: MetricResult) -> list[str]:
    lines = [f"## {result.name}", "", f"Severity: `{result.severity}`", ""]
    summary_lines = _render_summary(result.summary)
    if summary_lines:
        lines.extend(["### Summary", "", *summary_lines, ""])
    if result.warnings:
        lines.extend(["### Warnings", ""])
        lines.extend(f"- {warning}" for warning in result.warnings)
        lines.append("")
    if result.plots:
        lines.extend(["### Figures", ""])
        for plot in result.plots:
            lines.extend([*_render_plot(plot), ""])
    for table_name, table in result.tables.items():
        lines.extend([f"### {table_name}", "", _render_table_preview(table), ""])
    return lines


def render_report_markdown(report: DiagnosticReport) -> str:
    lines = [
        f"# {report.title}",
        "",
        f"- Stage: `{report.stage}`",
        f"- Metrics: {len(report.results)}",
        f"- Warnings: {len(report.warnings)}",
        "",
    ]
    if report.metadata:
        lines.extend(["## Metadata", ""])
        lines.extend(f"- `{key}`: {value}" for key, value in report.metadata.items())
        lines.append("")
    if report.warnings:
        lines.extend(["## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report.warnings)
        lines.append("")
    for result in report.results:
        lines.extend(_render_metric(result))
    return "\n".join(lines).rstrip() + "\n"
