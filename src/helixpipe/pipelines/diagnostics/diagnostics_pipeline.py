import json
import logging
from pathlib import Path

import pandas as pd

import helixlib as hx
from helixpipe.data_processing import IDMapper, InteractionStore
from helixpipe.diagnostics import (
    DiagnosticContext,
    DiagnosticReport,
    render_report_json,
    render_report_markdown,
    run_diagnostics,
)
from helixpipe.typing import AppConfig, DiagnosticStage

logger = logging.getLogger(__name__)
MAX_CLI_WARNINGS = 10


def should_run_diagnostics(config: AppConfig, stage: DiagnosticStage) -> bool:
    diagnostics_config = config.diagnostics
    if not diagnostics_config.enabled:
        return False

    return bool(getattr(diagnostics_config.stages, stage, False))


def run_physical_graph_diagnostics(
    config: AppConfig,
    id_mapper: IDMapper,
    pure_interaction_store: InteractionStore,
    valid_entities_df: pd.DataFrame,
) -> list[Path]:
    diagnostics_config = config.diagnostics
    logger.debug("Running physical graph diagnostics.")
    output_dir = diagnostics_output_dir(config, stage="physical_graph")
    artifact_dir = None
    if diagnostics_config.output.include_plots:
        artifact_dir = output_dir / diagnostics_config.output.plots_dir

    metric_names = (
        list(diagnostics_config.metrics)
        if diagnostics_config.metrics is not None
        else None
    )
    ctx = DiagnosticContext(
        stage="physical_graph",
        config=config,
        id_mapper=id_mapper,
        relation_store=pure_interaction_store,
        valid_entities_df=valid_entities_df,
        artifact_dir=artifact_dir,
        artifact_relative_dir=diagnostics_config.output.plots_dir,
        artifact_format=diagnostics_config.output.plot_format,
        metadata={
            "data_structure": config.data_structure.name,
            "data_params": config.data_params.name,
            "relations": config.relations.name,
            "diagnostics_level": diagnostics_config.level,
            "audit_level": diagnostics_config.audit_level,
        },
    )
    report = run_diagnostics(
        ctx,
        metric_names=metric_names,
        title="HelixPipe Physical Graph Diagnostics",
    )
    return write_diagnostic_report(config, report)


def _path_part(value: object) -> str:
    text = str(value).strip()
    if not text:
        return "unknown"
    return text.replace("/", "_").replace("\\", "_")


def diagnostics_root_dir(config: AppConfig) -> Path:
    configured_output_dir = config.diagnostics.output.output_dir
    if configured_output_dir:
        output_dir = Path(configured_output_dir)
        if not output_dir.is_absolute():
            output_dir = hx.get_project_root() / output_dir
        return output_dir

    return hx.get_project_root() / "analysis_outputs" / "diagnostics"


def diagnostics_output_dir(config: AppConfig, stage: DiagnosticStage) -> Path:
    return (
        diagnostics_root_dir(config)
        / _path_part(config.data_structure.name)
        / _path_part(config.data_params.name)
        / _path_part(config.relations.name)
        / _path_part(stage)
    )


def write_diagnostic_report(config: AppConfig, report: DiagnosticReport) -> list[Path]:
    output_dir = diagnostics_output_dir(config, stage=report.stage)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = config.diagnostics.output.filename_prefix
    formats = {str(fmt).lower() for fmt in config.diagnostics.output.formats}

    written_paths: list[Path] = []
    if "json" in formats:
        json_path = output_dir / f"{prefix}_{report.stage}.json"
        json_payload = render_report_json(
            report,
            table_preview_rows=config.diagnostics.output.table_preview_rows,
            include_full_tables=config.diagnostics.output.json_include_full_tables,
        )
        json_path.write_text(
            json.dumps(json_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written_paths.append(json_path)

    if "markdown" in formats or "md" in formats:
        markdown_path = output_dir / f"{prefix}_{report.stage}.md"
        markdown_path.write_text(
            render_report_markdown(
                report,
                table_preview_rows=config.diagnostics.output.table_preview_rows,
            ),
            encoding="utf-8",
        )
        written_paths.append(markdown_path)

    supported_formats = {"json", "markdown", "md"}
    unsupported_formats = formats - supported_formats
    for unsupported_format in sorted(unsupported_formats):
        logger.warning(
            "Unsupported diagnostics output format '%s'. Supported formats: %s",
            unsupported_format,
            sorted(supported_formats),
        )

    _log_diagnostic_report_summary(report, written_paths)
    return written_paths


def _log_diagnostic_report_summary(
    report: DiagnosticReport, written_paths: list[Path]
) -> None:
    paths_text = ", ".join(str(path) for path in written_paths) or "no report written"
    if not report.warnings:
        logger.info("Diagnostics '%s' completed. Reports: %s", report.stage, paths_text)
        return

    logger.warning(
        "Diagnostics '%s' completed with %d warning(s). Reports: %s",
        report.stage,
        len(report.warnings),
        paths_text,
    )
    for warning in report.warnings[:MAX_CLI_WARNINGS]:
        logger.warning("  - %s", warning)

    remaining = len(report.warnings) - MAX_CLI_WARNINGS
    if remaining > 0:
        logger.warning(
            "  - ... and %d more warning(s). See diagnostics report.", remaining
        )
