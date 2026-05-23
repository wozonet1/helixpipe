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
    logger.info("\n--- [Diagnostics] Running physical graph diagnostics... ---")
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


def diagnostics_output_dir(config: AppConfig) -> Path:
    configured_output_dir = config.diagnostics.output.output_dir
    if configured_output_dir:
        output_dir = Path(configured_output_dir)
        if not output_dir.is_absolute():
            output_dir = hx.get_project_root() / output_dir
        return output_dir

    return (
        hx.get_project_root()
        / "analysis_outputs"
        / "diagnostics"
        / f"{config.data_structure.name}-{config.data_params.name}"
    )


def write_diagnostic_report(config: AppConfig, report: DiagnosticReport) -> list[Path]:
    output_dir = diagnostics_output_dir(config)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = config.diagnostics.output.filename_prefix
    formats = {str(fmt).lower() for fmt in config.diagnostics.output.formats}

    written_paths: list[Path] = []
    if "json" in formats:
        json_path = output_dir / f"{prefix}_{report.stage}.json"
        json_payload = render_report_json(report)
        json_path.write_text(
            json.dumps(json_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        written_paths.append(json_path)

    if "markdown" in formats or "md" in formats:
        markdown_path = output_dir / f"{prefix}_{report.stage}.md"
        markdown_path.write_text(render_report_markdown(report), encoding="utf-8")
        written_paths.append(markdown_path)

    supported_formats = {"json", "markdown", "md"}
    unsupported_formats = formats - supported_formats
    for unsupported_format in sorted(unsupported_formats):
        logger.warning(
            "Unsupported diagnostics output format '%s'. Supported formats: %s",
            unsupported_format,
            sorted(supported_formats),
        )

    if written_paths:
        logger.info(
            "--> Diagnostics report written to: %s",
            ", ".join(str(path) for path in written_paths),
        )
    return written_paths
