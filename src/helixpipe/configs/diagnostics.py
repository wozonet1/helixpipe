from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DiagnosticsStagesConfig:
    """Stage switches for diagnostics execution."""

    relation_record: bool = False
    physical_graph: bool = True
    task_graph: bool = False


@dataclass
class DiagnosticsOutputConfig:
    """Output settings for rendered diagnostic reports."""

    formats: list[str] = field(default_factory=lambda: ["markdown", "json"])
    output_dir: Optional[str] = None
    filename_prefix: str = "helixpipe_diagnostics"
    table_preview_rows: int = 20
    json_include_full_tables: bool = False
    include_plots: bool = True
    plots_dir: str = "assets"
    plot_format: str = "png"
    plot_dpi: int = 160


@dataclass
class DiagnosticsConfig:
    """
    Structured config for diagnostics.

    The initial scope only controls built-in diagnostics. External metric or
    pack registration should be added after the core pipeline integration is
    stable.
    """

    enabled: bool = False
    level: str = "basic"
    audit_level: str = "summary"
    create_standalone_physical_graph_audit: bool = False
    stages: DiagnosticsStagesConfig = field(default_factory=DiagnosticsStagesConfig)
    metrics: Optional[list[str]] = None
    output: DiagnosticsOutputConfig = field(default_factory=DiagnosticsOutputConfig)
