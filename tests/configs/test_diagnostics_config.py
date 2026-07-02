from pathlib import Path

import hydra
from omegaconf import OmegaConf

from helixpipe.configs import AppConfig, DiagnosticsConfig, register_all_schemas


def test_diagnostics_config_defaults_are_structured():
    cfg = OmegaConf.structured(AppConfig)

    assert OmegaConf.get_type(cfg, "diagnostics") is DiagnosticsConfig
    assert cfg.diagnostics.enabled is False
    assert cfg.diagnostics.level == "basic"
    assert cfg.diagnostics.audit_level == "summary"
    assert cfg.diagnostics.create_standalone_physical_graph_audit is False
    assert cfg.diagnostics.stages.physical_graph is True
    assert cfg.diagnostics.output.formats == ["markdown", "json"]


def test_hydra_loads_diagnostics_group_from_main_config():
    register_all_schemas()
    config_dir = Path(__file__).resolve().parents[2] / "conf"

    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = hydra.compose(
            config_name="config",
            overrides=[
                "diagnostics.enabled=true",
                "diagnostics.create_standalone_physical_graph_audit=true",
                "diagnostics.metrics=[basic_counts,node_type_distribution]",
            ],
        )

    assert cfg.diagnostics.enabled is True
    assert cfg.diagnostics.create_standalone_physical_graph_audit is True
    assert cfg.diagnostics.metrics == ["basic_counts", "node_type_distribution"]
    assert cfg.diagnostics.output.filename_prefix == "helixpipe_diagnostics"
