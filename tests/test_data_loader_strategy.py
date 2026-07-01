from pathlib import Path
from typing import cast

import hydra
from hydra.core.global_hydra import GlobalHydra

from helixpipe.configs import register_all_schemas
from helixpipe.data_loader_strategy import _compose_aux_config
from helixpipe.typing import AppConfig
from helixpipe.utils import register_hydra_resolvers


def test_compose_aux_config_inherits_runtime_flags() -> None:
    register_all_schemas()
    register_hydra_resolvers()
    GlobalHydra.instance().clear()

    with hydra.initialize_config_dir(
        config_dir=str(Path("conf").resolve()),
        version_base=None,
        job_name="test_compose_aux_config",
    ):
        cfg = cast(
            AppConfig,
            hydra.compose(
                config_name="config",
                overrides=[
                    "data_structure=bindingdb",
                    "dataset_collection=gtopdb_brenda_stringdb_aux",
                    "data_params=test_main_pipeline",
                    "runtime.force_restart=true",
                    "runtime.force_refetch_structures=true",
                    "runtime.dump_physical_graph=false",
                    "runtime.strict_offline_mode=true",
                    "runtime.verbose=2",
                    "runtime.cpus=3",
                    "runtime.gpu=cuda:7",
                ],
            ),
        )

        aux_cfg = _compose_aux_config(cfg, "brenda")

    assert aux_cfg.data_structure.name == "brenda"
    assert aux_cfg.data_params.name == cfg.data_params.name
    assert aux_cfg.runtime.force_restart is True
    assert aux_cfg.runtime.force_refetch_structures is True
    assert aux_cfg.runtime.dump_physical_graph is False
    assert aux_cfg.runtime.strict_offline_mode is True
    assert aux_cfg.runtime.verbose == 2
    assert aux_cfg.runtime.cpus == 3
    assert aux_cfg.runtime.gpu == "cuda:7"
