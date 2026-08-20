from pathlib import Path

from helixpipe.utils import get_path, register_hydra_resolvers
from helixpipe.utils.pathing import setup_dataset_directories
from tests.helper import create_test_config

register_hydra_resolvers()


def _path_config(tmp_path: Path):
    cfg = create_test_config()
    cfg.global_paths.source_root = str(tmp_path / "source")
    cfg.global_paths.workspace_root = str(tmp_path / "workspace")
    cfg.global_paths.cache_root = str(tmp_path / "shared-cache")
    cfg.global_paths.features_cache_dir = "${global_paths.cache_root}/features"
    cfg.global_paths.ids_cache_dir = "${global_paths.cache_root}/ids"
    cfg.global_paths.assets_dir = str(tmp_path / "source" / "assets")

    cfg.data_structure.primary_dataset = "bindingdb"
    cfg.data_structure.filenames.raw.authoritative_dti = "bindingdb_interactions.csv"
    cfg.data_structure.filenames.raw.raw_tsv = "BindingDB_All.tsv"
    cfg.data_structure.filenames.processed.common.nodes_metadata = "nodes.csv"
    cfg.data_structure.filenames.processed.specific.graph_template = (
        "{prefix}_graph_{suffix}.csv"
    )
    cfg.data_structure.filenames.cache.features.template = (
        "{entity_type}/{model_name}/{authoritative_id}.pt"
    )
    cfg.data_structure.filenames.assets.uniprot_proteome_tsv = "proteome.tsv"

    cfg.dataset_collection.name = "baseline"
    cfg.data_params.name = "delivery"
    cfg.relations.name = "DPL_no_sim"
    cfg.training.coldstart.mode = "cold"
    cfg.runtime.force_restart = False
    return cfg


def test_path_roots_separate_sources_from_writable_outputs(tmp_path: Path):
    cfg = _path_config(tmp_path)

    assert get_path(cfg, "raw.raw_tsv") == (
        tmp_path / "source" / "bindingdb" / "raw" / "BindingDB_All.tsv"
    )
    assert get_path(cfg, "raw.authoritative_dti") == (
        tmp_path / "workspace" / "bindingdb" / "raw" / "bindingdb_interactions.csv"
    )
    assert get_path(cfg, "processed.common.nodes_metadata") == (
        tmp_path
        / "workspace"
        / "bindingdb"
        / "processed"
        / "baseline"
        / "delivery"
        / "common"
        / "nodes.csv"
    )

    graph_path_factory = get_path(cfg, "processed.specific.graph_template")
    assert callable(graph_path_factory)
    assert graph_path_factory(prefix="fold_1", suffix="train") == (
        tmp_path
        / "workspace"
        / "bindingdb"
        / "processed"
        / "baseline"
        / "delivery"
        / "experiments"
        / "DPL_no_sim-coldsplit"
        / "fold_1_graph_train.csv"
    )

    feature_path_factory = get_path(cfg, "cache.features.template")
    assert callable(feature_path_factory)
    assert feature_path_factory(
        entity_type="molecule", model_name="model", authoritative_id="123"
    ) == (tmp_path / "shared-cache" / "features" / "molecule" / "model" / "123.pt")
    assert get_path(cfg, "assets.uniprot_proteome_tsv") == (
        tmp_path / "source" / "assets" / "proteome.tsv"
    )


def test_default_roots_preserve_legacy_data_root_behavior(tmp_path: Path):
    cfg = _path_config(tmp_path)
    legacy_root = tmp_path / "legacy-data"
    cfg.global_paths.data_root = str(legacy_root)
    cfg.global_paths.source_root = "${global_paths.data_root}"
    cfg.global_paths.workspace_root = "${global_paths.data_root}"
    cfg.global_paths.cache_root = "${global_paths.workspace_root}/cache"
    cfg.global_paths.assets_dir = "${global_paths.source_root}/assets"

    assert get_path(cfg, "raw.raw_tsv") == (
        legacy_root / "bindingdb" / "raw" / "BindingDB_All.tsv"
    )
    assert get_path(cfg, "raw.authoritative_dti") == (
        legacy_root / "bindingdb" / "raw" / "bindingdb_interactions.csv"
    )
    assert get_path(cfg, "processed.common.nodes_metadata") == (
        legacy_root
        / "bindingdb"
        / "processed"
        / "baseline"
        / "delivery"
        / "common"
        / "nodes.csv"
    )


def test_directory_setup_does_not_create_source_directories(tmp_path: Path):
    cfg = _path_config(tmp_path)

    setup_dataset_directories(cfg)

    assert not Path(cfg.global_paths.source_root).exists()
    assert (Path(cfg.global_paths.workspace_root) / "bindingdb" / "raw").is_dir()
    assert (
        Path(cfg.global_paths.workspace_root)
        / "bindingdb"
        / "processed"
        / "baseline"
        / "delivery"
        / "common"
    ).is_dir()
    assert Path(cfg.global_paths.ids_cache_dir).is_dir()
