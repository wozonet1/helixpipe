import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from helixpipe.pipelines.compilation.materialization import (
    MaterializationRun,
    verify_artifacts,
)


def _config():
    return SimpleNamespace(
        training=SimpleNamespace(
            k_folds=1,
            name="test_training",
            protocol_id="cv1",
            coldstart=SimpleNamespace(mode="warm"),
        ),
        data_structure=SimpleNamespace(name="test_structure"),
        data_params=SimpleNamespace(name="test_params"),
        relations=SimpleNamespace(name="test_relations"),
        runtime=SimpleNamespace(seed=42),
    )


def _path_resolver(root: Path):
    common = root / "processed" / "common"
    experiment = root / "processed" / "experiments" / "test"

    def resolve(_config, key):
        if key == "processed.common.nodes_metadata":
            return common / "nodes.csv"
        if key == "processed.common.node_features":
            return common / "node_features.npy"
        if key == "processed.specific.graph_template":
            return lambda *, prefix, suffix: experiment / f"{prefix}_graph_{suffix}.csv"
        if key == "processed.specific.labels_template":
            return (
                lambda *, prefix, suffix: experiment / f"{prefix}_labels_{suffix}.csv"
            )
        raise AssertionError(key)

    return resolve


def test_failed_run_revokes_completion_manifest_and_leaves_failed_state(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "helixpipe.pipelines.compilation.materialization.get_path",
        _path_resolver(tmp_path),
    )
    run = MaterializationRun(_config(), [tmp_path / "nodes", tmp_path / "features"])
    run.output_dir.mkdir(parents=True, exist_ok=True)
    run.manifest_path.write_text("old manifest")

    with pytest.raises(ValueError, match="boom"):
        with run:
            raise ValueError("boom")

    assert not run.manifest_path.exists()
    state = json.loads(run.state_path.read_text())
    assert state == {
        "run_id": run.run_id,
        "status": "failed",
        "error_type": "ValueError",
    }


def test_successful_run_publishes_hash_bound_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "helixpipe.pipelines.compilation.materialization.get_path",
        _path_resolver(tmp_path),
    )
    run = MaterializationRun(_config(), [tmp_path / "nodes", tmp_path / "features"])
    run.bind_split_plan(
        {
            "split_records:fold_1": {
                "view_id": "fold_1",
                "fold_idx": 1,
                "fold_count": 1,
                "split_protocol": "cv1",
                "resolved_split_contract": {
                    "split_unit": "evaluable_relation",
                    "assignment": "holdout",
                    "stratification": "target_entity",
                },
            }
        }
    )

    with run:
        for artifact in run.artifacts:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(artifact.name.encode("utf-8"))

    manifest = json.loads(run.manifest_path.read_text())
    assert manifest["run_id"] == run.run_id
    assert len(manifest["artifacts"]) == 2
    assert all(len(record["sha256"]) == 64 for record in manifest["artifacts"])
    assert manifest["split_plan"]["value"]["protocol_id"] == "cv1"
    assert len(manifest["split_plan"]["sha256"]) == 64
    assert len(manifest["training_definition"]["sha256"]) == 64
    assert not run.state_path.exists()

    verify_artifacts(manifest, run.artifacts)
    for records in ([], manifest["artifacts"][:1], manifest["artifacts"] * 2):
        with pytest.raises(ValueError):
            verify_artifacts({**manifest, "artifacts": records}, run.artifacts)
    run.artifacts[0].write_bytes(b"wrong")
    with pytest.raises(ValueError, match="integrity"):
        verify_artifacts(manifest, run.artifacts)
