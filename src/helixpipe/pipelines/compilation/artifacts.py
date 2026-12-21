"""主编译流程声明的必需产物。"""

from pathlib import Path

from helixpipe.typing import AppConfig
from helixpipe.utils import get_path


def compilation_artifacts(config: AppConfig) -> list[Path]:
    graph_factory = get_path(config, "processed.specific.graph_template")
    labels_factory = get_path(config, "processed.specific.labels_template")
    feature_path = get_path(config, "processed.common.node_features")
    artifacts = [
        get_path(config, "processed.common.nodes_metadata"),
        feature_path,
        feature_path.parent / f"{feature_path.stem}_metadata.json",
    ]
    for fold_idx in range(1, config.training.k_folds + 1):
        prefix = f"fold_{fold_idx}"
        committed_path = graph_factory(prefix=prefix, suffix="committed_dti")
        artifacts.extend(
            [
                graph_factory(prefix=prefix, suffix="train"),
                committed_path,
                committed_path.with_name(f"{committed_path.stem}_entities.csv"),
                labels_factory(prefix=prefix, suffix="train"),
                labels_factory(prefix=prefix, suffix="test"),
            ]
        )
    return artifacts
