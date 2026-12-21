"""v1 producer materialization 完整性边界。

该模块只防止 partial overwrite 被误认成一次完整运行；它不是最终 Result schema。
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import IO, Any, Literal

from omegaconf import OmegaConf

from helixpipe.typing import AppConfig
from helixpipe.utils import get_path
from helixpipe.utils.atomic_io import atomic_write_json


class MaterializationRun:
    """为一轮 producer execution 持有互斥锁并发布 completion manifest。"""

    def __init__(self, config: AppConfig, artifacts: list[Path]) -> None:
        self.config = config
        self.artifacts = [path.resolve() for path in artifacts]
        if not self.artifacts or len(set(self.artifacts)) != len(self.artifacts):
            raise ValueError("Expected distinct artifact paths")
        self.run_id = uuid.uuid4().hex
        graph_factory = get_path(config, "processed.specific.graph_template")
        self.output_dir = graph_factory(prefix="fold_1", suffix="train").parent
        nodes_path = get_path(config, "processed.common.nodes_metadata")
        self.lock_path = nodes_path.parent.parent / ".materialization.lock"
        self.state_path = self.output_dir / "materialization_state.json"
        self.manifest_path = self.output_dir / "materialization_manifest.json"
        self._lock_handle: IO[str] | None = None
        self._split_plan: dict[str, Any] | None = None

    def bind_split_plan(self, step_overviews: dict[str, Any]) -> None:
        """将各 fold 已解析的协议策略绑定到本轮完整物化。"""

        folds = [
            {
                key: value[key]
                for key in (
                    "view_id",
                    "fold_idx",
                    "fold_count",
                    "split_protocol",
                    "random_seed",
                    "resolved_split_contract",
                )
                if key in value
            }
            for key, value in sorted(step_overviews.items())
            if key.startswith("split_records:")
        ]
        if not folds:
            raise ValueError("Cannot bind an empty split plan")
        protocol_ids = {fold["split_protocol"] for fold in folds}
        fold_counts = {fold["fold_count"] for fold in folds}
        if len(protocol_ids) != 1 or len(fold_counts) != 1:
            raise ValueError("Split fold metadata does not describe one coherent plan")
        fold_count = int(next(iter(fold_counts)))
        fold_indices = {int(fold["fold_idx"]) for fold in folds}
        if (
            len(folds) != fold_count
            or fold_count != self.config.training.k_folds
            or fold_indices != set(range(1, fold_count + 1))
        ):
            raise ValueError(
                "Split fold metadata is incomplete or has duplicate coordinates"
            )
        self._split_plan = {
            "protocol_id": next(iter(protocol_ids)),
            "fold_count": fold_count,
            "folds": folds,
        }

    def __enter__(self) -> "MaterializationRun":
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_handle = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self._lock_handle.close()
            self._lock_handle = None
            raise RuntimeError(
                f"Another materialization run holds {self.lock_path}"
            ) from exc

        self.manifest_path.unlink(missing_ok=True)
        atomic_write_json(
            self.state_path,
            {"run_id": self.run_id, "status": "in_progress"},
        )
        return self

    def __exit__(
        self, exc_type: Any, exc: BaseException | None, traceback: Any
    ) -> Literal[False]:
        try:
            if exc is None:
                try:
                    self._complete()
                except BaseException as completion_error:
                    atomic_write_json(
                        self.state_path,
                        {
                            "run_id": self.run_id,
                            "status": "failed",
                            "error_type": type(completion_error).__name__,
                        },
                    )
                    raise
            else:
                atomic_write_json(
                    self.state_path,
                    {
                        "run_id": self.run_id,
                        "status": "failed",
                        "error_type": type(exc).__name__,
                    },
                )
        finally:
            if self._lock_handle is not None:
                fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
                self._lock_handle.close()
                self._lock_handle = None
        return False

    def _complete(self) -> None:
        if self._split_plan is None:
            raise RuntimeError(
                "Cannot complete materialization without a bound split plan"
            )
        artifacts = self.artifacts
        missing = [path for path in artifacts if not path.is_file()]
        if missing:
            raise RuntimeError(
                "Cannot complete materialization; expected artifacts are missing: "
                + ", ".join(str(path) for path in missing)
            )

        common_root = Path(os.path.commonpath([str(path) for path in artifacts]))
        if common_root.is_file():
            common_root = common_root.parent
        records = []
        for path in artifacts:
            records.append(
                {
                    "path": path.relative_to(common_root).as_posix(),
                    "sha256": file_digest(path),
                    "size_bytes": path.stat().st_size,
                }
            )

        training_definition = _to_jsonable(self.config.training)
        training_digest = _canonical_sha256(training_definition)
        split_plan_digest = _canonical_sha256(self._split_plan)

        atomic_write_json(
            self.manifest_path,
            {
                "schema": "helixpipe.internal.materialization.v1",
                "run_id": self.run_id,
                "artifact_root": str(common_root),
                "coordinates": {
                    "data_structure": self.config.data_structure.name,
                    "data_params": self.config.data_params.name,
                    "relations": self.config.relations.name,
                    "training": self.config.training.name,
                    "seed": self.config.runtime.seed,
                },
                "training_definition": {
                    "sha256": training_digest,
                    "value": training_definition,
                },
                "split_plan": {
                    "sha256": split_plan_digest,
                    "value": self._split_plan,
                },
                "artifacts": records,
            },
        )
        self.state_path.unlink(missing_ok=True)


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifacts(manifest: dict[str, Any], expected: list[Path]) -> None:
    """只读取本次配置声明的文件，拒绝缺失、重复和指向其他运行目录的记录。"""
    root = Path(manifest["artifact_root"]).resolve()
    remaining = {path.resolve() for path in expected}
    for record in manifest["artifacts"]:
        relative = Path(record["path"])
        path = (root / relative).resolve()
        if relative.is_absolute() or root not in path.parents or path not in remaining:
            raise ValueError(f"Unexpected or duplicate artifact: {relative}")
        remaining.remove(path)
        if (
            path.stat().st_size != record["size_bytes"]
            or file_digest(path) != record["sha256"]
        ):
            raise ValueError(f"Artifact integrity mismatch: {path}")
    if remaining:
        raise ValueError(f"Missing manifest entries: {sorted(remaining)}")


def _to_jsonable(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    if is_dataclass(value):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "__dict__"):
        return _to_jsonable(vars(value))
    return value


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
