"""从已验证的 nodes.csv 恢复结构查询缓存。"""

from __future__ import annotations

import argparse
import os
import pickle
import tempfile
from pathlib import Path
from typing import TypeVar

import pandas as pd

K = TypeVar("K", int, str)

MOLECULE_TYPE_PATTERN = "molecule|drug|ligand"
REQUIRED_COLUMNS = {
    "node_type",
    "authoritative_id",
    "sequence_or_smiles",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从同一流水线配置的 nodes.csv 恢复增量结构缓存。"
    )
    parser.add_argument("--nodes", type=Path, required=True)
    parser.add_argument("--smiles-output", type=Path, required=True)
    parser.add_argument("--sequences-output", type=Path, required=True)
    return parser.parse_args()


def _atomic_pickle(path: Path, payload: dict[K, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _require_unique_mapping(
    frame: pd.DataFrame,
    *,
    key_transform: type[K],
    description: str,
) -> dict[K, str]:
    if frame.empty:
        raise ValueError(f"nodes.csv 中没有 {description} 记录。")
    if frame[["authoritative_id", "sequence_or_smiles"]].isna().any().any():
        raise ValueError(f"{description} 记录包含空 ID 或空结构。")

    # 先规范化键，再检查冲突，防止 001 和 1 在写入字典时静默覆盖。
    try:
        keys = frame["authoritative_id"].map(key_transform)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} 包含无法转换的权威 ID。") from error

    structures = frame["sequence_or_smiles"]
    conflicts = structures.groupby(keys).nunique().gt(1)
    if conflicts.any():
        samples = conflicts[conflicts].index.astype(str).tolist()[:5]
        raise ValueError(f"{description} ID 对应多个结构，例如：{samples}")
    return dict(zip(keys, structures))


def main() -> None:
    args = _parse_args()
    paths = {
        path.resolve()
        for path in (args.nodes, args.smiles_output, args.sequences_output)
    }
    if len(paths) != 3:
        raise ValueError("输入和两个缓存文件必须使用不同路径")
    nodes = pd.read_csv(args.nodes, dtype=str, keep_default_na=False).replace("", None)
    missing_columns = REQUIRED_COLUMNS - set(nodes.columns)
    if missing_columns:
        raise ValueError(f"nodes.csv 缺少列：{sorted(missing_columns)}")

    molecule_mask = nodes["node_type"].str.fullmatch(
        MOLECULE_TYPE_PATTERN,
        case=False,
        na=False,
    )
    protein_mask = nodes["node_type"].eq("protein")
    unsupported = nodes.loc[~(molecule_mask | protein_mask), "node_type"].unique()
    if len(unsupported):
        raise ValueError(f"nodes.csv 包含未知实体类型：{unsupported.tolist()}")

    smiles = _require_unique_mapping(
        nodes[molecule_mask],
        key_transform=int,
        description="分子",
    )
    sequences = _require_unique_mapping(
        nodes[protein_mask],
        key_transform=str,
        description="蛋白质",
    )

    _atomic_pickle(args.smiles_output, smiles)
    _atomic_pickle(args.sequences_output, sequences)
    print(f"已恢复 {len(smiles)} 个分子结构与 {len(sequences)} 个蛋白质序列。")


if __name__ == "__main__":
    main()
