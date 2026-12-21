"""小型原子文件写入工具，避免中断时暴露半写产物。"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _temporary_path(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    os.close(fd)
    return Path(name)


def atomic_write_json(path: Path, payload: Any) -> None:
    """在目标目录写临时文件，再用原子 rename 发布 JSON。"""
    temporary = _temporary_path(path)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_dataframe(path: Path, dataframe: pd.DataFrame) -> None:
    """原子发布 CSV DataFrame。"""
    temporary = _temporary_path(path)
    try:
        dataframe.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_save_numpy(path: Path, array: np.ndarray) -> None:
    """原子发布 NPY 数组，并避免 ``np.save`` 自动追加后缀。"""
    temporary = _temporary_path(path)
    try:
        with temporary.open("wb") as handle:
            np.save(handle, array)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
