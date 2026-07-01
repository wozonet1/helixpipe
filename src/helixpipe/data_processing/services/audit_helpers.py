from __future__ import annotations

import pandas as pd


def audit_group_columns(schema: object, *frames: pd.DataFrame) -> list[str]:
    candidate_columns = [
        "split",
        getattr(schema, "source_dataset"),
        getattr(schema, "relation_type"),
    ]
    available_columns = set().union(*(set(frame.columns) for frame in frames))
    return [column for column in candidate_columns if column in available_columns]


def with_audit_split(dataframe: pd.DataFrame, split: str) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe.copy()
    result = dataframe.copy()
    result["split"] = split
    return result


def concat_audit_frames(*frames: pd.DataFrame) -> pd.DataFrame:
    non_empty_frames = [frame for frame in frames if not frame.empty]
    if non_empty_frames:
        return pd.concat(non_empty_frames, ignore_index=True)
    return frames[0].copy() if frames else pd.DataFrame()
