from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from helixpipe.configs import FilteringConfig
from helixpipe.data_processing.services.capabilities.molecular_properties import (
    COL_CHECK_PAINS,
    COL_HBA,
    COL_HBD,
    COL_LOGP,
    COL_MW,
    COL_QED,
    COL_SA,
    SUFFIX_MAX,
    SUFFIX_MIN,
)

CriteriaColumn = str

MOLECULE_FILTER_NUMERIC_CRITERIA: tuple[CriteriaColumn, ...] = (
    COL_MW + SUFFIX_MIN,
    COL_MW + SUFFIX_MAX,
    COL_LOGP + SUFFIX_MIN,
    COL_LOGP + SUFFIX_MAX,
    COL_HBD + SUFFIX_MAX,
    COL_HBA + SUFFIX_MAX,
    COL_QED + SUFFIX_MIN,
    COL_SA + SUFFIX_MAX,
)
MOLECULE_FILTER_NUMERIC_CRITERIA_COLUMNS = list(MOLECULE_FILTER_NUMERIC_CRITERIA)


def build_molecule_filtering_criteria(
    index: pd.Index,
    filtering_cfg: Optional[FilteringConfig],
) -> pd.DataFrame:
    """把一个分子过滤策略展开成逐行 criteria。"""

    criteria = empty_molecule_filtering_criteria(index)
    if not molecule_filtering_enabled(filtering_cfg):
        return criteria

    _assign_range(criteria, COL_MW, filtering_cfg, "molecular_weight")
    _assign_range(criteria, COL_LOGP, filtering_cfg, "logp")
    _assign_max(criteria, COL_HBD, filtering_cfg, "h_bond_donors")
    _assign_max(criteria, COL_HBA, filtering_cfg, "h_bond_acceptors")
    _assign_min(criteria, COL_QED, filtering_cfg, "qed")
    _assign_max(criteria, COL_SA, filtering_cfg, "sa_score")
    criteria[COL_CHECK_PAINS] = bool(
        getattr(filtering_cfg, "apply_pains_filter", False)
    )
    return criteria


def empty_molecule_filtering_criteria(index: pd.Index) -> pd.DataFrame:
    """创建默认通过所有分子过滤条件的 criteria 表。"""

    criteria = pd.DataFrame(index=index)
    criteria[COL_MW + SUFFIX_MIN] = -np.inf
    criteria[COL_MW + SUFFIX_MAX] = np.inf
    criteria[COL_LOGP + SUFFIX_MIN] = -np.inf
    criteria[COL_LOGP + SUFFIX_MAX] = np.inf
    criteria[COL_HBD + SUFFIX_MAX] = np.inf
    criteria[COL_HBA + SUFFIX_MAX] = np.inf
    criteria[COL_QED + SUFFIX_MIN] = -np.inf
    criteria[COL_SA + SUFFIX_MAX] = np.inf
    criteria[MOLECULE_FILTER_NUMERIC_CRITERIA_COLUMNS] = criteria[
        MOLECULE_FILTER_NUMERIC_CRITERIA_COLUMNS
    ].astype(float)
    criteria[COL_CHECK_PAINS] = False
    return criteria


def relax_molecule_filtering_criteria(
    criteria: pd.DataFrame,
    filtering_cfg: Optional[FilteringConfig],
    mask: pd.Series,
) -> None:
    """用来源特定策略放宽已有 criteria。"""

    if mask.empty or not mask.any():
        return
    if not molecule_filtering_enabled(filtering_cfg):
        criteria.loc[mask, MOLECULE_FILTER_NUMERIC_CRITERIA_COLUMNS] = (
            empty_molecule_filtering_criteria(criteria.index)
            .loc[mask, MOLECULE_FILTER_NUMERIC_CRITERIA_COLUMNS]
            .to_numpy()
        )
        criteria.loc[mask, COL_CHECK_PAINS] = False
        return

    source_criteria = build_molecule_filtering_criteria(criteria.index, filtering_cfg)
    for column in (COL_MW + SUFFIX_MIN, COL_LOGP + SUFFIX_MIN, COL_QED + SUFFIX_MIN):
        criteria.loc[mask, column] = np.minimum(
            criteria.loc[mask, column], source_criteria.loc[mask, column]
        )
    for column in (
        COL_MW + SUFFIX_MAX,
        COL_LOGP + SUFFIX_MAX,
        COL_HBD + SUFFIX_MAX,
        COL_HBA + SUFFIX_MAX,
        COL_SA + SUFFIX_MAX,
    ):
        criteria.loc[mask, column] = np.maximum(
            criteria.loc[mask, column], source_criteria.loc[mask, column]
        )
    if not getattr(filtering_cfg, "apply_pains_filter", False):
        criteria.loc[mask, COL_CHECK_PAINS] = False


def molecule_filtering_enabled(filtering_cfg: Optional[FilteringConfig]) -> bool:
    return bool(filtering_cfg is not None and getattr(filtering_cfg, "enabled", False))


def _assign_range(
    criteria: pd.DataFrame,
    property_column: str,
    filtering_cfg: FilteringConfig,
    config_attr: str,
) -> None:
    _assign_min(criteria, property_column, filtering_cfg, config_attr)
    _assign_max(criteria, property_column, filtering_cfg, config_attr)


def _assign_min(
    criteria: pd.DataFrame,
    property_column: str,
    filtering_cfg: FilteringConfig,
    config_attr: str,
) -> None:
    value = _filter_value(filtering_cfg, config_attr, "min")
    if value is not None:
        criteria[property_column + SUFFIX_MIN] = float(value)


def _assign_max(
    criteria: pd.DataFrame,
    property_column: str,
    filtering_cfg: FilteringConfig,
    config_attr: str,
) -> None:
    value = _filter_value(filtering_cfg, config_attr, "max")
    if value is not None:
        criteria[property_column + SUFFIX_MAX] = float(value)


def _filter_value(
    filtering_cfg: FilteringConfig,
    config_attr: str,
    value_attr: str,
) -> Optional[float]:
    sub_cfg = getattr(filtering_cfg, config_attr, None)
    if sub_cfg is None:
        return None
    value = getattr(sub_cfg, value_attr, None)
    return None if value is None else float(value)
