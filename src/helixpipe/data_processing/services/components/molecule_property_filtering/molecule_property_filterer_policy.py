from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from helixpipe.configs import FilteringConfig
from helixpipe.data_processing.services.capabilities.criteria_evaluator import (
    CRITERION_FIELD,
    CRITERION_ID,
    CRITERION_OPERATOR,
    CRITERION_ROW_ID,
    CRITERION_VALUE,
    OP_GTE,
    OP_IS_FALSE,
    OP_LTE,
)
from helixpipe.data_processing.services.capabilities.molecular_properties import (
    COL_HBA,
    COL_HBD,
    COL_IS_PAINS,
    COL_LOGP,
    COL_MW,
    COL_QED,
    COL_SA,
)

CriteriaColumn = str

SUFFIX_MIN = "_min"
SUFFIX_MAX = "_max"
COL_CHECK_PAINS = "check_pains"

EVENT_CODE_MOLECULE_PROPERTY_CRITERIA_FAILED = "molecule_property_criteria_failed"

CRITERION_MW_MIN = "MW_below_min"
CRITERION_MW_MAX = "MW_above_max"
CRITERION_LOGP_MIN = "LogP_below_min"
CRITERION_LOGP_MAX = "LogP_above_max"
CRITERION_HBD_MAX = "HBD_above_max"
CRITERION_HBA_MAX = "HBA_above_max"
CRITERION_QED_MIN = "QED_below_min"
CRITERION_SA_MAX = "SA_Score_above_max"
CRITERION_IS_PAINS_FALSE = "is_pains"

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
    """把一个分子过滤策略展开成 evaluator 可机械执行的 long-form criteria。"""

    return compile_molecule_filtering_criteria(
        build_molecule_filtering_criteria_frame(index, filtering_cfg)
    )


def empty_molecule_filtering_criteria_frame(index: pd.Index) -> pd.DataFrame:
    """创建默认通过所有分子过滤条件的中间 criteria frame。"""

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
            empty_molecule_filtering_criteria_frame(criteria.index)
            .loc[mask, MOLECULE_FILTER_NUMERIC_CRITERIA_COLUMNS]
            .to_numpy()
        )
        criteria.loc[mask, COL_CHECK_PAINS] = False
        return

    source_criteria = build_molecule_filtering_criteria_frame(
        criteria.index, filtering_cfg
    )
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


def build_molecule_filtering_criteria_frame(
    index: pd.Index,
    filtering_cfg: Optional[FilteringConfig],
) -> pd.DataFrame:
    criteria = empty_molecule_filtering_criteria_frame(index)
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


def compile_molecule_filtering_criteria(criteria: pd.DataFrame) -> pd.DataFrame:
    """把 policy 中间 frame 编译为通用 evaluator 的 long-form criteria。"""

    rows = []
    for row_id, row in criteria.iterrows():
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_MW_MIN,
            field=COL_MW,
            operator=OP_GTE,
            value=row[COL_MW + SUFFIX_MIN],
        )
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_MW_MAX,
            field=COL_MW,
            operator=OP_LTE,
            value=row[COL_MW + SUFFIX_MAX],
        )
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_LOGP_MIN,
            field=COL_LOGP,
            operator=OP_GTE,
            value=row[COL_LOGP + SUFFIX_MIN],
        )
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_LOGP_MAX,
            field=COL_LOGP,
            operator=OP_LTE,
            value=row[COL_LOGP + SUFFIX_MAX],
        )
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_HBD_MAX,
            field=COL_HBD,
            operator=OP_LTE,
            value=row[COL_HBD + SUFFIX_MAX],
        )
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_HBA_MAX,
            field=COL_HBA,
            operator=OP_LTE,
            value=row[COL_HBA + SUFFIX_MAX],
        )
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_QED_MIN,
            field=COL_QED,
            operator=OP_GTE,
            value=row[COL_QED + SUFFIX_MIN],
        )
        _append_numeric_criterion(
            rows,
            row_id=row_id,
            criterion_id=CRITERION_SA_MAX,
            field=COL_SA,
            operator=OP_LTE,
            value=row[COL_SA + SUFFIX_MAX],
        )
        if bool(row[COL_CHECK_PAINS]):
            rows.append(
                {
                    CRITERION_ROW_ID: row_id,
                    CRITERION_ID: CRITERION_IS_PAINS_FALSE,
                    CRITERION_FIELD: COL_IS_PAINS,
                    CRITERION_OPERATOR: OP_IS_FALSE,
                    CRITERION_VALUE: None,
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            CRITERION_ROW_ID,
            CRITERION_ID,
            CRITERION_FIELD,
            CRITERION_OPERATOR,
            CRITERION_VALUE,
        ],
    )


def _append_numeric_criterion(
    rows: list[dict[str, object]],
    *,
    row_id: object,
    criterion_id: str,
    field: str,
    operator: str,
    value: object,
) -> None:
    if not np.isfinite(float(value)):
        return
    rows.append(
        {
            CRITERION_ROW_ID: row_id,
            CRITERION_ID: criterion_id,
            CRITERION_FIELD: field,
            CRITERION_OPERATOR: operator,
            CRITERION_VALUE: float(value),
        }
    )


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
