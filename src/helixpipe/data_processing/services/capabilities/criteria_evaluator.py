from dataclasses import dataclass
from typing import Any

import pandas as pd

CRITERION_ROW_ID = "row_id"
CRITERION_ID = "criterion_id"
CRITERION_FIELD = "field"
CRITERION_OPERATOR = "operator"
CRITERION_VALUE = "value"

OP_GTE = "gte"
OP_LTE = "lte"
OP_EQ = "eq"
OP_IS_TRUE = "is_true"
OP_IS_FALSE = "is_false"


@dataclass(frozen=True)
class CriteriaEvaluationResult:
    passed_mask: pd.Series
    failed_criteria_by_row: dict[Any, list[str]]
    failed_criteria_counts: dict[str, int]


def evaluate_criteria(
    facts: pd.DataFrame, criteria: pd.DataFrame
) -> CriteriaEvaluationResult:
    """
    机械评价 facts 是否满足 long-form criteria。

    本 capability 只理解字段、操作符和值，不理解分子属性、FilteringConfig 或业务
    reason。criterion_id 的业务解释由调用 component 负责。
    """

    if facts.empty:
        return CriteriaEvaluationResult(
            passed_mask=pd.Series(dtype=bool),
            failed_criteria_by_row={},
            failed_criteria_counts={},
        )

    passed_mask = pd.Series(True, index=facts.index, dtype=bool)
    failed_criteria_by_row: dict[Any, list[str]] = {}
    failed_criteria_counts: dict[str, int] = {}
    if criteria.empty:
        return CriteriaEvaluationResult(
            passed_mask=passed_mask,
            failed_criteria_by_row=failed_criteria_by_row,
            failed_criteria_counts=failed_criteria_counts,
        )

    _require_criteria_columns(criteria)
    missing_rows = set(criteria[CRITERION_ROW_ID]) - set(facts.index)
    if missing_rows:
        raise KeyError(
            f"Criteria reference rows missing from facts: {sorted(missing_rows)!r}"
        )

    for criterion in criteria.to_dict(orient="records"):
        row_id = criterion[CRITERION_ROW_ID]
        criterion_id = str(criterion[CRITERION_ID])
        field = str(criterion[CRITERION_FIELD])
        operator = str(criterion[CRITERION_OPERATOR])
        value = criterion.get(CRITERION_VALUE)
        actual = facts.at[row_id, field]

        if _criterion_passed(actual=actual, operator=operator, value=value):
            continue
        passed_mask.at[row_id] = False
        failed_criteria_by_row.setdefault(row_id, []).append(criterion_id)
        failed_criteria_counts[criterion_id] = (
            failed_criteria_counts.get(criterion_id, 0) + 1
        )

    return CriteriaEvaluationResult(
        passed_mask=passed_mask,
        failed_criteria_by_row=failed_criteria_by_row,
        failed_criteria_counts=failed_criteria_counts,
    )


def _require_criteria_columns(criteria: pd.DataFrame) -> None:
    required = {
        CRITERION_ROW_ID,
        CRITERION_ID,
        CRITERION_FIELD,
        CRITERION_OPERATOR,
        CRITERION_VALUE,
    }
    missing = required - set(criteria.columns)
    if missing:
        raise ValueError(f"Criteria table missing required columns: {sorted(missing)}")


def _criterion_passed(*, actual: Any, operator: str, value: Any) -> bool:
    if operator == OP_GTE:
        return bool(actual >= value)
    if operator == OP_LTE:
        return bool(actual <= value)
    if operator == OP_EQ:
        return bool(actual == value)
    if operator == OP_IS_TRUE:
        return bool(actual is True or actual == 1)
    if operator == OP_IS_FALSE:
        return bool(actual is False or actual == 0)
    raise ValueError(f"Unsupported criteria operator: {operator}")
