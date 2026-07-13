import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

from helixpipe.configs import AppConfig, FilteringConfig
from helixpipe.data_processing.services.capabilities.criteria_evaluator import (
    CRITERION_FIELD,
    CRITERION_ID,
    CRITERION_ROW_ID,
    CRITERION_VALUE,
    CriteriaEvaluationResult,
    evaluate_criteria,
)
from helixpipe.data_processing.services.capabilities.molecular_properties import (
    calculate_molecular_properties,
)
from helixpipe.diagnostics import (
    AuditComponentContext,
    AuditEvent,
    AuditFact,
    AuditPipelineContext,
)
from helixpipe.domain import entity_selector_from_row

from .molecule_property_filterer_policy import (
    EVENT_CODE_MOLECULE_PROPERTY_CALCULATION_FAILED,
    EVENT_CODE_MOLECULE_PROPERTY_CRITERIA_FAILED,
    POLICY_SOURCES,
    build_molecule_filtering_criteria_frame,
    compile_molecule_filtering_criteria,
    molecule_filtering_enabled,
    relax_molecule_filtering_criteria,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MoleculePropertyFilteringData:
    valid_mask: pd.Series


@dataclass(frozen=True)
class MoleculePropertyFilteringResult:
    data: MoleculePropertyFilteringData
    audit_facts: tuple[AuditFact, ...] = ()


@dataclass(frozen=True)
class _MoleculePropertyFilterEvaluation:
    valid_mask: pd.Series
    evaluation_result: CriteriaEvaluationResult
    properties_df: pd.DataFrame
    criteria_df: pd.DataFrame
    calculation_failure_codes_by_row: dict[Any, str]


class MoleculePropertyFilterer:
    """按当前编译策略过滤已通过基础校验的分子。"""

    def __init__(
        self,
        config: AppConfig,
        audit_context: Optional[AuditComponentContext] = None,
    ) -> None:
        self._config = config
        self._audit_context = audit_context or AuditPipelineContext(
            data_layer="relation_record"
        ).for_step("validate_entities").for_component("MoleculePropertyFilterer")

    def filter(self, entities_df: pd.DataFrame) -> MoleculePropertyFilteringResult:
        evaluation = self._filter_entities(entities_df)
        return MoleculePropertyFilteringResult(
            data=MoleculePropertyFilteringData(valid_mask=evaluation.valid_mask),
            audit_facts=self._build_audit_facts(
                entities_df=entities_df,
                evaluation=evaluation,
            ),
        )

    def _filter_entities(
        self, entities_df: pd.DataFrame
    ) -> _MoleculePropertyFilterEvaluation:
        if entities_df.empty:
            return _empty_filter_evaluation()

        source_series = entities_df["source_dataset"]
        if not _requires_molecular_property_filtering(source_series, self._config):
            if self._config.runtime.verbose > 0:
                logger.info(
                    "    - No active molecule property filters. Skipping RDKit property calculation."
                )
            return _MoleculePropertyFilterEvaluation(
                valid_mask=pd.Series(True, index=entities_df.index, dtype=bool),
                evaluation_result=_empty_criteria_evaluation(entities_df.index),
                properties_df=pd.DataFrame(),
                criteria_df=pd.DataFrame(),
                calculation_failure_codes_by_row={},
            )

        calculation_result = calculate_molecular_properties(
            entities_df["structure"], self._config.runtime.cpus
        )
        props_df = calculation_result.properties

        valid_calc_indices = props_df.index
        n_dropped = len(calculation_result.failure_codes_by_row)
        if n_dropped > 0:
            logger.warning(
                "    - %s molecules dropped due to failed property calculation "
                "(RDKit parse error or NaN result).",
                n_dropped,
            )

        criteria_df = _compute_filtering_criteria(
            pd.DataFrame(
                {"source_dataset": source_series.loc[valid_calc_indices]},
                index=valid_calc_indices,
            ),
            self._config,
        )
        evaluation = _evaluate_molecule_property_filter(
            input_index=entities_df.index,
            props_df=props_df,
            criteria_df=criteria_df,
        )
        return _MoleculePropertyFilterEvaluation(
            valid_mask=evaluation.valid_mask,
            evaluation_result=evaluation.evaluation_result,
            properties_df=props_df,
            criteria_df=criteria_df,
            calculation_failure_codes_by_row=calculation_result.failure_codes_by_row,
        )

    def _build_audit_facts(
        self,
        *,
        entities_df: pd.DataFrame,
        evaluation: _MoleculePropertyFilterEvaluation,
    ) -> tuple[AuditFact, ...]:
        facts: list[AuditFact] = []
        failed_criteria_by_row = (
            evaluation.evaluation_result.failed_criterion_ids_by_row
        )
        failed_criteria_lookup = _index_failed_criteria(
            criteria_df=evaluation.criteria_df,
            failed_criterion_ids_by_row=failed_criteria_by_row,
        )
        rejected_df = entities_df.loc[~evaluation.valid_mask]
        for row_id, row in rejected_df.iterrows():
            calculation_failure_code = evaluation.calculation_failure_codes_by_row.get(
                row_id
            )
            if calculation_failure_code is not None:
                event = AuditEvent(
                    event_type="dropped",
                    event_code=EVENT_CODE_MOLECULE_PROPERTY_CALCULATION_FAILED,
                    condition_code=calculation_failure_code,
                )
            else:
                failed_criterion_ids = failed_criteria_by_row.get(row_id, [])
                if not failed_criterion_ids:
                    raise RuntimeError(
                        "Molecule property filter rejected a row without a mechanical "
                        "calculation failure or failed criterion."
                    )
                event = AuditEvent(
                    event_type="dropped",
                    event_code=EVENT_CODE_MOLECULE_PROPERTY_CRITERIA_FAILED,
                    condition_code=_record_condition_code(failed_criterion_ids),
                    detail={
                        "failures": _criterion_failure_evidence(
                            row_id=row_id,
                            criterion_ids=failed_criterion_ids,
                            properties_df=evaluation.properties_df,
                            criteria_by_key=failed_criteria_lookup,
                        )
                    },
                )
            facts.append(
                self._audit_context.make_fact(
                    subject_selector=entity_selector_from_row(
                        row, self._config.knowledge_graph
                    ),
                    event=event,
                )
            )
        return tuple(facts)


def filter_molecules_by_properties(
    smiles_series: pd.Series,
    criteria: pd.DataFrame,
    cpus: int = 1,
) -> pd.Series:
    """
    过渡期 helper：为 processor-side action 编排属性计算和通用 criteria evaluator。

    长期 processor 应迁移到完整 component/action；这里暂时复用 component 模块内的
    编排逻辑，避免 molecular_properties capability 理解 criteria schema。
    """

    calculation_result = calculate_molecular_properties(smiles_series, cpus=cpus)
    return _evaluate_molecule_property_filter(
        input_index=smiles_series.index,
        props_df=calculation_result.properties,
        criteria_df=criteria,
    ).valid_mask


def _evaluate_molecule_property_filter(
    *,
    input_index: pd.Index,
    props_df: pd.DataFrame,
    criteria_df: pd.DataFrame,
) -> _MoleculePropertyFilterEvaluation:
    criteria_for_props = criteria_df[criteria_df[CRITERION_ROW_ID].isin(props_df.index)]
    evaluation_result = evaluate_criteria(props_df, criteria_for_props)

    final_mask = pd.Series(False, index=input_index, dtype=bool)
    passed_mask = evaluation_result.passed_mask
    final_mask.loc[passed_mask[passed_mask].index] = True
    return _MoleculePropertyFilterEvaluation(
        valid_mask=final_mask,
        evaluation_result=evaluation_result,
        properties_df=props_df,
        criteria_df=criteria_df,
        calculation_failure_codes_by_row={},
    )


def _empty_filter_evaluation() -> _MoleculePropertyFilterEvaluation:
    empty_index = pd.Index([])
    return _MoleculePropertyFilterEvaluation(
        valid_mask=pd.Series(dtype=bool),
        evaluation_result=_empty_criteria_evaluation(empty_index),
        properties_df=pd.DataFrame(),
        criteria_df=pd.DataFrame(),
        calculation_failure_codes_by_row={},
    )


def _empty_criteria_evaluation(index: pd.Index) -> CriteriaEvaluationResult:
    return CriteriaEvaluationResult(
        passed_mask=pd.Series(True, index=index, dtype=bool),
        failed_criterion_ids_by_row={},
    )


def _compute_filtering_criteria(
    entities_subset: pd.DataFrame, config: AppConfig
) -> pd.DataFrame:
    """
    为每个实体动态计算其过滤标准。

    来源特定配置只允许放宽全局限制；具体语义归属于 molecule property filter action。
    """
    source_configs = _source_filtering_configs(config)
    criteria = build_molecule_filtering_criteria_frame(
        entities_subset.index, config.data_params.filtering
    )

    for src_name, src_cfg in source_configs.items():
        mask = entities_subset["source_dataset"].apply(
            lambda sources: _source_mentions(sources, src_name)
        )
        relax_molecule_filtering_criteria(criteria, src_cfg, mask, source_name=src_name)

    return compile_molecule_filtering_criteria(criteria)


def _requires_molecular_property_filtering(
    source_series: pd.Series, config: AppConfig
) -> bool:
    """只要存在可应用的过滤策略，就需要执行分子属性计算。"""
    if molecule_filtering_enabled(config.data_params.filtering):
        return True

    for source_name, filtering_cfg in _source_filtering_configs(config).items():
        if not molecule_filtering_enabled(filtering_cfg):
            continue
        if source_series.apply(
            lambda sources: _source_mentions(sources, source_name)
        ).any():
            return True
    return False


def _source_mentions(sources: object, source_name: str) -> bool:
    if isinstance(sources, (list, set, tuple, frozenset)):
        return source_name in sources
    if isinstance(sources, str):
        return source_name in sources.split("|")
    return False


def _record_condition_code(failed_criteria: list[str]) -> Optional[str]:
    if len(failed_criteria) == 1:
        return failed_criteria[0]
    return None


def _index_failed_criteria(
    *,
    criteria_df: pd.DataFrame,
    failed_criterion_ids_by_row: dict[Any, list[str]],
) -> dict[tuple[Any, str], dict[str, Any]]:
    """只为实际失败的 criterion 建立 component-local evidence 索引。"""

    required_keys = {
        (row_id, criterion_id)
        for row_id, criterion_ids in failed_criterion_ids_by_row.items()
        for criterion_id in criterion_ids
    }
    criteria_by_key: dict[tuple[Any, str], dict[str, Any]] = {}
    for criterion_row in criteria_df.itertuples(index=False):
        key = (
            getattr(criterion_row, CRITERION_ROW_ID),
            str(getattr(criterion_row, CRITERION_ID)),
        )
        if key not in required_keys:
            continue
        if key in criteria_by_key:
            raise RuntimeError(
                "Compiled molecule criteria contain duplicate evidence for "
                f"row_id={key[0]!r}, criterion_id={key[1]!r}."
            )
        criteria_by_key[key] = {
            CRITERION_FIELD: getattr(criterion_row, CRITERION_FIELD),
            CRITERION_VALUE: getattr(criterion_row, CRITERION_VALUE),
            POLICY_SOURCES: getattr(criterion_row, POLICY_SOURCES),
        }

    missing_keys = required_keys - criteria_by_key.keys()
    if missing_keys:
        raise RuntimeError(
            "Compiled molecule criteria are missing failed evidence for "
            f"{missing_keys!r}."
        )
    return criteria_by_key


def _criterion_failure_evidence(
    *,
    row_id: object,
    criterion_ids: list[str],
    properties_df: pd.DataFrame,
    criteria_by_key: dict[tuple[Any, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for criterion_id in criterion_ids:
        criterion = criteria_by_key[(row_id, criterion_id)]
        field = str(criterion[CRITERION_FIELD])
        item: dict[str, Any] = {
            "code": criterion_id,
            "observed_value": _to_python_scalar(properties_df.at[row_id, field]),
            "policy_sources": list(criterion[POLICY_SOURCES]),
        }
        threshold = criterion[CRITERION_VALUE]
        if pd.notna(threshold):
            item["threshold"] = _to_python_scalar(threshold)
        evidence.append(item)
    return evidence


def _to_python_scalar(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _source_filtering_configs(config: AppConfig) -> Dict[str, FilteringConfig]:
    data_params = config.data_params
    items = (
        data_params.items()
        if hasattr(data_params, "items")
        else vars(data_params).items()
    )
    source_configs: Dict[str, FilteringConfig] = {}
    for source_name, source_params in items:
        if source_params is None or source_name == "filtering":
            continue
        try:
            filtering_cfg = getattr(source_params, "filtering", None)
        except (AttributeError, KeyError):
            continue
        if filtering_cfg is not None:
            source_configs[str(source_name)] = filtering_cfg
    return source_configs
