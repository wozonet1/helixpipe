import logging
from dataclasses import dataclass
from typing import Dict, Optional

import pandas as pd

from helixpipe.configs import AppConfig, FilteringConfig
from helixpipe.data_processing.services.capabilities.criteria_evaluator import (
    CRITERION_ROW_ID,
    CriteriaEvaluationResult,
    evaluate_criteria,
)
from helixpipe.data_processing.services.capabilities.molecular_properties import (
    calculate_molecular_properties,
)
from helixpipe.diagnostics import (
    AuditComponentContext,
    AuditComponentSummary,
    AuditPipelineContext,
)

from .molecule_property_filterer_policy import (
    EVENT_CODE_MOLECULE_PROPERTY_CRITERIA_FAILED,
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
    audit_summary: AuditComponentSummary


@dataclass(frozen=True)
class _MoleculePropertyFilterEvaluation:
    valid_mask: pd.Series
    evaluation_result: CriteriaEvaluationResult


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
            audit_summary=self._build_audit_summary(
                entities_df=entities_df,
                valid_mask=evaluation.valid_mask,
                evaluation_result=evaluation.evaluation_result,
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
            )

        props_df = calculate_molecular_properties(
            entities_df["structure"], self._config.runtime.cpus
        )

        valid_calc_indices = props_df.index
        n_dropped = len(entities_df) - len(valid_calc_indices)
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
        return _evaluate_molecule_property_filter(
            input_index=entities_df.index,
            props_df=props_df,
            criteria_df=criteria_df,
        )

    def _build_audit_summary(
        self,
        *,
        entities_df: pd.DataFrame,
        valid_mask: pd.Series,
        evaluation_result: CriteriaEvaluationResult,
    ) -> AuditComponentSummary:
        output_df = entities_df.loc[valid_mask].copy()
        rejected_df = entities_df.loc[~valid_mask].copy()
        failed_criteria_counts = dict(evaluation_result.failed_criteria_counts)
        if not rejected_df.empty:
            rejected_df["drop_reason"] = "failed_molecule_property_filter"
            rejected_df["failed_criteria"] = rejected_df.index.map(
                lambda row_id: evaluation_result.failed_criteria_by_row.get(
                    row_id, ["property_calculation_failed"]
                )
            )
            property_calc_failures = int(
                rejected_df["failed_criteria"]
                .apply(lambda criteria: criteria == ["property_calculation_failed"])
                .sum()
            )
            if property_calc_failures:
                failed_criteria_counts["property_calculation_failed"] = (
                    property_calc_failures
                )
        return self._audit_context.collect_filter_result(
            input_df=entities_df,
            output_df=output_df,
            rejected_df=rejected_df,
            group_by=_entity_audit_group_columns(entities_df),
            metadata={
                "entity_kind": "molecule",
                "filter_kind": "property",
                "event_type": "dropped",
                "event_code": EVENT_CODE_MOLECULE_PROPERTY_CRITERIA_FAILED,
                "failed_criteria_counts": failed_criteria_counts,
            },
        )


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

    props_df = calculate_molecular_properties(smiles_series, cpus=cpus)
    return _evaluate_molecule_property_filter(
        input_index=smiles_series.index,
        props_df=props_df,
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
    )


def _empty_filter_evaluation() -> _MoleculePropertyFilterEvaluation:
    empty_index = pd.Index([])
    return _MoleculePropertyFilterEvaluation(
        valid_mask=pd.Series(dtype=bool),
        evaluation_result=_empty_criteria_evaluation(empty_index),
    )


def _empty_criteria_evaluation(index: pd.Index) -> CriteriaEvaluationResult:
    return CriteriaEvaluationResult(
        passed_mask=pd.Series(True, index=index, dtype=bool),
        failed_criteria_by_row={},
        failed_criteria_counts={},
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
        relax_molecule_filtering_criteria(criteria, src_cfg, mask)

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


def _entity_audit_group_columns(entities_df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in ["entity_type", "source_dataset"]
        if column in entities_df.columns
    ]
