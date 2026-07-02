# src/helixpipe/data_processing/services/entity_validator.py

import logging
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from helixpipe.configs import AppConfig, FilteringConfig
from helixpipe.configs.graph_ontology import node_types_by_category
from helixpipe.data_processing.services.capabilities.id_validation import (
    get_human_uniprot_whitelist,
    get_valid_pubchem_cids,
)

# 导入 filter.py 的计算和执行函数，以及常量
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
    apply_dynamic_filter,
    calculate_molecular_properties,
)
from helixpipe.data_processing.services.capabilities.structure_validation import (
    validate_protein_structure,
    validate_smiles_structure,
    validate_uniprot_accession,
)
from helixpipe.diagnostics import (
    AuditComponentContext,
    AuditComponentSummary,
    AuditPipelineContext,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EntityValidationData:
    valid_mask: pd.Series


@dataclass(frozen=True)
class EntityValidationComponentResult:
    data: EntityValidationData
    audit_summary: AuditComponentSummary


# ==============================================================================
# 1. 策略构建 (Policy Construction)
# ==============================================================================


def _compute_filtering_criteria(
    entities_subset: pd.DataFrame, config: AppConfig
) -> pd.DataFrame:
    """
    【核心逻辑】为每个实体动态计算其过滤标准。

    原则：来源感知放宽 (Source-Aware Relaxation)。
    1. 以全局配置为基准。
    2. 如果实体属于某个特定来源，且该来源配置更宽松，则放宽限制。

    Args:
        entities_subset: 包含 'source_dataset' 列的 DataFrame。
        config: 全局 AppConfig。

    Returns:
        pd.DataFrame: 包含动态阈值的 DataFrame (索引与输入对齐)。
    """
    # 1. 准备配置源
    #    这里假设 config.data_params 已经模块化
    # TODO: ISSUE-13 — 应使用反射或注册表自动发现 processor 的过滤配置，
    #       而非在此硬编码数据源名称。当前新增的 processor（如 StringProcessor）
    #       无法享受来源感知的放宽策略。
    source_configs: Dict[str, Optional[FilteringConfig]] = {
        "bindingdb": (
            getattr(config.data_params.bindingdb, "filtering", None)
            if config.data_params.bindingdb
            else None
        ),
        "brenda": (
            getattr(config.data_params.brenda, "filtering", None)
            if config.data_params.brenda
            else None
        ),
        "gtopdb": (
            getattr(config.data_params.gtopdb, "filtering", None)
            if config.data_params.gtopdb
            else None
        ),
        # "string": getattr(config.data_params.string, "filtering", None)
        # if config.data_params.string
        # else None,
        # 如果有新的 processor，需在此添加映射，或者通过反射自动获取
    }
    global_cfg = config.data_params.filtering

    # 2. 初始化标准 DataFrame
    criteria = pd.DataFrame(index=entities_subset.index)

    # --- 辅助函数：安全获取嵌套配置值 ---
    def get_val(
        cfg: FilteringConfig, attr: str, sub_attr: str, default: float
    ) -> float:
        if not cfg.enabled:
            return default
        sub_cfg = getattr(cfg, attr, None)
        return getattr(sub_cfg, sub_attr, default) if sub_cfg else default

    # --- 初始化：填充全局默认值 ---
    # 使用 +/- inf 作为无限制的默认值，方便后续取 min/max
    criteria[COL_MW + SUFFIX_MIN] = get_val(
        global_cfg, "molecular_weight", "min", -np.inf
    )
    criteria[COL_MW + SUFFIX_MAX] = get_val(
        global_cfg, "molecular_weight", "max", np.inf
    )

    criteria[COL_LOGP + SUFFIX_MIN] = get_val(global_cfg, "logp", "min", -np.inf)
    criteria[COL_LOGP + SUFFIX_MAX] = get_val(global_cfg, "logp", "max", np.inf)

    criteria[COL_HBD + SUFFIX_MAX] = get_val(global_cfg, "h_bond_donors", "max", np.inf)
    criteria[COL_HBA + SUFFIX_MAX] = get_val(
        global_cfg, "h_bond_acceptors", "max", np.inf
    )

    criteria[COL_QED + SUFFIX_MIN] = get_val(global_cfg, "qed", "min", -np.inf)
    criteria[COL_SA + SUFFIX_MAX] = get_val(global_cfg, "sa_score", "max", np.inf)

    numeric_criteria_columns = [
        COL_MW + SUFFIX_MIN,
        COL_MW + SUFFIX_MAX,
        COL_LOGP + SUFFIX_MIN,
        COL_LOGP + SUFFIX_MAX,
        COL_HBD + SUFFIX_MAX,
        COL_HBA + SUFFIX_MAX,
        COL_QED + SUFFIX_MIN,
        COL_SA + SUFFIX_MAX,
    ]
    criteria[numeric_criteria_columns] = criteria[numeric_criteria_columns].astype(
        float
    )

    # PAINS: 初始值取决于全局是否启用
    criteria[COL_CHECK_PAINS] = global_cfg.enabled and global_cfg.apply_pains_filter

    # 3. 动态放宽
    for src_name, src_cfg in source_configs.items():
        if src_cfg is None:
            continue

        # 找到属于该来源的所有行
        mask = entities_subset["source_dataset"].apply(lambda s: src_name in s)

        if not mask.any():
            continue

        if not src_cfg.enabled:
            # 如果该源禁用了过滤，则解除所有限制
            # 逻辑：取最宽松的边界。既然该源说"不过滤"，那么对于属于该源的实体，
            # 无论其他源（或全局配置）怎么说，我们都给予通过的“豁免权”。

            # 1. 范围限制 (Range Filters) -> 设为无限宽
            criteria.loc[mask, COL_MW + SUFFIX_MIN] = -np.inf
            criteria.loc[mask, COL_MW + SUFFIX_MAX] = np.inf

            criteria.loc[mask, COL_LOGP + SUFFIX_MIN] = -np.inf
            criteria.loc[mask, COL_LOGP + SUFFIX_MAX] = np.inf

            # 2. 上限限制 (Max Filters) -> 设为正无穷
            criteria.loc[mask, COL_HBD + SUFFIX_MAX] = np.inf
            criteria.loc[mask, COL_HBA + SUFFIX_MAX] = np.inf
            criteria.loc[mask, COL_SA + SUFFIX_MAX] = np.inf

            # 3. 下限限制 (Min Filters) -> 设为负无穷
            criteria.loc[mask, COL_QED + SUFFIX_MIN] = -np.inf

            # 4. 布尔检查 (Boolean Checks) -> 设为不检查
            criteria.loc[mask, COL_CHECK_PAINS] = False

            continue

        # 逻辑：取最宽松的边界
        # 最小值：取更小的 (np.minimum)
        criteria.loc[mask, COL_MW + SUFFIX_MIN] = np.minimum(
            criteria.loc[mask, COL_MW + SUFFIX_MIN],
            get_val(src_cfg, "molecular_weight", "min", -np.inf),
        )
        criteria.loc[mask, COL_LOGP + SUFFIX_MIN] = np.minimum(
            criteria.loc[mask, COL_LOGP + SUFFIX_MIN],
            get_val(src_cfg, "logp", "min", -np.inf),
        )
        criteria.loc[mask, COL_QED + SUFFIX_MIN] = np.minimum(
            criteria.loc[mask, COL_QED + SUFFIX_MIN],
            get_val(src_cfg, "qed", "min", -np.inf),
        )

        # 最大值：取更大的 (np.maximum)
        criteria.loc[mask, COL_MW + SUFFIX_MAX] = np.maximum(
            criteria.loc[mask, COL_MW + SUFFIX_MAX],
            get_val(src_cfg, "molecular_weight", "max", np.inf),
        )
        criteria.loc[mask, COL_LOGP + SUFFIX_MAX] = np.maximum(
            criteria.loc[mask, COL_LOGP + SUFFIX_MAX],
            get_val(src_cfg, "logp", "max", np.inf),
        )
        criteria.loc[mask, COL_HBD + SUFFIX_MAX] = np.maximum(
            criteria.loc[mask, COL_HBD + SUFFIX_MAX],
            get_val(src_cfg, "h_bond_donors", "max", np.inf),
        )
        criteria.loc[mask, COL_HBA + SUFFIX_MAX] = np.maximum(
            criteria.loc[mask, COL_HBA + SUFFIX_MAX],
            get_val(src_cfg, "h_bond_acceptors", "max", np.inf),
        )
        criteria.loc[mask, COL_SA + SUFFIX_MAX] = np.maximum(
            criteria.loc[mask, COL_SA + SUFFIX_MAX],
            get_val(src_cfg, "sa_score", "max", np.inf),
        )

        # PAINS: 如果该源不要求检查，则设为 False (逻辑与)
        if not src_cfg.apply_pains_filter:
            criteria.loc[mask, COL_CHECK_PAINS] = False

    return criteria


def _source_mentions(sources: object, source_name: str) -> bool:
    if isinstance(sources, (list, set, tuple, frozenset)):
        return source_name in sources
    if isinstance(sources, str):
        return source_name in sources.split("|")
    return False


def _filtering_enabled(filtering_cfg: Optional[FilteringConfig]) -> bool:
    return bool(filtering_cfg is not None and filtering_cfg.enabled)


def _requires_molecular_property_filtering(
    source_series: pd.Series, config: AppConfig
) -> bool:
    """Return True only when at least one applicable filtering policy is active."""
    if _filtering_enabled(config.data_params.filtering):
        return True

    source_configs: Dict[str, Optional[FilteringConfig]] = {
        "bindingdb": (
            getattr(config.data_params.bindingdb, "filtering", None)
            if config.data_params.bindingdb
            else None
        ),
        "brenda": (
            getattr(config.data_params.brenda, "filtering", None)
            if config.data_params.brenda
            else None
        ),
        "gtopdb": (
            getattr(config.data_params.gtopdb, "filtering", None)
            if config.data_params.gtopdb
            else None
        ),
    }
    for source_name, filtering_cfg in source_configs.items():
        if not _filtering_enabled(filtering_cfg):
            continue
        if source_series.apply(
            lambda sources: _source_mentions(sources, source_name)
        ).any():
            return True
    return False


# ==============================================================================
# 2. 分子校验逻辑 (Molecule Validation)
# ==============================================================================


def _validate_molecules(
    id_series: pd.Series,
    structure_series: pd.Series,
    source_series: pd.Series,
    config: AppConfig,
) -> pd.Series:
    """
    分子校验流水线：ID -> 结构 -> 属性计算 -> 动态过滤。
    """
    if id_series.empty:
        return pd.Series(dtype=bool)

    # 1. 基础校验 (ID 格式 & SMILES 语法)
    #    pd.to_numeric + astype('Int64') 将 2244.0 / "2244" / "2244.0" 统一为 Int64，
    #    与 get_valid_pubchem_cids 返回的 set[int] 类型一致，解决 BUG-06 的 float 漂移问题。
    valid_cids = get_valid_pubchem_cids(set(id_series), config)
    id_mask = pd.to_numeric(id_series, errors="coerce").astype("Int64").isin(valid_cids)

    canonical_smiles = validate_smiles_structure(structure_series)
    structure_mask = canonical_smiles.notna()

    pre_validated_mask = id_mask & structure_mask
    if not pre_validated_mask.any():
        return pd.Series(False, index=id_series.index, dtype=bool)

    # 2. 准备数据子集 (只计算基础校验通过的行)
    subset_indices = pre_validated_mask[pre_validated_mask].index
    smiles_subset = canonical_smiles[subset_indices]
    source_subset = source_series[subset_indices]

    if not _requires_molecular_property_filtering(source_subset, config):
        if config.runtime.verbose > 0:
            logger.info(
                "    - No active molecule property filters. Skipping RDKit property calculation."
            )
        return pre_validated_mask

    # 3. 计算分子属性 (调用 filter.py)
    props_df = calculate_molecular_properties(smiles_subset, config.runtime.cpus)

    # 注意：calculate_molecular_properties 可能会丢弃计算失败的行
    # 我们需要对齐索引
    valid_calc_indices = props_df.index
    n_dropped = len(smiles_subset) - len(valid_calc_indices)
    if n_dropped > 0:
        logger.warning(
            f"    - {n_dropped} molecules dropped due to failed property calculation (RDKit parse error or NaN result)."
        )

    # 4. 构建动态策略 (调用本地函数)
    #    只为计算成功的行构建策略
    criteria_df = _compute_filtering_criteria(
        pd.DataFrame({"source_dataset": source_subset[valid_calc_indices]}), config
    )

    # 5. 执行过滤 (调用 filter.py)
    #    props_df 和 criteria_df 索引已对齐
    passed_mask = apply_dynamic_filter(props_df, criteria_df)

    # 6. 组合最终掩码
    #    创建一个全 False 的掩码，只在 passed_mask 为 True 的位置设为 True
    final_mask = pd.Series(False, index=id_series.index, dtype=bool)
    # passed_mask[passed_mask] 得到的是值为 True 的那些索引
    final_mask.loc[passed_mask[passed_mask].index] = True

    return final_mask


class MoleculeEntityValidator:
    """Validate molecule-like entities and report molecule validation audit."""

    def __init__(
        self,
        config: AppConfig,
        audit_context: Optional[AuditComponentContext] = None,
    ) -> None:
        self._config = config
        self._audit_context = audit_context or AuditPipelineContext(
            data_layer="relation_record"
        ).for_step("validate_entities").for_component("MoleculeEntityValidator")

    def validate(self, entities_df: pd.DataFrame) -> EntityValidationComponentResult:
        valid_mask = _validate_molecules(
            id_series=entities_df["entity_id"],
            structure_series=entities_df["structure"],
            source_series=entities_df["source_dataset"],
            config=self._config,
        )
        return EntityValidationComponentResult(
            data=EntityValidationData(valid_mask=valid_mask),
            audit_summary=self._build_audit_summary(
                entities_df=entities_df,
                valid_mask=valid_mask,
            ),
        )

    def _build_audit_summary(
        self, *, entities_df: pd.DataFrame, valid_mask: pd.Series
    ) -> AuditComponentSummary:
        output_df = entities_df.loc[valid_mask].copy()
        rejected_df = entities_df.loc[~valid_mask].copy()
        if not rejected_df.empty:
            rejected_df["drop_reason"] = "failed_molecule_validation"
        return self._audit_context.collect_filter_result(
            input_df=entities_df,
            output_df=output_df,
            rejected_df=rejected_df,
            group_by=_entity_audit_group_columns(entities_df),
            metadata={"entity_kind": "molecule"},
        )


# ==============================================================================
# 3. 蛋白质校验逻辑 (Protein Validation)
# ==============================================================================


def _is_purely_string_source(sources: object) -> bool:
    """判断实体是否仅来自 STRING 数据源。"""
    if isinstance(sources, (list, set, frozenset)):
        return all(s == "stringdb" for s in sources)
    return False


def _validate_proteins(
    id_series: pd.Series,
    structure_series: pd.Series,
    source_series: pd.Series,
    config: AppConfig,
) -> pd.Series:
    """
    蛋白质校验流水线（来源感知分层过滤）：
    - 非 STRING 来源：严格白名单验证（reviewed human proteome）
    - 纯 STRING 来源：仅 UniProt ID 格式验证（STRING 9606 已由数据源保证人类蛋白）
    - 两组都经过序列结构字符集检查
    """
    if id_series.empty:
        return pd.Series(dtype=bool)

    df = pd.DataFrame(
        {
            "id": id_series,
            "structure": structure_series,
            "sources": source_series,
        }
    )

    # 分组：纯 STRING 来源 vs 其他
    is_string_only = df["sources"].apply(_is_purely_string_source)
    string_mask = is_string_only
    strict_mask = ~is_string_only

    # 初始化结果列
    df["id_is_valid"] = False

    # --- 非 STRING 蛋白：白名单验证 ---
    if strict_mask.any():
        strict_ids = set(df.loc[strict_mask, "id"])
        valid_pids = get_human_uniprot_whitelist(strict_ids, config)
        if not valid_pids:
            raise RuntimeError(
                "UniProt whitelist is empty after loading — the proteome TSV is missing or corrupt. "
                "Check data/assets/uniprotkb_proteome_UP000005640.tsv."
            )
        df.loc[strict_mask, "id_is_valid"] = df.loc[strict_mask, "id"].isin(valid_pids)

    # --- 纯 STRING 蛋白：仅格式验证 ---
    if string_mask.any():
        string_ids = set(df.loc[string_mask, "id"])
        valid_formatted = validate_uniprot_accession(string_ids)
        df.loc[string_mask, "id_is_valid"] = df.loc[string_mask, "id"].isin(
            valid_formatted
        )

    # --- 序列结构验证（两组都做）---
    df["structure_is_valid"] = validate_protein_structure(df["structure"])

    return df["id_is_valid"] & df["structure_is_valid"]


class ProteinEntityValidator:
    """Validate protein entities and report protein validation audit."""

    def __init__(
        self,
        config: AppConfig,
        audit_context: Optional[AuditComponentContext] = None,
    ) -> None:
        self._config = config
        self._audit_context = audit_context or AuditPipelineContext(
            data_layer="relation_record"
        ).for_step("validate_entities").for_component("ProteinEntityValidator")

    def validate(self, entities_df: pd.DataFrame) -> EntityValidationComponentResult:
        valid_mask = _validate_proteins(
            id_series=entities_df["entity_id"],
            structure_series=entities_df["structure"],
            source_series=entities_df["source_dataset"],
            config=self._config,
        )
        return EntityValidationComponentResult(
            data=EntityValidationData(valid_mask=valid_mask),
            audit_summary=self._build_audit_summary(
                entities_df=entities_df,
                valid_mask=valid_mask,
            ),
        )

    def _build_audit_summary(
        self, *, entities_df: pd.DataFrame, valid_mask: pd.Series
    ) -> AuditComponentSummary:
        output_df = entities_df.loc[valid_mask].copy()
        rejected_df = entities_df.loc[~valid_mask].copy()
        if not rejected_df.empty:
            rejected_df["drop_reason"] = "failed_protein_validation"
        return self._audit_context.collect_filter_result(
            input_df=entities_df,
            output_df=output_df,
            rejected_df=rejected_df,
            group_by=_entity_audit_group_columns(entities_df),
            metadata={"entity_kind": "protein"},
        )


def _entity_audit_group_columns(entities_df: pd.DataFrame) -> list[str]:
    return [
        column
        for column in ["entity_type", "source_dataset"]
        if column in entities_df.columns
    ]


# ==============================================================================
# 4. 主入口 (Main Entry Point)
# ==============================================================================


def validate_and_filter_entities(
    entities_df: pd.DataFrame, config: AppConfig
) -> pd.DataFrame:
    """
    中心化的实体校验与过滤服务入口。

    Args:
        entities_df: 包含 'entity_id', 'entity_type', 'structure', 'source_dataset' 的 DataFrame。
        config: 全局配置。

    Returns:
        pd.DataFrame: 过滤后的纯净 DataFrame。
    """
    if config.runtime.verbose > 0:
        logger.info(
            "\n--- [Entity Validator] Starting unified entity validation service... ---"
        )

    if entities_df.empty:
        return pd.DataFrame()

    validated_indices = []

    # --- 分子部分 ---
    molecule_types = node_types_by_category(config.knowledge_graph, "molecule")
    molecule_mask = entities_df["entity_type"].isin(molecule_types)

    # --- 蛋白质部分 ---
    protein_types = node_types_by_category(config.knowledge_graph, "protein")
    protein_mask = entities_df["entity_type"].isin(protein_types)
    _require_dti_entity_categories(molecule_mask, protein_mask)

    if config.runtime.verbose > 0:
        logger.info(f"  -> Validating {molecule_mask.sum()} molecule entities...")
    molecule_df = entities_df[molecule_mask]

    molecule_result = MoleculeEntityValidator(config=config).validate(molecule_df)
    valid_molecule_mask = molecule_result.data.valid_mask
    validated_indices.extend(valid_molecule_mask[valid_molecule_mask].index.tolist())

    if config.runtime.verbose > 0:
        logger.info(f"  -> Validating {protein_mask.sum()} protein entities...")

    protein_df = entities_df[protein_mask]

    protein_result = ProteinEntityValidator(config=config).validate(protein_df)
    valid_protein_mask = protein_result.data.valid_mask
    validated_indices.extend(valid_protein_mask[valid_protein_mask].index.tolist())

    # --- 重新组装 ---
    final_df = entities_df.loc[validated_indices].copy()

    if config.runtime.verbose > 0:
        logger.info(
            f"--- [Entity Validator] Complete. {len(final_df)} / {len(entities_df)} entities passed validation. ---"
        )

    return final_df


def _require_dti_entity_categories(
    molecule_mask: pd.Series, protein_mask: pd.Series
) -> None:
    missing_categories = []
    if not molecule_mask.any():
        missing_categories.append("molecule")
    if not protein_mask.any():
        missing_categories.append("protein")
    if missing_categories:
        missing = ", ".join(missing_categories)
        raise ValueError(
            "DTI entity validation requires both molecule and protein entity "
            f"categories; missing: {missing}. Use a dedicated pipeline for "
            "non-DTI graph compilation."
        )
