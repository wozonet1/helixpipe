# 文件: src/helixpipe/data_processing/datasets/base_processor.py (最终流水线编排版)

import logging
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional, cast

import pandas as pd

import helixlib as hx
from helixpipe.configs import FilteringConfig
from helixpipe.data_processing.services.components.molecule_property_filtering import (
    build_molecule_filtering_criteria,
)
from helixpipe.typing import AppConfig
from helixpipe.utils import get_path

logger = logging.getLogger(__name__)

Phase = tuple[str, Callable[..., Any]]


class BaseProcessor(ABC):
    """
    【最终架构版 v2】数据处理器的抽象基类，使用模板方法和流水线编排风格。
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.verbose = config.runtime.verbose
        self.schema = self.config.data_structure.schema.internal.canonical_interaction
        # 1. 获取全局默认配置
        global_filter = config.data_params.filtering

        # 1. 获取类名 (e.g., "BindingdbProcessor")
        class_name = self.__class__.__name__

        # 2. 推断配置键名 (e.g., "bindingdb")
        #    移除 "Processor" 后缀并转小写
        if class_name.endswith("Processor"):
            param_key = class_name[:-9].lower()
        else:
            # 备用逻辑：如果是 TestWorker 等其他命名
            param_key = class_name.lower()

        # 3. 尝试从 data_params 中获取对应的字段
        #    config.data_params 是 DataParamsConfig 实例
        self.specific_params = getattr(config.data_params, param_key, None)
        self.source_name = param_key
        local_filter = cast(
            FilteringConfig, getattr(self.specific_params, "filtering", None)
        )
        # 3. 决策：局部优先，全局兜底
        self.filtering_cfg = local_filter if local_filter is not None else global_filter
        source = "LOCAL" if local_filter is not None else "GLOBAL"
        logger.info(f"--- [{class_name}] Initialized. Filtering Strategy: {source}.")
        logger.info(
            f"--- [{self.__class__.__name__}] Initialized (Verbose Level: {self.verbose}). ---"
        )

    # --- 模板方法 (Template Method) ---

    def process(self) -> pd.DataFrame:
        """
        不可覆盖的最终处理流程。它以流水线风格编排所有数据处理步骤。
        """
        output_target = get_path(self.config, "raw.authoritative_dti")
        if output_target.exists() and not self.config.runtime.force_restart:
            if self.verbose > 0:
                logger.info(
                    f"--> [Cache Hit] Loading processed data from: '{output_target.name}'"
                )
            return pd.read_csv(output_target)

        # --- 流水线定义 ---
        # 每个步骤都是一个元组 (step_name, step_function)
        pipeline: list[Phase] = [
            ("Load Raw Data", self._load_raw_data),
            ("Extract Relations", self._extract_relations),
            ("Standardize IDs", self._standardize_ids),
            ("Filter Data", self._filter_data),
            ("Finalize & Deduplicate Columns", self._finalize_columns),
        ]

        # --- 流水线执行 ---
        # 'data' 变量将在流水线中流动，其类型可能会变化
        data: Any = None

        for step_name, step_func in pipeline:
            if self.verbose > 0:
                logger.info(f"\n-> Entering Step: '{step_name}'...")
                if self.verbose > 1 and isinstance(
                    data, (pd.DataFrame, dict, list, set)
                ):
                    logger.info(f"  - Input size: {len(data)} items")

            # 执行步骤
            data = step_func(data) if data is not None else step_func()

            # 记录输出并检查是否为空
            if isinstance(data, pd.DataFrame):
                if self.verbose > 0:
                    logger.info(f"  - Output size: {len(data)} items")
                if data.empty:
                    logger.error(
                        f"  - Pipeline halted after step '{step_name}' because DataFrame became empty."
                    )
                    return pd.DataFrame()
            elif data is None or (isinstance(data, (dict, list, set)) and not data):
                logger.error(
                    f"  - Pipeline halted after step '{step_name}' because data became empty."
                )
                return pd.DataFrame()

        # 确保最终结果是DataFrame
        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                f"The pipeline should end with a pandas DataFrame, but got {type(data)}."
            )

        final_df = data

        # --- 保存与验证 ---
        logger.info(
            f"\n--> [{self.__class__.__name__}] Saving processed data to cache: '{output_target.name}'..."
        )
        hx.ensure_path_exists(output_target)
        final_df.to_csv(output_target, index=False)

        if self.verbose > 0:
            logger.info(
                f"--- [{self.__class__.__name__}] Final authoritative file is ready. ---"
            )
            expected_cols_subset = {
                self.schema.source_id,
                self.schema.source_type,
                self.schema.target_id,
                self.schema.target_type,
                self.schema.relation_type,
                self.schema.label,
            }
            assert expected_cols_subset.issubset(set(final_df.columns))

        return final_df

    # --- 子类需要实现的抽象方法 (现在带有输入参数签名) ---

    @abstractmethod
    def _load_raw_data(self) -> Any:
        """从磁盘加载特定格式的原始数据。"""
        raise NotImplementedError

    @abstractmethod
    def _extract_relations(self, raw_data: Any) -> pd.DataFrame:
        """从原始数据中解析并提取出关系DataFrame。"""
        raise NotImplementedError

    @abstractmethod
    def _standardize_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        """对DataFrame中的ID列进行标准化。"""
        raise NotImplementedError

    @abstractmethod
    def _filter_data(self, df: pd.DataFrame) -> Any:
        """应用data_params里的进行筛选"""
        raise NotImplementedError

    # --- Base类提供的通用、可复用的步骤 ---

    def _get_final_columns(self) -> list[str]:
        return [
            self.schema.source_id,
            self.schema.source_type,
            self.schema.target_id,
            self.schema.target_type,
            self.schema.relation_type,
            self.schema.label,
            self.schema.source_dataset,
            self.schema.raw_score,
        ]

    def _build_molecule_filtering_criteria(
        self,
        index: pd.Index,
        filtering_cfg: Optional[FilteringConfig] = None,
    ) -> pd.DataFrame:
        """把当前 processor 的分子过滤策略展开成 criteria 表。"""

        return build_molecule_filtering_criteria(
            index, filtering_cfg or self.filtering_cfg
        )

    def _smart_clean_id_column(self, series: pd.Series) -> pd.Series:
        """
        【新增】智能清洗 ID 列。
        策略：
        1. 尝试全量转数字。如果成功，转为 Int64。
        2. 如果失败（说明包含字符串），则仅将混入的 float 转为 int，保留字符串。
        """
        if series.empty:
            return series

        # 尝试将所有值转为数字，无法转换的变成 NaN
        numeric_series = pd.to_numeric(series, errors="coerce")

        # --- 情况 A: 纯数字 ID (如 PubChem CID) ---
        # 如果转换后没有新增 NaN (说明原始数据里全是数字，或者已经是数字字符串)
        # 注意：这里我们要排除原始数据本身就是 NaN 的情况
        original_notna_mask = series.notna()
        if numeric_series[original_notna_mask].notna().all():
            # 安全地转为 Int64 (支持 NaN 的整数)
            return numeric_series.astype("Int64")

        # --- 情况 B: 字符串 ID (如 UniProt) 或 混合脏数据 ---
        # 这种情况下，我们不能直接用 numeric_series，因为会丢失字符串 ID。
        # 我们使用 apply 做逐行清洗，虽然慢一点，但对于 ID 列的规模是可接受的，且最安全。
        def clean_single_value(val: Any) -> Any:
            if pd.isna(val):
                return val
            # 如果是浮点数 (123.0)，且是整数值，转为 int (123)
            if isinstance(val, float) and val.is_integer():
                return int(val)
            # 如果是字符串形式的浮点数 ("123.0")，也尝试转一下 (BindingDB 有时会有这种情况)
            if isinstance(val, str) and val.endswith(".0"):
                try:
                    return int(float(val))
                except ValueError:
                    return val.strip()
            # 其他情况 (普通字符串 "P12345")，去除首尾空格
            if isinstance(val, str):
                return val.strip()
            return val

        return cast(pd.Series, series.apply(clean_single_value))

    def _finalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.schema.label not in df.columns:
            df[self.schema.label] = 1

        # 盖章：标记每条交互的来源数据集
        df[self.schema.source_dataset] = self.source_name

        final_cols = self._get_final_columns()
        cols_to_keep = [col for col in final_cols if col in df.columns]
        final_df = df[cols_to_keep].copy()

        # 去重
        final_df.drop_duplicates(
            subset=[
                self.schema.source_id,
                self.schema.target_id,
                self.schema.relation_type,
            ],
            inplace=True,
            keep="first",
        )
        final_df = final_df.reset_index(drop=True)

        if not final_df.empty:
            # --- 【核心修复】调用智能清洗逻辑 ---
            # 对 source_id 和 target_id 应用清洗
            if self.schema.source_id in final_df.columns:
                final_df[self.schema.source_id] = self._smart_clean_id_column(
                    final_df[self.schema.source_id]
                )

            if self.schema.target_id in final_df.columns:
                final_df[self.schema.target_id] = self._smart_clean_id_column(
                    final_df[self.schema.target_id]
                )

            # 其他列的类型转换保持不变
            final_df[self.schema.source_type] = final_df[
                self.schema.source_type
            ].astype(str)
            final_df[self.schema.target_type] = final_df[
                self.schema.target_type
            ].astype(str)
            final_df[self.schema.relation_type] = final_df[
                self.schema.relation_type
            ].astype(str)
            final_df[self.schema.label] = pd.to_numeric(final_df[self.schema.label])

        return final_df
