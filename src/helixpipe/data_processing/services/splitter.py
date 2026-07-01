import logging
from dataclasses import dataclass
from typing import Iterator, Optional, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from helixpipe.diagnostics import AuditCollector, AuditComponentSummary
from helixpipe.typing import (
    AppConfig,
    EntitySelectorConfig,
    InteractionSelectorConfig,
    LogicID,
)

from .id_mapper import IDMapper
from .interaction_store import InteractionStore
from .selector_executor import SelectorExecutor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DataSplitFoldData:
    """One fold of split data emitted by DataSplitter.

    Fold identity is assigned by the pipeline step that consumes this data.
    """

    train_graph_store: "InteractionStore"
    train_labels_store: "InteractionStore"
    test_store: "InteractionStore"
    cold_start_entity_ids_logic: set[LogicID]


@dataclass(frozen=True)
class DataSplitFoldResult:
    """One fold result from the DataSplitter component."""

    data: DataSplitFoldData
    component_summaries: list[AuditComponentSummary]


@dataclass(frozen=True)
class EvaluableSplitResult:
    train_labels_store: "InteractionStore"
    test_store: "InteractionStore"
    cold_start_entity_ids_auth: set[str]
    component_summary: AuditComponentSummary


@dataclass(frozen=True)
class BackgroundSplitResult:
    train_graph_background_store: "InteractionStore"
    component_summary: AuditComponentSummary


class DataSplitter:
    """
    【V7 - "InteractionStore" 驱动版】
    一个智能的、由策略驱动的数据分区引擎。它消费InteractionStore对象，
    并为交叉验证的每个fold，产出划分好的InteractionStore子集。
    """

    def __init__(
        self,
        config: AppConfig,
        store: "InteractionStore",
        id_mapper: "IDMapper",
        executor: "SelectorExecutor",
        seed: int,
    ):
        """
        初始化DataSplitter，并执行核心的预处理步骤。
        """
        logger.info(
            "--- [DataSplitter V7] Initializing with InteractionStore and Executor..."
        )
        self.config = config
        self.store = store
        self.id_mapper = id_mapper
        self.executor = executor
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.coldstart_cfg = config.training.coldstart
        self.num_folds = config.training.k_folds
        self.is_cold_start = self.coldstart_cfg.mode == "cold"

        self._initialize_cold_start_scopes()

        self._evaluable_store, self._background_store = (
            self._presplit_by_evaluation_scope()
        )

        if self.is_cold_start:
            # 冷启动时，我们划分的是实体ID（权威ID）
            self._items_to_split: Union[list, pd.DataFrame] = sorted(
                list(self.executor.select_entities(self.coldstart_cfg.pool_scope))
            )
        else:
            # 热启动时，我们划分的是可评估的交互 DataFrame
            self._items_to_split = self._evaluable_store.dataframe

        self._iterator: Union[Iterator, None] = None
        logger.info(
            f"Splitter ready. Found {len(self._evaluable_store)} evaluable pairs and {len(self._background_store)} background pairs."
        )

    def _initialize_cold_start_scopes(self) -> None:
        """
        (私有) 检查并智能地修正 coldstart 配置中的 `pool_scope` 和 `evaluation_scope`。

        - 如果 pool_scope 未定义，默认为对“分子”元类型进行冷启动。
        - 如果 evaluation_scope 未定义，默认为评估“主角DTI”（即源自主要数据集的 drug-protein 交互）。
        """

        # --- 1. 修正 pool_scope (决定冷启动划分的对象) ---
        pool_scope = self.coldstart_cfg.pool_scope

        # 检查 pool_scope 是否为“空”的默认配置
        is_pool_scope_default = not (
            pool_scope.node_types
            or pool_scope.node_categories
            or pool_scope.from_sources
        )

        if is_pool_scope_default:  # 只有在交叉验证时才应用默认冷启动
            logger.info(
                "  - [DataSplitter] `pool_scope` is default. Auto-configuring for 'molecule' metatype cold-start."
            )
            # 直接修改传入的 config 对象
            self.coldstart_cfg.pool_scope.node_categories = ["molecule"]

        # --- 2. 修正 evaluation_scope (决定最终评估的交互) ---
        if self.coldstart_cfg.evaluation_scope is None:
            # a. 从配置中获取主数据集的名称
            try:
                primary_dataset = self.config.data_structure.primary_dataset
            except Exception:
                # 如果找不到主数据集名称，无法设定默认值，这是一个错误
                raise ValueError(
                    "`data_structure.primary_dataset` must be defined to set a default evaluation_scope."
                )

            logger.info(
                f"  - [DataSplitter] `evaluation_scope` is not defined. "
                f"Auto-configuring to evaluate 'protagonist DTI' from primary dataset '{primary_dataset}'."
            )

            # b. 创建默认的选择器
            # 默认源: 是 'molecule' 元类型，并且必须来自主数据集
            source_selector = EntitySelectorConfig(
                node_categories=["molecule"], from_sources=[primary_dataset]
            )
            # 默认目标: 是 'protein' 元类型，并且也必须来自主数据集
            target_selector = EntitySelectorConfig(
                node_categories=["protein"], from_sources=[primary_dataset]
            )

            # c. 组合成 InteractionSelectorConfig 并赋值
            self.coldstart_cfg.evaluation_scope = InteractionSelectorConfig(
                source_selector=source_selector,
                target_selector=target_selector,
                # 默认情况下，我们不按关系类型进行限制
                relation_types=None,
            )

    def _presplit_by_evaluation_scope(
        self,
    ) -> tuple["InteractionStore", "InteractionStore"]:
        """使用 store.query() 和 store.difference() 高效分流。"""
        logger.info("Pre-splitting pairs into 'evaluable' and 'background' sets...")
        evaluation_scope = self.coldstart_cfg.evaluation_scope
        if evaluation_scope is None:
            raise RuntimeError("evaluation_scope is not specified")
        logger.info(f"  - Using evaluation_scope: {evaluation_scope}")
        evaluable_store = self.store.query(evaluation_scope, self.id_mapper)
        background_store = self.store.difference(evaluable_store)
        return evaluable_store, background_store

    def _prepare_iterator(self) -> None:
        """根据 self.is_cold_start 的状态，初始化正确的sklearn迭代器。"""
        if self.num_folds <= 1 or len(self._items_to_split) == 0:
            self._iterator = iter([None])  # 单次运行或没有数据可分
            return

        if self.is_cold_start:
            # 冷启动：在实体列表上进行KFold
            if not isinstance(self._items_to_split, list):
                raise TypeError(
                    f"Cold-start mode requires a list of items to split, but got {type(self._items_to_split).__name__}"
                )
            kf = KFold(n_splits=self.num_folds, shuffle=True, random_state=self.seed)
            self._iterator = iter(kf.split(self._items_to_split))
        else:  # 热启动：在交互DataFrame上进行分层KFold
            if not isinstance(self._items_to_split, pd.DataFrame):
                raise TypeError(
                    f"Hot-start mode requires a DataFrame of interactions, but got {type(self._items_to_split).__name__}"
                )
            df = self._items_to_split
            # 使用 target 节点的权威ID作为分层依据
            y_stratify = df[self.store._schema.target_id]
            class_counts = y_stratify.value_counts()

            # 如果某个类别的样本数少于fold数，无法进行分层，回退到普通KFold
            if min(class_counts) < self.num_folds:
                logger.warning(
                    "Cannot use StratifiedKFold due to small class sizes. Falling back to KFold."
                )
                kf = KFold(
                    n_splits=self.num_folds, shuffle=True, random_state=self.seed
                )
                self._iterator = iter(kf.split(df))
            else:
                skf = StratifiedKFold(
                    n_splits=self.num_folds, shuffle=True, random_state=self.seed
                )
                self._iterator = iter(skf.split(df, y_stratify))

    def _split_data(self, split_result: tuple) -> DataSplitFoldResult:
        """
        【V2 - 极限调试版】
        执行实际的数据切分，操作InteractionStore对象，并打印详细的日志。
        """
        logger.debug("--- [_split_data] START ---")

        evaluable_result = self._split_evaluable_records(split_result)
        background_result = self._apply_background_policy(
            cold_start_entity_ids_auth=evaluable_result.cold_start_entity_ids_auth
        )

        final_test_store = evaluable_result.test_store
        final_train_labels_store = evaluable_result.train_labels_store

        train_graph_stores_to_concat = [final_train_labels_store]
        if len(background_result.train_graph_background_store) > 0:
            train_graph_stores_to_concat.append(
                background_result.train_graph_background_store
            )

        final_train_graph_store = InteractionStore.concat(
            train_graph_stores_to_concat, self.config
        )
        logger.debug(
            f"Final train_graph_store size after concatenation: {len(final_train_graph_store)}"
        )

        cold_start_entity_ids_logic = {
            self.id_mapper.auth_id_to_logic_id_map[auth_id]
            for auth_id in evaluable_result.cold_start_entity_ids_auth
            if auth_id in self.id_mapper.auth_id_to_logic_id_map
        }

        logger.debug("--- [_split_data] END ---")
        return DataSplitFoldResult(
            data=DataSplitFoldData(
                train_graph_store=final_train_graph_store,
                train_labels_store=final_train_labels_store,
                test_store=final_test_store,
                cold_start_entity_ids_logic=cold_start_entity_ids_logic,
            ),
            component_summaries=[
                evaluable_result.component_summary,
                background_result.component_summary,
            ],
        )

    def _split_evaluable_records(self, split_result: tuple) -> EvaluableSplitResult:
        train_eval_store: Optional[InteractionStore] = None
        test_store: Optional[InteractionStore] = None
        cold_start_entity_ids_auth: set[str] = set()

        evaluable_df = self._evaluable_store.dataframe
        logger.debug(f"Evaluable store contains {len(evaluable_df)} interactions.")

        if self.is_cold_start and isinstance(self._items_to_split, list):
            # --- 冷启动逻辑 ---
            logger.debug("Mode: Cold-Start")
            if self._items_to_split:
                if self.num_folds > 1 and split_result:
                    _, test_indices = split_result
                    test_entity_ids = {self._items_to_split[i] for i in test_indices}
                elif self.num_folds <= 1:
                    # 单次运行
                    train_entities, test_entities = train_test_split(
                        self._items_to_split,
                        test_size=self.coldstart_cfg.test_fraction,
                        random_state=self.seed,
                        shuffle=True,
                    )
                    test_entity_ids = set(test_entities)
                else:  # 交叉验证但 split_result 为 None
                    test_entity_ids = set()
            else:  # 没有可划分的实体
                test_entity_ids = set()

            cold_start_entity_ids_auth = test_entity_ids
            logger.debug(
                f"Identified {len(cold_start_entity_ids_auth)} cold-start auth IDs: {cold_start_entity_ids_auth if len(cold_start_entity_ids_auth) < 10 else '...'}"
            )

            if not evaluable_df.empty:
                s_col, t_col = (
                    self._evaluable_store._schema.source_id,
                    self._evaluable_store._schema.target_id,
                )
                is_in_test = evaluable_df[s_col].isin(test_entity_ids) | evaluable_df[
                    t_col
                ].isin(test_entity_ids)

                test_df = evaluable_df[is_in_test]
                train_eval_df = evaluable_df[~is_in_test]
            else:
                test_df = pd.DataFrame()
                train_eval_df = pd.DataFrame()

            test_store = InteractionStore._from_dataframe(test_df, self.config)
            train_eval_store = InteractionStore._from_dataframe(
                train_eval_df, self.config
            )
        elif isinstance(self._items_to_split, pd.DataFrame):
            # --- 热启动逻辑 ---
            logger.debug("Mode: Hot-Start")
            if self._items_to_split.empty:
                logger.debug("Items to split is empty. Returning all empty stores.")
                empty_df = pd.DataFrame()
                train_eval_store = self._from_empty()
                test_store = self._from_empty()
                component_summary = self._build_evaluable_split_component_summary(
                    train_label_df=empty_df,
                    test_label_df=empty_df,
                )
                return EvaluableSplitResult(
                    train_labels_store=train_eval_store,
                    test_store=test_store,
                    cold_start_entity_ids_auth=set(),
                    component_summary=component_summary,
                )

            if self.num_folds > 1 and split_result:
                train_indices, test_indices = split_result
                train_eval_df = self._items_to_split.iloc[train_indices]
                test_df = self._items_to_split.iloc[test_indices]
            else:  # 单次运行
                df = self._items_to_split
                y_stratify = df[self.store._schema.target_id]
                try:
                    train_eval_df, test_df = train_test_split(
                        df,
                        test_size=self.coldstart_cfg.test_fraction,
                        random_state=self.seed,
                        stratify=y_stratify,
                        shuffle=True,
                    )
                except ValueError:
                    logger.warning(
                        "Stratification failed in train_test_split. Falling back to random split."
                    )
                    train_eval_df, test_df = train_test_split(
                        df,
                        test_size=self.coldstart_cfg.test_fraction,
                        random_state=self.seed,
                        shuffle=True,
                    )

            test_store = InteractionStore._from_dataframe(test_df, self.config)
            train_eval_store = InteractionStore._from_dataframe(
                train_eval_df, self.config
            )
        if train_eval_store is None or test_store is None:
            raise RuntimeError("train_eval_store is None or test_store is None")
        logger.debug(
            f"Split results: train_eval_store size={len(train_eval_store)}, test_store size={len(test_store)}"
        )

        component_summary = self._build_evaluable_split_component_summary(
            train_label_df=train_eval_store.dataframe,
            test_label_df=test_store.dataframe,
        )
        return EvaluableSplitResult(
            train_labels_store=train_eval_store,
            test_store=test_store,
            cold_start_entity_ids_auth=cold_start_entity_ids_auth,
            component_summary=component_summary,
        )

    def _apply_background_policy(
        self, *, cold_start_entity_ids_auth: set[str]
    ) -> BackgroundSplitResult:
        background_output_df = pd.DataFrame()
        background_rejected_df = pd.DataFrame()
        background_store = self._from_empty()

        if len(self._background_store) > 0:
            logger.debug(
                f"Found {len(self._background_store)} background interactions to process."
            )

            if not self.is_cold_start:
                logger.debug(
                    "Hot-start mode: Adding all background interactions to train graph."
                )
                background_store = self._background_store
                background_output_df = self._background_store.dataframe

            elif self.coldstart_cfg.strictness == "informed":
                logger.debug(
                    "Cold-start 'informed' mode: Adding all background interactions to train graph."
                )
                background_store = self._background_store
                background_output_df = self._background_store.dataframe

            elif self.coldstart_cfg.strictness == "strict":
                logger.debug(
                    "Cold-start 'strict' mode: Filtering background interactions..."
                )
                bg_df = self._background_store.dataframe
                s_col, t_col = (
                    self._background_store._schema.source_id,
                    self._background_store._schema.target_id,
                )

                is_leaky = bg_df[s_col].isin(cold_start_entity_ids_auth) | bg_df[
                    t_col
                ].isin(cold_start_entity_ids_auth)
                safe_bg_df = bg_df[~is_leaky]
                background_output_df = safe_bg_df
                background_rejected_df = bg_df[is_leaky].copy()
                if not background_rejected_df.empty:
                    background_rejected_df["drop_reason"] = "leaky_background_edge"

                logger.debug(
                    f"Found {is_leaky.sum()} leaky interactions. Keeping {len(safe_bg_df)} safe background interactions."
                )

                if not safe_bg_df.empty:
                    background_store = InteractionStore._from_dataframe(
                        safe_bg_df, self.config
                    )
        else:
            logger.debug("No background interactions to process.")

        component_summary = self._build_background_policy_component_summary(
            background_output_df=background_output_df,
            background_rejected_df=background_rejected_df,
        )
        return BackgroundSplitResult(
            train_graph_background_store=background_store,
            component_summary=component_summary,
        )

    def __iter__(self) -> "DataSplitter":
        self._prepare_iterator()
        return self

    def __next__(
        self,
    ) -> DataSplitFoldResult:
        if self._iterator is None:
            raise RuntimeError(
                "Iterator has not been initialized. Did you forget to use this class in a for loop?"
            )
        try:
            split_result = next(self._iterator)
        except StopIteration:
            raise StopIteration

        split_data = self._split_data(split_result)

        logger.info(
            "[DataSplitter] "
            f"Train Graph: {len(split_data.data.train_graph_store)} edges | "
            f"Train Labels: {len(split_data.data.train_labels_store)} | "
            f"Test set: {len(split_data.data.test_store)}"
        )

        return split_data

    def _build_evaluable_split_component_summary(
        self,
        *,
        train_label_df: pd.DataFrame,
        test_label_df: pd.DataFrame,
    ) -> AuditComponentSummary:
        input_df = self._with_audit_split(self._evaluable_store.dataframe, "evaluable")
        output_df = self._concat_audit_frames(
            self._with_audit_split(train_label_df, "train_label"),
            self._with_audit_split(test_label_df, "test_label"),
        )
        rejected_df = pd.DataFrame()
        summary = AuditCollector.collect_filter_result(
            data_layer="task_graph",
            pipeline_step="split_records",
            component="DataSplitter.evaluable_label_split",
            input_df=input_df,
            output_df=output_df,
            rejected_df=rejected_df,
            group_by=self._audit_group_columns(input_df, output_df, rejected_df),
            max_samples=20,
            metadata={
                "mode": self.coldstart_cfg.mode,
                "random_seed": self.seed,
            },
        )
        return summary.component_summaries[0]

    def _build_background_policy_component_summary(
        self,
        *,
        background_output_df: pd.DataFrame,
        background_rejected_df: pd.DataFrame,
    ) -> AuditComponentSummary:
        input_df = self._with_audit_split(
            self._background_store.dataframe, "background"
        )
        output_df = self._with_audit_split(
            background_output_df, "train_graph_background"
        )
        rejected_df = self._with_audit_split(
            background_rejected_df, "dropped_background"
        )
        summary = AuditCollector.collect_filter_result(
            data_layer="task_graph",
            pipeline_step="split_records",
            component="DataSplitter.background_leakage_filter",
            input_df=input_df,
            output_df=output_df,
            rejected_df=rejected_df,
            group_by=self._audit_group_columns(input_df, output_df, rejected_df),
            max_samples=20,
            metadata={
                "mode": self.coldstart_cfg.mode,
                "strictness": self.coldstart_cfg.strictness,
                "random_seed": self.seed,
            },
        )
        return summary.component_summaries[0]

    def _audit_group_columns(self, *frames: pd.DataFrame) -> list[str]:
        schema = self.store._schema
        candidate_columns = [
            "split",
            schema.source_dataset,
            schema.relation_type,
        ]
        available_columns = set().union(*(set(frame.columns) for frame in frames))
        return [column for column in candidate_columns if column in available_columns]

    @staticmethod
    def _with_audit_split(dataframe: pd.DataFrame, split: str) -> pd.DataFrame:
        if dataframe.empty:
            return dataframe.copy()
        result = dataframe.copy()
        result["split"] = split
        return result

    @staticmethod
    def _concat_audit_frames(*frames: pd.DataFrame) -> pd.DataFrame:
        non_empty_frames = [frame for frame in frames if not frame.empty]
        if non_empty_frames:
            return pd.concat(non_empty_frames, ignore_index=True)
        return frames[0].copy() if frames else pd.DataFrame()

    def _from_empty(self) -> "InteractionStore":
        """(私有) 辅助函数，创建一个空的InteractionStore。"""
        return InteractionStore._from_dataframe(pd.DataFrame(), self.config)
