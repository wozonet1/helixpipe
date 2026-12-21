from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator, Optional, Union, cast

import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from helixpipe.diagnostics import AuditComponentContext
from helixpipe.typing import AppConfig, AuthID

from ...id_mapper import IDMapper
from ...interaction_store import InteractionStore
from ...selector_executor import SelectorExecutor

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvaluableLabelSplitResult:
    train_labels_store: InteractionStore
    test_store: InteractionStore
    cold_start_entity_ids_auth: set[AuthID]


class EvaluableLabelSplitter:
    """Split evaluable records into train/test labels for one task-graph fold."""

    def __init__(
        self,
        *,
        config: AppConfig,
        evaluable_store: InteractionStore,
        id_mapper: IDMapper,
        executor: SelectorExecutor,
        seed: int,
        audit_context: AuditComponentContext,
    ) -> None:
        self.config = config
        self.evaluable_store = evaluable_store
        self.id_mapper = id_mapper
        self.executor = executor
        self.seed = seed
        self.audit_context = audit_context
        self.coldstart_cfg = config.training.coldstart
        self.num_folds = config.training.k_folds
        self.is_cold_start = self.coldstart_cfg.mode == "cold"
        self._ensure_pool_scope()

        if self.is_cold_start:
            self._items_to_split: Union[list[AuthID], pd.DataFrame] = sorted(
                list(self.executor.select_entities(self.coldstart_cfg.pool_scope))
            )
        else:
            self._items_to_split = self.evaluable_store.dataframe
        self._iterator: Union[Iterator, None] = None
        self._resolved_split_contract: dict[str, object] = {
            "split_unit": "entity" if self.is_cold_start else "evaluable_relation",
            "assignment": "unresolved",
            "shuffle": True,
            "stratification": "none",
            "fallback": "none",
            "fallback_applied": False,
        }

    @property
    def resolved_split_contract(self) -> dict[str, object]:
        """返回本次数据上真正执行的机械划分策略。"""

        return dict(self._resolved_split_contract)

    def __iter__(self) -> "EvaluableLabelSplitter":
        self._prepare_iterator()
        return self

    def __next__(self) -> EvaluableLabelSplitResult:
        if self._iterator is None:
            raise RuntimeError(
                "Iterator has not been initialized. Did you forget to use this class in a for loop?"
            )
        split_result = next(self._iterator)
        return self.split(split_result)

    def split(self, split_result: tuple | None) -> EvaluableLabelSplitResult:
        train_eval_store: Optional[InteractionStore] = None
        test_store: Optional[InteractionStore] = None
        cold_start_entity_ids_auth: set[AuthID] = set()
        evaluable_df = self.evaluable_store.dataframe

        if self.is_cold_start and isinstance(self._items_to_split, list):
            test_entity_ids = self._cold_start_test_entities(split_result)
            cold_start_entity_ids_auth = test_entity_ids
            if not evaluable_df.empty:
                s_col, t_col = (
                    self.evaluable_store._schema.source_id,
                    self.evaluable_store._schema.target_id,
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
            if self._items_to_split.empty:
                train_eval_store = self._from_empty()
                test_store = self._from_empty()
            elif self.num_folds > 1 and split_result:
                train_indices, test_indices = split_result
                train_eval_df = self._items_to_split.iloc[train_indices]
                test_df = self._items_to_split.iloc[test_indices]
                test_store = InteractionStore._from_dataframe(test_df, self.config)
                train_eval_store = InteractionStore._from_dataframe(
                    train_eval_df, self.config
                )
            else:
                train_eval_df, test_df = self._train_test_split_interactions(
                    self._items_to_split
                )
                test_store = InteractionStore._from_dataframe(test_df, self.config)
                train_eval_store = InteractionStore._from_dataframe(
                    train_eval_df, self.config
                )

        if train_eval_store is None or test_store is None:
            raise RuntimeError("train_eval_store is None or test_store is None")

        return EvaluableLabelSplitResult(
            train_labels_store=train_eval_store,
            test_store=test_store,
            cold_start_entity_ids_auth=cold_start_entity_ids_auth,
        )

    def _prepare_iterator(self) -> None:
        if self.num_folds <= 1 or len(self._items_to_split) == 0:
            self._resolved_split_contract["assignment"] = (
                "empty" if len(self._items_to_split) == 0 else "holdout"
            )
            self._iterator = iter([None])
            return
        if self.is_cold_start:
            if not isinstance(self._items_to_split, list):
                raise TypeError(
                    f"Cold-start mode requires a list of items to split, but got {type(self._items_to_split).__name__}"
                )
            kf = KFold(n_splits=self.num_folds, shuffle=True, random_state=self.seed)
            self._resolved_split_contract["assignment"] = "k_fold"
            self._iterator = iter(kf.split(self._items_to_split))
            return
        if not isinstance(self._items_to_split, pd.DataFrame):
            raise TypeError(
                f"Hot-start mode requires a DataFrame of interactions, but got {type(self._items_to_split).__name__}"
            )
        df = self._items_to_split
        y_stratify = df[self.evaluable_store._schema.target_id]
        class_counts = y_stratify.value_counts()
        if min(class_counts) < self.num_folds:
            logger.warning(
                "Cannot use StratifiedKFold due to small class sizes. Falling back to KFold."
            )
            kf = KFold(n_splits=self.num_folds, shuffle=True, random_state=self.seed)
            self._resolved_split_contract.update(
                {
                    "assignment": "k_fold",
                    "stratification": "none",
                    "fallback": "unstratified_k_fold",
                    "fallback_applied": True,
                }
            )
            self._iterator = iter(kf.split(df))
        else:
            skf = StratifiedKFold(
                n_splits=self.num_folds, shuffle=True, random_state=self.seed
            )
            self._resolved_split_contract.update(
                {
                    "assignment": "k_fold",
                    "stratification": "target_entity",
                }
            )
            self._iterator = iter(skf.split(df, y_stratify))

    def _cold_start_test_entities(self, split_result: tuple | None) -> set[AuthID]:
        if not isinstance(self._items_to_split, list) or not self._items_to_split:
            return set()
        if self.num_folds > 1 and split_result:
            _, test_indices = split_result
            return {self._items_to_split[i] for i in test_indices}
        if self.num_folds <= 1:
            _, test_entities = train_test_split(
                self._items_to_split,
                test_size=self.coldstart_cfg.test_fraction,
                random_state=self.seed,
                shuffle=True,
            )
            return set(test_entities)
        return set()

    def _train_test_split_interactions(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        y_stratify = df[self.evaluable_store._schema.target_id]
        try:
            result = cast(
                tuple[pd.DataFrame, pd.DataFrame],
                train_test_split(
                    df,
                    test_size=self.coldstart_cfg.test_fraction,
                    random_state=self.seed,
                    stratify=y_stratify,
                    shuffle=True,
                ),
            )
            self._resolved_split_contract.update(
                {
                    "assignment": "holdout",
                    "stratification": "target_entity",
                }
            )
            return result
        except ValueError:
            logger.warning(
                "Stratification failed in train_test_split. Falling back to random split."
            )
            result = cast(
                tuple[pd.DataFrame, pd.DataFrame],
                train_test_split(
                    df,
                    test_size=self.coldstart_cfg.test_fraction,
                    random_state=self.seed,
                    shuffle=True,
                ),
            )
            self._resolved_split_contract.update(
                {
                    "assignment": "holdout",
                    "stratification": "none",
                    "fallback": "unstratified_holdout",
                    "fallback_applied": True,
                }
            )
            return result

    def _from_empty(self) -> InteractionStore:
        return InteractionStore._from_dataframe(pd.DataFrame(), self.config)

    def _ensure_pool_scope(self) -> None:
        pool_scope = self.coldstart_cfg.pool_scope
        is_pool_scope_default = not (
            pool_scope.node_types
            or pool_scope.node_categories
            or pool_scope.from_sources
        )
        if is_pool_scope_default:
            pool_scope.node_categories = ["molecule"]
