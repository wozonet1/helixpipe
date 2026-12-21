import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

import helixlib as hx
from helixpipe.utils import get_path
from helixpipe.utils.atomic_io import atomic_write_dataframe

if TYPE_CHECKING:
    from helixpipe.typing import AppConfig, AuthID

    from .id_mapper import IDMapper
    from .interaction_store import InteractionStore
    from .selector_executor import SelectorExecutor
logger = logging.getLogger(__name__)

AuthInteractionPair = tuple["AuthID", "AuthID"]


class LabelGenerator:
    """
    【V4 - 逻辑与I/O分离版】
    为一个Fold生成并持久化所有模型监督文件的服务。
    核心逻辑被封装在返回DataFrame的私有方法中，以便于独立测试。
    """

    def __init__(
        self,
        fold_idx: int,
        config: "AppConfig",
        id_mapper: "IDMapper",
        executor: "SelectorExecutor",
        global_positive_set: set[AuthInteractionPair],
    ):
        """
        在构造时，接收所有需要的服务和全局状态。
        """
        self.fold_idx = fold_idx
        self.config = config
        self.id_mapper = id_mapper
        self.executor = executor
        self.global_positive_set = global_positive_set
        self.rng = np.random.default_rng(config.runtime.seed + fold_idx)

        self.labels_schema = config.data_structure.schema.internal.labeled_edges_output
        self.labels_path_factory = get_path(
            config, "processed.specific.labels_template"
        )
        self.verbose = config.runtime.verbose

    def generate_and_save(
        self,
        train_labels_store: "InteractionStore",
        test_store: "InteractionStore",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        【编排器】调用核心逻辑方法创建DataFrame，并执行文件I/O操作。
        """
        if self.verbose > 0:
            logger.info(
                f"--- [LabelGenerator Fold {self.fold_idx}] Generating label files... ---"
            )

        # 1. 调用逻辑方法生成DataFrame
        train_df = self._prepare_labeled_df(train_labels_store, split_name="train")
        test_df = self._prepare_labeled_df(test_store, split_name="test")

        # 2. 执行文件写入
        train_labels_path = self.labels_path_factory(
            prefix=f"fold_{self.fold_idx}", suffix="train"
        )
        hx.ensure_path_exists(train_labels_path)
        atomic_write_dataframe(train_labels_path, train_df)
        if self.verbose > 0:
            logger.info(
                f"  - Saved {len(train_df)} labeled training pairs to '{train_labels_path.name}'."
            )

        test_labels_path = self.labels_path_factory(
            prefix=f"fold_{self.fold_idx}", suffix="test"
        )
        hx.ensure_path_exists(test_labels_path)
        atomic_write_dataframe(test_labels_path, test_df)
        if self.verbose > 0:
            pos_count = (test_df["label"] == 1).sum() if "label" in test_df else 0
            neg_count = len(test_df) - pos_count
            ratio = neg_count / pos_count if pos_count > 0 else 0
            logger.info(
                f"  - Saved {len(test_df)} labeled test pairs (1:{ratio:.1f} ratio) to '{test_labels_path.name}'."
            )
        return train_df, test_df

    def _prepare_train_df(self, train_labels_store: "InteractionStore") -> pd.DataFrame:
        """兼容旧调用；训练集现在也显式包含二分类标签。"""
        return self._prepare_labeled_df(train_labels_store, split_name="train")

    def _prepare_test_df(self, test_store: "InteractionStore") -> pd.DataFrame:
        """兼容旧调用；测试集与训练集使用相同的显式标签不变量。"""
        return self._prepare_labeled_df(test_store, split_name="test")

    def _prepare_labeled_df(
        self, store: "InteractionStore", *, split_name: str
    ) -> pd.DataFrame:
        """把一个正例 store 转为带显式正负标签的规范任务表。"""
        logger.debug("--- [_prepare_labeled_df:%s] START ---", split_name)
        if store is None or store.dataframe.empty:
            logger.warning(
                "%s store for fold %s is empty. Creating an empty labeled DataFrame.",
                split_name,
                self.fold_idx,
            )
            return pd.DataFrame(
                columns=[
                    self.labels_schema.source_node,
                    self.labels_schema.target_node,
                    self.labels_schema.label,
                ]
            )

        schema = self.config.data_structure.schema.internal.canonical_interaction
        positive_pairs_auth = [
            (row[schema.source_id], row[schema.target_id])
            for _, row in store.dataframe.iterrows()
        ]
        ratio = float(self.config.training.negative_sampling_ratio)
        if ratio < 0:
            raise ValueError("training.negative_sampling_ratio must be non-negative")
        negative_count = int(round(len(positive_pairs_auth) * ratio))
        negative_pairs_auth = self._perform_negative_sampling(negative_count)

        pos_df = pd.DataFrame(positive_pairs_auth, columns=["s_id", "t_id"])
        pos_df["label"] = 1
        neg_df = pd.DataFrame(negative_pairs_auth, columns=["s_id", "t_id"])
        neg_df["label"] = 0
        logger.debug(
            f"Positive samples DF shape: {pos_df.shape}, Negative samples DF shape: {neg_df.shape}"
        )

        labeled_df_auth = pd.concat([pos_df, neg_df], ignore_index=True)

        labeled_df_auth["source"] = labeled_df_auth["s_id"].map(
            self.id_mapper.auth_id_to_logic_id_map
        )
        labeled_df_auth["target"] = labeled_df_auth["t_id"].map(
            self.id_mapper.auth_id_to_logic_id_map
        )

        missing_mapping = labeled_df_auth[
            labeled_df_auth[["source", "target"]].isna().any(axis=1)
        ]
        if not missing_mapping.empty:
            raise RuntimeError(
                f"{split_name} labels contain authoritative IDs missing from IDMapper"
            )
        final_df = labeled_df_auth[["source", "target", "label"]].astype(int)
        logger.debug(
            f"Final DataFrame after mapping and cleaning (shape: {final_df.shape})"
        )

        if final_df.empty:
            logger.warning("Final test DataFrame is empty after mapping and cleaning.")
            return final_df

        final_df_shuffled = final_df.iloc[
            self.rng.permutation(len(final_df))
        ].reset_index(drop=True)
        logger.debug(
            "Prepared %s DataFrame with shape %s", split_name, final_df_shuffled.shape
        )
        return final_df_shuffled

    def _perform_negative_sampling(
        self, num_to_sample: int
    ) -> list[AuthInteractionPair]:
        """
        (私有) 执行配置驱动的负采样，返回权威ID对列表。
        """
        # ... (此方法的代码与我们之前确定的版本完全一致，无需修改) ...
        # (为了完整性，这里粘贴一份)
        if num_to_sample == 0:
            return []

        logger.debug("  - Performing negative sampling...")

        neg_sampling_scope = self.config.training.coldstart.evaluation_scope

        if neg_sampling_scope is None:
            raise RuntimeError("evaluation_scope is not specified")

        source_pool_auth = self.executor.select_entities(
            neg_sampling_scope.source_selector
        )
        target_pool_auth = self.executor.select_entities(
            neg_sampling_scope.target_selector
        )

        if not source_pool_auth or not target_pool_auth:
            raise RuntimeError("Negative sampling pools are empty")

        negative_pairs_auth: set[AuthInteractionPair] = set()
        source_list = sorted(source_pool_auth, key=str)
        target_list = sorted(target_pool_auth, key=str)

        source_set = set(source_list)
        target_set = set(target_list)
        excluded: set[AuthInteractionPair] = set()
        for left, right in self.global_positive_set:
            if left in source_set and right in target_set:
                excluded.add((left, right))
            if right in source_set and left in target_set:
                excluded.add((right, left))
        capacity = len(source_list) * len(target_list) - len(excluded)
        if num_to_sample > capacity:
            raise RuntimeError(
                f"Requested {num_to_sample} unique negatives, but only {capacity} "
                "valid pairs exist in the declared pools"
            )

        max_tries = max(1_000, num_to_sample * 100)
        tries = 0
        while len(negative_pairs_auth) < num_to_sample and tries < max_tries:
            source_id = source_list[int(self.rng.integers(len(source_list)))]
            target_id = target_list[int(self.rng.integers(len(target_list)))]

            # 使用全局正样本集合进行碰撞检查 (需要检查两个方向，因为集合是无向的)
            if (source_id, target_id) not in self.global_positive_set and (
                target_id,
                source_id,
            ) not in self.global_positive_set:
                negative_pairs_auth.add((source_id, target_id))

            tries += 1

        if len(negative_pairs_auth) < num_to_sample:
            for source_id in source_list:
                for target_id in target_list:
                    pair = (source_id, target_id)
                    if pair in excluded:
                        continue
                    negative_pairs_auth.add(pair)
                    if len(negative_pairs_auth) == num_to_sample:
                        break
                if len(negative_pairs_auth) == num_to_sample:
                    break

        if len(negative_pairs_auth) != num_to_sample:
            raise RuntimeError(
                f"Could only generate {len(negative_pairs_auth)} / {num_to_sample} "
                "unique negative samples"
            )

        logger.debug(
            f"    - Successfully generated {len(negative_pairs_auth)} negative samples."
        )
        return sorted(
            negative_pairs_auth, key=lambda pair: (str(pair[0]), str(pair[1]))
        )
