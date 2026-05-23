# 文件: src/helixpipe/data_processing/services/selector_executor.py (终极版 V4)

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from helixpipe.typing import (
        AuthID,
        EntitySelectorConfig,
        InteractionSelectorConfig,
        NodeProfile,
    )

    from .id_mapper import IDMapper

logger = logging.getLogger(__name__)


class SelectorExecutor:
    def __init__(self, id_mapper: IDMapper, verbose: bool = False) -> None:
        self.id_mapper = id_mapper
        self.verbose = verbose  # 保持 verbose 以便未来调试

    def get_interaction_match_mask(
        self,
        df: pd.DataFrame,
        selector: InteractionSelectorConfig,
        source_col: str,
        target_col: str,
        relation_col: str,
    ) -> pd.Series:
        """
        【V4 - 逻辑无懈可击版】
        """
        if df.empty:
            return pd.Series(dtype=bool)

        # 1. 关系类型过滤 (保持不变)
        final_mask = pd.Series(True, index=df.index)
        if selector.relation_types:
            final_mask &= df[relation_col].isin(selector.relation_types)

        if not final_mask.any():
            return final_mask

        # 2. 实体过滤
        if selector.source_selector or selector.target_selector:
            df_to_check = df[final_mask]
            if self.verbose:
                sample_s_id = df_to_check[source_col].iloc[0]
                sample_t_id = df_to_check[target_col].iloc[0]
                logger.debug(
                    f"  [DEBUG-PROBE] InteractionStore ID Samples: Source={sample_s_id} (type={type(sample_s_id)}), Target={sample_t_id} (type={type(sample_t_id)})"
                )
                # 检查 IDMapper 中是否存在
                s_profile = self.id_mapper.get_profile_by_auth_id(sample_s_id)
                logger.debug(
                    f"  [DEBUG-PROBE] IDMapper lookup for Source ID '{sample_s_id}': {s_profile}"
                )

                logger.debug(
                    f"  [DEBUG-PROBE] Current Selector Config: Source={selector.source_selector}, Target={selector.target_selector}"
                )

            # --- 正向匹配掩码 ---
            s_matches_s = self._get_entity_column_match_mask(
                df_to_check[source_col], selector.source_selector
            )
            t_matches_t = self._get_entity_column_match_mask(
                df_to_check[target_col], selector.target_selector
            )
            match_forward = s_matches_s & t_matches_t

            # --- 反向匹配掩码 ---
            s_matches_t = self._get_entity_column_match_mask(
                df_to_check[source_col], selector.target_selector
            )
            t_matches_s = self._get_entity_column_match_mask(
                df_to_check[target_col], selector.source_selector
            )
            match_backward = s_matches_t & t_matches_s

            # --- 【核心修正】将结果安全地写回主掩码 ---
            # 只有在子掩码为False的地方，才将主掩码更新为False
            final_mask.loc[match_forward.index] &= match_forward | match_backward
            logger.debug(
                f"  [DEBUG-PROBE] Forward matches: {match_forward.sum()}, Backward matches: {match_backward.sum()}"
            )
        return final_mask

    def _get_entity_column_match_mask(
        self, entity_id_column: pd.Series, selector: EntitySelectorConfig | None
    ) -> pd.Series:
        # 这个辅助方法已经是正确的，保持不变
        if selector is None or not any(selector.__dict__.values()):
            return pd.Series(True, index=entity_id_column.index)

        unique_ids = entity_id_column.dropna().unique()
        profile_cache = {}
        for auth_id in unique_ids:
            # 1. 尝试直接查找
            profile = self.id_mapper.get_profile_by_auth_id(auth_id)

            # 2. 如果没找到，且是浮点数（例如 123.0），尝试转为 int 查找
            if profile is None and isinstance(auth_id, float) and auth_id.is_integer():
                profile = self.id_mapper.get_profile_by_auth_id(int(auth_id))

            # 3. 如果没找到，且是字符串数字（例如 "123"），尝试转为 int 查找
            if profile is None and isinstance(auth_id, str) and auth_id.isdigit():
                profile = self.id_mapper.get_profile_by_auth_id(int(auth_id))

            profile_cache[auth_id] = profile
            if profile is None and self.verbose:
                logger.debug(
                    f"Failed to find profile for ID: {auth_id} (type: {type(auth_id)})"
                )
        match_map = {}
        for uid, profile in profile_cache.items():
            if profile is None:
                # 核心规则：如果一个实体没有元数据，它不可能匹配任何有具体要求的选择器。
                # 只有当选择器为空时，它才可能“通过”（返回True）。
                match_map[uid] = False
            else:
                # 只有在 profile 存在时，才调用纯净版的匹配函数
                match_map[uid] = self._entity_profile_matches_selector(
                    profile, selector
                )

        return entity_id_column.map(match_map).fillna(False)

    def _entity_profile_matches_selector(
        self, profile: NodeProfile, selector: EntitySelectorConfig
    ) -> bool:
        if selector.node_types and profile.node_type not in selector.node_types:
            return False
        if selector.node_categories:
            is_category_match = (
                self.id_mapper.is_molecule(profile.node_type)
                and "molecule" in selector.node_categories
            ) or (
                self.id_mapper.is_protein(profile.node_type)
                and "protein" in selector.node_categories
            )
            if not is_category_match:
                return False
        if selector.from_sources and profile.sources.isdisjoint(selector.from_sources):
            return False
        return True

    def select_entities(self, selector: EntitySelectorConfig | None) -> set[AuthID]:
        """
        根据实体选择器，从 IDMapper 中筛选出匹配的【权威ID】集合。
        """
        if self.verbose:
            logger.debug(
                f"--- [Executor] Starting select_entities with selector: {selector}"
            )

        # 1. 获取所有已编译为图节点的权威实体 ID 作为全集
        all_final_auth_ids = self.id_mapper.get_all_final_node_auth_ids()
        if not all_final_auth_ids:
            return set()

        # 2. 如果选择器为空，直接返回全集
        if selector is None or not any(selector.__dict__.values()):
            if self.verbose:
                logger.debug(
                    f"Selector is empty, returning all {len(all_final_auth_ids)} entities."
                )
            return set(all_final_auth_ids)

        # 3. 遍历全集，应用筛选逻辑
        matching_ids = set()
        for auth_id in all_final_auth_ids:
            # a. 获取元数据
            profile = self.id_mapper.get_profile_by_auth_id(auth_id)
            # [修改] 在这里处理 None
            if profile is None:
                continue  # 跳过后续的匹配
            # b. 调用我们已经测试过的、可靠的匹配函数
            if self._entity_profile_matches_selector(profile, selector):
                matching_ids.add(auth_id)

        if self.verbose:
            logger.debug(f"Found {len(matching_ids)} matching entities.")

        return matching_ids
