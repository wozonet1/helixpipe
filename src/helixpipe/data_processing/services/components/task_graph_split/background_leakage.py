from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from helixpipe.diagnostics import AuditComponentContext
from helixpipe.typing import AppConfig, AuthID

from ...interaction_store import InteractionStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BackgroundLeakageFilterResult:
    train_graph_background_store: InteractionStore
    dropped_count: int = 0


class BackgroundLeakageFilter:
    """Apply background-edge policy for a task-graph split."""

    def __init__(
        self,
        *,
        config: AppConfig,
        background_store: InteractionStore,
        seed: int,
        audit_context: AuditComponentContext,
    ) -> None:
        self.config = config
        self.background_store = background_store
        self.seed = seed
        self.audit_context = audit_context
        self.coldstart_cfg = config.training.coldstart
        self.is_cold_start = self.coldstart_cfg.mode == "cold"

    def filter(
        self, *, cold_start_entity_ids_auth: set[AuthID]
    ) -> BackgroundLeakageFilterResult:
        background_rejected_df = pd.DataFrame()
        background_store = self._from_empty()

        if len(self.background_store) > 0:
            if not self.is_cold_start or self.coldstart_cfg.strictness == "informed":
                background_store = self.background_store
            elif self.coldstart_cfg.strictness == "strict":
                bg_df = self.background_store.dataframe
                s_col, t_col = (
                    self.background_store._schema.source_id,
                    self.background_store._schema.target_id,
                )
                is_leaky = bg_df[s_col].isin(cold_start_entity_ids_auth) | bg_df[
                    t_col
                ].isin(cold_start_entity_ids_auth)
                safe_bg_df = bg_df[~is_leaky]
                background_rejected_df = bg_df[is_leaky].copy()
                if not background_rejected_df.empty:
                    background_rejected_df["drop_reason"] = "leaky_background_edge"
                if not safe_bg_df.empty:
                    background_store = InteractionStore._from_dataframe(
                        safe_bg_df, self.config
                    )
        else:
            logger.debug("No background interactions to process.")

        return BackgroundLeakageFilterResult(
            train_graph_background_store=background_store,
            dropped_count=len(background_rejected_df),
        )

    def _from_empty(self) -> InteractionStore:
        return InteractionStore._from_dataframe(pd.DataFrame(), self.config)
