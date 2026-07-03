from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from helixpipe.diagnostics import AuditComponentContext, AuditComponentSummary
from helixpipe.typing import AppConfig, EntitySelectorConfig, InteractionSelectorConfig

from ...audit_helpers import audit_group_columns, concat_audit_frames, with_audit_split
from ...id_mapper import IDMapper
from ...interaction_store import InteractionStore


@dataclass(frozen=True)
class TaskRecordPartitionResult:
    evaluable_store: InteractionStore
    background_store: InteractionStore
    component_summary: AuditComponentSummary


class TaskRecordPartitioner:
    """Partition sampled task records into evaluable labels and background edges."""

    def __init__(
        self,
        *,
        config: AppConfig,
        store: InteractionStore,
        id_mapper: IDMapper,
        audit_context: AuditComponentContext,
    ) -> None:
        self.config = config
        self.store = store
        self.id_mapper = id_mapper
        self.audit_context = audit_context
        self.coldstart_cfg = config.training.coldstart

    def partition(self) -> TaskRecordPartitionResult:
        self._ensure_evaluation_scope()
        evaluation_scope = self.coldstart_cfg.evaluation_scope
        if evaluation_scope is None:
            raise RuntimeError("evaluation_scope is not specified")
        evaluable_store = self.store.query(evaluation_scope, self.id_mapper)
        background_store = self.store.difference(evaluable_store)
        return TaskRecordPartitionResult(
            evaluable_store=evaluable_store,
            background_store=background_store,
            component_summary=self._build_component_summary(
                evaluable_df=evaluable_store.dataframe,
                background_df=background_store.dataframe,
            ),
        )

    def _build_component_summary(
        self,
        *,
        evaluable_df: pd.DataFrame,
        background_df: pd.DataFrame,
    ) -> AuditComponentSummary:
        input_df = with_audit_split(self.store.dataframe, "sampled_record")
        output_df = concat_audit_frames(
            with_audit_split(evaluable_df, "evaluable"),
            with_audit_split(background_df, "background"),
        )
        rejected_df = pd.DataFrame()
        return self.audit_context.collect_filter_result(
            input_df=input_df,
            output_df=output_df,
            rejected_df=rejected_df,
            group_by=audit_group_columns(self.store._schema, input_df, output_df),
        )

    def _ensure_evaluation_scope(self) -> None:
        if self.coldstart_cfg.evaluation_scope is not None:
            return
        primary_dataset = self.config.data_structure.primary_dataset
        source_selector = EntitySelectorConfig(
            node_categories=["molecule"], from_sources=[primary_dataset]
        )
        target_selector = EntitySelectorConfig(
            node_categories=["protein"], from_sources=[primary_dataset]
        )
        self.coldstart_cfg.evaluation_scope = InteractionSelectorConfig(
            source_selector=source_selector,
            target_selector=target_selector,
            relation_types=None,
        )
