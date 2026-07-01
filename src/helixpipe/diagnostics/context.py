from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import pandas as pd

from helixpipe.typing import DiagnosticStage

if TYPE_CHECKING:
    from helixpipe.data_processing.services import IDMapper, InteractionStore
    from helixpipe.typing import AppConfig


@dataclass
class DiagnosticContext:
    """
    Input container for diagnostics.

    The preferred MVP entry is pipeline-native: finalized IDMapper plus
    InteractionStore. Artifact DataFrames are kept as a later/offline entry.
    """

    stage: DiagnosticStage
    config: Optional["AppConfig"] = None
    id_mapper: Optional["IDMapper"] = None
    relation_store: Optional["InteractionStore"] = None
    valid_entities_df: Optional[pd.DataFrame] = None
    nodes_df: Optional[pd.DataFrame] = None
    edges_df: Optional[pd.DataFrame] = None
    labels_df: Optional[pd.DataFrame] = None
    artifact_dir: Optional[Path] = None
    artifact_relative_dir: str = "assets"
    artifact_format: str = "png"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def relation_records_df(self) -> Optional[pd.DataFrame]:
        if self.relation_store is None:
            return None
        return self.relation_store.dataframe

    @property
    def has_native_inputs(self) -> bool:
        return self.has_native_node_inputs or self.has_native_relation_inputs

    @property
    def has_native_node_inputs(self) -> bool:
        return self.id_mapper is not None

    @property
    def has_native_relation_inputs(self) -> bool:
        return self.relation_store is not None
