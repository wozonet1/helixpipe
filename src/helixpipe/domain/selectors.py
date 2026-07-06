from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Union

import pandas as pd

from helixpipe.configs.graph_ontology import node_types_by_category
from helixpipe.typing import BaseRelation, NodeCategory, NodeType, SourceDataset

SubjectSelector = Union["EntitySelector", "RelationSelector"]


def _normalize_selector_values(values: Any) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        return (values,) if values else ()
    if isinstance(values, (list, tuple, set, frozenset, pd.Index)):
        return tuple(str(value) for value in values if pd.notna(value))
    if pd.isna(values):
        return ()
    return (str(values),)


@dataclass(frozen=True)
class EntitySelector:
    """描述实体 record 的领域 subject selector。"""

    auth_ids: tuple[str, ...] = field(default_factory=tuple)
    node_types: tuple[NodeType, ...] = field(default_factory=tuple)
    node_categories: tuple[NodeCategory, ...] = field(default_factory=tuple)
    sources: tuple[SourceDataset, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "auth_ids", _normalize_selector_values(self.auth_ids))
        object.__setattr__(
            self, "node_types", _normalize_selector_values(self.node_types)
        )
        object.__setattr__(
            self, "node_categories", _normalize_selector_values(self.node_categories)
        )
        object.__setattr__(self, "sources", _normalize_selector_values(self.sources))

    def to_dict(self) -> dict[str, Any]:
        return {
            "selector_kind": "entity",
            "auth_ids": list(self.auth_ids),
            "node_types": list(self.node_types),
            "node_categories": list(self.node_categories),
            "sources": list(self.sources),
        }


def entity_selector_from_row(row: pd.Series, knowledge_graph: Any) -> EntitySelector:
    """从 entity record row 和 graph ontology 构造领域 selector。"""

    node_types = _row_values(row, "entity_type")
    return EntitySelector(
        auth_ids=_row_values(row, "entity_id"),
        node_types=node_types,
        node_categories=node_categories_for_types(node_types, knowledge_graph),
        sources=_row_values(row, "source_dataset"),
    )


def node_categories_for_types(
    node_types: tuple[str, ...], knowledge_graph: Any
) -> tuple[str, ...]:
    """按 graph ontology 将 node types 编译为 node categories。"""

    node_ontology = getattr(knowledge_graph, "node_ontology", None) or {}
    categories: list[str] = []
    for node_type in node_types:
        node_def = node_ontology.get(node_type)
        category = (
            node_def.get("category")
            if isinstance(node_def, dict)
            else getattr(node_def, "category", None)
        )
        if category is not None:
            categories.append(str(category))
    if categories:
        return tuple(dict.fromkeys(categories))
    for category in ("molecule", "protein", "gene", "disease"):
        registered_node_types = node_types_by_category(knowledge_graph, category)
        if set(node_types).intersection(registered_node_types):
            categories.append(category)
    return tuple(dict.fromkeys(categories))


def _row_values(row: pd.Series, column: str) -> tuple[str, ...]:
    if column not in row:
        return ()
    value = row[column]
    if isinstance(value, str):
        return (value,) if value else ()
    if isinstance(value, (list, set, tuple, frozenset)):
        return tuple(str(item) for item in value if pd.notna(item))
    if pd.isna(value):
        return ()
    return (str(value),)


@dataclass(frozen=True)
class RelationSelector:
    """描述关系 record 的领域 subject selector。"""

    source: EntitySelector
    target: EntitySelector
    relation_types: tuple[BaseRelation, ...] = field(default_factory=tuple)
    sources: tuple[SourceDataset, ...] = field(default_factory=tuple)
    directed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "relation_types", _normalize_selector_values(self.relation_types)
        )
        object.__setattr__(self, "sources", _normalize_selector_values(self.sources))

    def to_dict(self) -> dict[str, Any]:
        return {
            "selector_kind": "relation",
            "source": self.source.to_dict(),
            "target": self.target.to_dict(),
            "relation_types": list(self.relation_types),
            "sources": list(self.sources),
            "directed": self.directed,
        }
