"""Compatibility exports for the graph ontology config module."""

from .graph_ontology import (
    BaseRelationConstants,
    EdgeDefinition,
    KnowledgeGraphConfig,
    NodeTypeConstants,
    NodeTypeDefinition,
    build_routing_table,
    node_types_by_category,
)

__all__ = [
    "BaseRelationConstants",
    "EdgeDefinition",
    "KnowledgeGraphConfig",
    "NodeTypeConstants",
    "NodeTypeDefinition",
    "build_routing_table",
    "node_types_by_category",
]
