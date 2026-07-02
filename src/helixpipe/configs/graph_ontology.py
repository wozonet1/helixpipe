# src/helixpipe/configs/graph_ontology.py

from dataclasses import dataclass, field
from typing import Any, Optional

from helixpipe.typing import (
    BaseRelation,
    EdgeTypeName,
    NodeCategory,
    NodeType,
)


@dataclass
class NodeTypeDefinition:
    """定义一个具体细类(NodeType)的本体属性"""

    category: NodeCategory  # e.g., "molecule", "protein"
    priority: int


@dataclass
class NodeTypeConstants:
    """定义项目中所有已知实体类型的权威名称字符串."""

    molecule: NodeType = "molecule"
    protein: NodeType = "protein"
    gene: NodeType = "gene"
    disease: NodeType = "disease"
    drug: NodeType = "drug"
    ligand: NodeType = "ligand"
    ligand_endo: NodeType = "endogenous_ligand"  # 内源性配体
    ligand_exo: NodeType = "exogenous_ligand"  # 外源性配体


@dataclass
class BaseRelationConstants:
    """定义项目中所有已知"原始"关系类型的权威名称字符串."""

    default: BaseRelation = "interacts_with"
    inhibits: BaseRelation = "inhibits"
    catalyzes: BaseRelation = "catalyzes"
    ppi: BaseRelation = "associated_with"
    similar_to: BaseRelation = "similar_to"


@dataclass
class EdgeDefinition:
    """定义一条合法的图边:源类型 + 目标类型 + 原始关系."""

    source_type: NodeType
    target_type: NodeType
    base_relation: BaseRelation
    subject_role: Optional[NodeType] = None  # 显式指定主体角色，同质边可为 None
    is_directed: bool = False  # 指示该关系是否有方向性
    normalization_strategy: str = (
        "min_max"  # 策略枚举: 'pkd', 'string_prob', 'identity', 'min_max'
    )


@dataclass
class KnowledgeGraphConfig:
    """
    【新增】定义知识图谱的逻辑/语义层.
    它描述了图中有哪些类型的实体和概念.
    """

    # 实体类型名称的官方注册表
    node_types: NodeTypeConstants = field(default_factory=NodeTypeConstants)
    base_relations: BaseRelationConstants = field(default_factory=BaseRelationConstants)
    edge_ontology: dict[EdgeTypeName, EdgeDefinition] = field(
        default_factory=lambda: {
            # 交互边（名词短语）
            "drug_protein_interaction": EdgeDefinition(
                "drug", "protein", "interacts_with"
            ),
            "ligand_protein_interaction": EdgeDefinition(
                "ligand", "protein", "interacts_with"
            ),
            "protein_protein_association": EdgeDefinition(
                "protein", "protein", "associated_with"
            ),
            # BRENDA 细粒度（名词短语）
            "ligand_protein_inhibition": EdgeDefinition(
                "ligand", "protein", "inhibits"
            ),
            "ligand_protein_catalysis": EdgeDefinition(
                "ligand", "protein", "catalyzes"
            ),
            # 相似性边
            "drug_drug_similarity": EdgeDefinition("drug", "drug", "similar_to"),
            "ligand_ligand_similarity": EdgeDefinition(
                "ligand", "ligand", "similar_to"
            ),
            "drug_ligand_similarity": EdgeDefinition("drug", "ligand", "similar_to"),
            "protein_protein_similarity": EdgeDefinition(
                "protein", "protein", "similar_to"
            ),
        }
    )
    node_ontology: dict[NodeType, NodeTypeDefinition] = field(
        default_factory=lambda: {
            "drug": NodeTypeDefinition(category="molecule", priority=0),
            "exogenous_ligand": NodeTypeDefinition(category="molecule", priority=1),
            "ligand": NodeTypeDefinition(category="molecule", priority=2),
            "endogenous_ligand": NodeTypeDefinition(category="molecule", priority=3),
            "molecule": NodeTypeDefinition(category="molecule", priority=9),
            "enzyme": NodeTypeDefinition(category="protein", priority=10),
            "receptor": NodeTypeDefinition(category="protein", priority=11),
            "protein": NodeTypeDefinition(category="protein", priority=19),
            "gene": NodeTypeDefinition(category="gene", priority=20),
            "disease": NodeTypeDefinition(category="disease", priority=30),
        }
    )
    type_mapping_strategy: Optional[dict[NodeType, NodeType]] = None


def node_types_by_category(
    kg_config: "KnowledgeGraphConfig", category: NodeCategory
) -> set[NodeType]:
    """Return registered node types whose ontology category matches."""
    node_ontology = getattr(kg_config, "node_ontology", None) or {}
    matched = {
        node_type
        for node_type, node_def in node_ontology.items()
        if _node_category(node_def) == category
    }
    if matched:
        return matched
    return _fallback_node_types_by_category(kg_config, category)


def _node_category(node_def: Any) -> Optional[NodeCategory]:
    if isinstance(node_def, dict):
        return node_def.get("category")
    return getattr(node_def, "category", None)


def _fallback_node_types_by_category(
    kg_config: "KnowledgeGraphConfig", category: NodeCategory
) -> set[NodeType]:
    node_types = getattr(kg_config, "node_types", None)
    if node_types is None:
        return set()
    if category == "molecule":
        names = ("molecule", "drug", "ligand", "ligand_endo", "ligand_exo")
    elif category == "protein":
        names = ("protein",)
    else:
        names = (category,)
    return {
        node_type
        for name in names
        if (node_type := getattr(node_types, name, None)) is not None
    }


def build_routing_table(
    kg_config: "KnowledgeGraphConfig",
) -> dict[tuple[NodeType, NodeType, BaseRelation], EdgeTypeName]:
    """
    构建反向路由表: (source_type, target_type, base_relation) -> flag_key。
    source/target 顺序按 node_ontology priority 规范化：
    - 异质边：priority 低的做 source（如 drug→protein）
    - 同质边：字典序小的做 source
    """
    node_ontology = getattr(kg_config, "node_ontology", None) or {}
    priority_map = {t: m.priority for t, m in node_ontology.items()}
    table: dict[tuple[NodeType, NodeType, BaseRelation], EdgeTypeName] = {}
    for key, edge in kg_config.edge_ontology.items():
        sp = priority_map.get(edge.source_type, 999)
        tp = priority_map.get(edge.target_type, 999)
        if sp < tp or (sp == tp and edge.source_type <= edge.target_type):
            canonical = (edge.source_type, edge.target_type, edge.base_relation)
        else:
            canonical = (edge.target_type, edge.source_type, edge.base_relation)
        table[canonical] = key
    return table
