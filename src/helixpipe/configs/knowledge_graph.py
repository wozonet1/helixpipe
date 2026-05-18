# src/helixpipe/configs/knowledge_graph.py

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class EntityMetaConfig:
    metatype: str  # 'molecule', 'protein', 'gene', etc.
    priority: int


@dataclass
class EntityTypeNames:
    """定义项目中所有已知实体类型的权威名称字符串."""

    molecule: str = "molecule"
    protein: str = "protein"
    gene: str = "gene"
    disease: str = "disease"
    drug: str = "drug"
    ligand: str = "ligand"
    ligand_endo: str = "endogenous_ligand"  # 内源性配体
    ligand_exo: str = "exogenous_ligand"  # 外源性配体


@dataclass
class RelationTypeNames:
    """定义项目中所有已知"原始"关系类型的权威名称字符串."""

    default: str = "interacts_with"
    inhibits: str = "inhibits"
    catalyzes: str = "catalyzes"
    ppi: str = "associated_with"
    similar_to: str = "similar_to"


@dataclass
class EdgeDefinition:
    """定义一条合法的图边:源类型 + 目标类型 + 原始关系."""

    source_type: str
    target_type: str
    base_relation: str


@dataclass
class KnowledgeGraphConfig:
    """
    【新增】定义知识图谱的逻辑/语义层.
    它描述了图中有哪些类型的实体和概念.
    """

    # 实体类型名称的官方注册表
    entity_types: EntityTypeNames = field(default_factory=EntityTypeNames)
    relation_types: RelationTypeNames = field(default_factory=RelationTypeNames)
    edge_ontology: dict[str, EdgeDefinition] = field(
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
    # TODO: 整理
    entity_meta: dict[str, EntityMetaConfig] = field(
        default_factory=lambda: {
            # 分子大类
            "drug": EntityMetaConfig(metatype="molecule", priority=0),
            "exogenous_ligand": EntityMetaConfig(metatype="molecule", priority=1),
            "ligand": EntityMetaConfig(metatype="molecule", priority=2),
            "endogenous_ligand": EntityMetaConfig(metatype="molecule", priority=3),
            "molecule": EntityMetaConfig(metatype="molecule", priority=9),
            # 蛋白质/基因大类
            "enzyme": EntityMetaConfig(metatype="protein", priority=10),
            "receptor": EntityMetaConfig(metatype="protein", priority=11),
            "protein": EntityMetaConfig(metatype="protein", priority=19),
            "gene": EntityMetaConfig(metatype="gene", priority=20),
            # 其他大类
            "disease": EntityMetaConfig(metatype="disease", priority=30),
        }
    )
    type_mapping_strategy: Optional[dict[str, str]] = None


def build_routing_table(
    kg_config: "KnowledgeGraphConfig",
) -> dict[tuple[str, str, str], str]:
    """
    构建反向路由表: (source_type, target_type, base_relation) -> flag_key。
    source/target 顺序按 entity_meta priority 规范化：
    - 异质边：priority 低的做 source（如 drug→protein）
    - 同质边：字典序小的做 source
    """
    entity_meta = getattr(kg_config, "entity_meta", None) or {}
    priority_map = {t: m.priority for t, m in entity_meta.items()}
    table: dict[tuple[str, str, str], str] = {}
    for key, edge in kg_config.edge_ontology.items():
        sp = priority_map.get(edge.source_type, 999)
        tp = priority_map.get(edge.target_type, 999)
        if sp < tp or (sp == tp and edge.source_type <= edge.target_type):
            canonical = (edge.source_type, edge.target_type, edge.base_relation)
        else:
            canonical = (edge.target_type, edge.source_type, edge.base_relation)
        table[canonical] = key
    return table
