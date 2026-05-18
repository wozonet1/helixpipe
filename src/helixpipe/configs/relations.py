# 文件: src/helixpipe/configs/relations.py (最终扁平化版)

from dataclasses import dataclass, field


@dataclass
class RelationsConfig:
    """
    【结构化配置 - 扁平化版】定义图的边关系类型、全局开关和映射规则。

    这个配置决定了最终异构图的结构和边的语义。
    """

    # name: 用于识别这套关系配置的名称，例如 "ppi_and_similarity"。
    name: str = "default_relations"

    # interaction_edge_types: 声明哪些 flag key 是"交互边"（非背景知识边）。
    # 用于 strict 冷启动模式下的背景边过滤。
    interaction_edge_types: list[str] = field(
        default_factory=lambda: [
            "drug_protein_interaction",
            "ligand_protein_interaction",
            "protein_protein_association",
            "ligand_protein_inhibition",
            "ligand_protein_catalysis",
        ]
    )

    # flags: 一个全局的开关字典。
    # - 键 (key): 最终要生成到图文件中的【边类型字符串】。
    # - 值 (value): 布尔值 (true/false)，决定是否启用该类型的边。
    # 这里的键名是下游模型(如PyG HeteroData)将直接消费的名称。
    flags: dict[str, bool] = field(
        default_factory=lambda: {
            # 默认的DTI/LPI关系
            "drug_protein_interaction": True,
            # 来自BRENDA的细粒度关系
            "ligand_protein_inhibition": False,
            "ligand_protein_catalysis": False,
            # 来自STRING DB的PPI关系
            "protein_protein_association": False,
            # 相似性关系
            "drug_drug_similarity": False,
            "ligand_ligand_similarity": False,
            "drug_ligand_similarity": False,
            "protein_protein_similarity": False,
        }
    )
