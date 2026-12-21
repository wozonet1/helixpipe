import logging
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

import helixlib as hx
from helixpipe.configs import EntitySelectorConfig
from helixpipe.configs.graph_ontology import NodeTypeDefinition

# TODO: 考虑解耦
from helixpipe.typing import (
    CID,
    PID,
    AppConfig,
    AuthID,
    LogicID,
    NodeProfile,
    NodeType,
    SourceDataset,
)
from helixpipe.utils import get_path

from .selector_executor import SelectorExecutor

logger = logging.getLogger(__name__)


class IDMapper:
    """
    【V5.1 - 元数据中心版】
    一个跨越领域实体阶段与图节点阶段的身份管理器。

    在 finalize 之前，它聚合权威领域实体的候选类型、来源和结构补全所需元数据；
    finalize 之后，它为通过校验的实体分配图节点身份，并提供由配置驱动的查询 API。
    """

    def __init__(
        self, processor_outputs: dict[SourceDataset, pd.DataFrame], config: AppConfig
    ) -> None:
        """
        构造函数从 Processor 的输出字典中聚合所有领域实体的候选元信息，
        并预处理图节点类型的本体元数据。
        """
        logger.info(
            "--- [IDMapper V5.1] Initializing with metadata-aware entity aggregation..."
        )
        self._config = config
        self._schema = config.data_structure.schema.internal.canonical_interaction

        # --- 1. 预处理节点元类型 ---
        self._molecule_subtypes = set()
        self._protein_subtypes = set()
        node_ontology_config = config.knowledge_graph.node_ontology

        # 遍历所有已注册的节点类型及其元信息
        for node_type, node_def in node_ontology_config.items():
            if node_def.category == "molecule":
                self._molecule_subtypes.add(node_type)
            elif node_def.category in [
                "protein",
                "gene",
            ]:  # 我们可以定义哪些元类型属于蛋白质大类
                self._protein_subtypes.add(node_type)

        if self._config.runtime.verbose > 1:
            logger.debug(
                f"    - [DEBUG] Identified molecule subtypes: {self._molecule_subtypes}"
            )
            logger.debug(
                f"    - [DEBUG] Identified protein subtypes: {self._protein_subtypes}"
            )

        # --- 2. 聚合领域实体候选元信息 ---
        self._collected_entities: dict[AuthID, dict[str, set]] = defaultdict(
            lambda: {"types": set(), "sources": set()}
        )
        for source_dataset, df in processor_outputs.items():
            if df.empty:
                continue

            source_df = df[[self._schema.source_id, self._schema.source_type]]
            for entity_id, node_type in source_df.itertuples(index=False, name=None):
                self._collected_entities[entity_id]["types"].add(node_type)
                self._collected_entities[entity_id]["sources"].add(source_dataset)

            target_df = df[[self._schema.target_id, self._schema.target_type]]
            for entity_id, node_type in target_df.itertuples(index=False, name=None):
                self._collected_entities[entity_id]["types"].add(node_type)
                self._collected_entities[entity_id]["sources"].add(source_dataset)

        if self._config.runtime.verbose > 0:
            logger.info(
                f"--> Collected metadata for {len(self._collected_entities)} unique entities across all sources."
            )

        # --- 3. 初始化内部状态变量 ---
        self.is_finalized = False
        self._node_profiles: dict[AuthID, NodeProfile] = {}
        self.nodes_by_type: dict[NodeType, list[AuthID]] = defaultdict(list)
        self._logic_id_to_type_map: dict[LogicID, NodeType] = {}
        self._logic_id_to_auth_id_map: dict[LogicID, AuthID] = {}
        self._auth_id_to_logic_id_map: dict[AuthID, LogicID] = {}

    def finalize_with_valid_entities(self, valid_entity_ids: set[AuthID]) -> None:
        """
        接收一个已通过领域校验的实体ID集合，并将这些实体编译为图节点身份。
        """
        verbose = self._config.runtime.verbose
        if self.is_finalized:
            logger.warning("--> [IDMapper V5.1] Mappings already finalized. Skipping.")
            return

        logger.info(
            "\n--- [IDMapper V5.1] Finalizing graph-node mappings for valid entities only... ---"
        )

        node_ontology_config = self._config.knowledge_graph.node_ontology

        # 1. 类型合并，但只针对通过领域校验的实体
        for entity_id in valid_entity_ids:
            if entity_id in self._collected_entities:
                entity_def = self._collected_entities[entity_id]
                candidate_node_types = entity_def["types"]
                if not candidate_node_types:
                    continue

                final_type = min(
                    candidate_node_types,
                    key=lambda t: node_ontology_config.get(
                        t, NodeTypeDefinition(category="unknown", priority=999)
                    ).priority,
                )
                self._node_profiles[entity_id] = NodeProfile(
                    node_type=final_type,
                    sources=entity_def["sources"],
                )
                if verbose > 1:
                    logger.debug(
                        f"      - ID: {entity_id:<10} | Candidate Types: {str(candidate_node_types):<30} | Final Node Type: {final_type}"
                    )
        # 2. 按最终确定的类型对节点进行分组
        for auth_id, profile in self._node_profiles.items():
            final_type = profile.node_type
            self.nodes_by_type[final_type].append(auth_id)
        if verbose > 1:
            for t, ents in self.nodes_by_type.items():
                logger.debug(
                    f"      - Type: {t:<10} | Count: {len(ents)} | Sample IDs: {ents[:3]}"
                )
        # 3. 分配连续的逻辑ID
        current_id = 0
        node_ontology_config = self._config.knowledge_graph.node_ontology
        sorted_types = sorted(
            self.nodes_by_type.keys(),
            key=lambda t: node_ontology_config.get(
                t, NodeTypeDefinition(category="unknown", priority=999)
            ).priority,
        )
        if verbose > 1:
            logger.debug(f"      - ID assignment order: {sorted_types}")
        for node_type in sorted_types:
            try:
                # 尝试进行排序。如果类型混合，这里会失败。
                sorted_entities = sorted(self.nodes_by_type[node_type])
            except TypeError:
                culprits = []
                for auth_id in self.nodes_by_type[node_type]:
                    if (
                        self.is_molecule(node_type) and not isinstance(auth_id, CID)
                    ) or (self.is_protein(node_type) and not isinstance(auth_id, PID)):
                        culprits.append(
                            f"(ID: {auth_id}, Type: {type(auth_id).__name__})"
                        )

                raise ValueError(
                    f"ID format mismatch detected for node type '{node_type}'. "
                    f"This type expects a specific ID format, but received mixed types. "
                    f"This indicates an error in the upstream data validation. "
                    f"Problematic nodes (sample): {culprits[:5]}"
                )
            self.nodes_by_type[node_type] = sorted_entities
            if verbose > 1:
                logger.debug(
                    f"        - Assigning IDs for type '{node_type}' (starts at {current_id})..."
                )
            for logic_id, auth_id in enumerate(sorted_entities, start=current_id):
                # 构建logic_id -> type 的map
                self._logic_id_to_type_map[logic_id] = node_type
                # 加入总体的auth_id <->logic_id map中
                self._logic_id_to_auth_id_map[logic_id] = auth_id
                self._auth_id_to_logic_id_map[auth_id] = logic_id
            current_id += len(sorted_entities)

        self.is_finalized = True
        logger.info("--- [IDMapper V5.1] Finalization complete. Final counts: ---")
        for node_type in sorted_types:
            logger.info(
                f"  - Found {self.get_num_nodes(node_type)} unique '{node_type}' nodes."
            )
        logger.info(f"  - Total entities: {self.num_total_nodes}")
        if verbose > 1:
            logger.debug(self._auth_id_to_logic_id_map)
            logger.debug(self._logic_id_to_auth_id_map)

    def build_entity_manifest(self) -> pd.DataFrame:
        """
        根据收集到的原始实体信息，构建用于下游丰富化和校验的实体清单。

        这是 entity -> node 边界之前的领域数据契约，列名使用
        entity_id/entity_type。IDMapper.finalize_with_valid_entities() 之后才进入
        finalized graph-node 语义。
        """
        logger.info("--- [IDMapper V5.1] Building initial entity manifest...")
        manifest_data = []
        node_ontology_config = self._config.knowledge_graph.node_ontology

        for entity_id, entity_meta in self._collected_entities.items():
            primary_type = min(
                entity_meta["types"],
                key=lambda t: node_ontology_config.get(
                    t, NodeTypeDefinition(category="unknown", priority=999)
                ).priority,
            )
            manifest_data.append(
                {
                    "entity_id": entity_id,
                    "entity_type": primary_type,
                    "all_types": list(entity_meta["types"]),
                    "source_dataset": list(entity_meta["sources"]),
                    "structure": None,
                }
            )
        return pd.DataFrame(manifest_data)

    def save_maps_to_csv(self, entities_with_structures: pd.DataFrame) -> None:
        """
        将IDMapper内部的所有核心映射关系，结合外部提供的结构信息，保存到'nodes.csv'。
        """
        if not self.is_finalized:
            logger.warning(
                "--> [IDMapper] Warning: Mappings not finalized. Skipping saving debug maps."
            )
            return

        logger.info(
            "\n--- [IDMapper V5.1] Saving final nodes metadata ('nodes.csv')... ---"
        )

        nodes_schema = self._config.data_structure.schema.internal.nodes_output
        node_data = []

        for logic_id, auth_id in self._logic_id_to_auth_id_map.items():
            profile = self._node_profiles[auth_id]
            node_data.append(
                {
                    nodes_schema.global_id: logic_id,
                    nodes_schema.node_type: profile.node_type,
                    nodes_schema.authoritative_id: auth_id,
                    nodes_schema.source_dataset: "|".join(
                        sorted(list(profile.sources))
                    ),
                }
            )

        if not node_data:
            logger.warning("--> No finalized data to save for debugging.")
            return

        nodes_df = pd.DataFrame(node_data).sort_values(by=nodes_schema.global_id)

        id_col = (
            "entity_id"
            if "entity_id" in entities_with_structures.columns
            else "node_id"
        )
        structure_map = entities_with_structures.set_index(id_col)["structure"]
        nodes_df[nodes_schema.structure] = nodes_df[nodes_schema.authoritative_id].map(
            structure_map
        )
        nodes_df.loc[:, nodes_schema.structure] = nodes_df[
            nodes_schema.structure
        ].fillna("")
        output_path = get_path(self._config, "processed.common.nodes_metadata")
        hx.ensure_path_exists(output_path)
        from helixpipe.utils.atomic_io import atomic_write_dataframe

        atomic_write_dataframe(output_path, nodes_df)
        logger.info(f"--> Core metadata file 'nodes.csv' saved to: {output_path}")

    @classmethod
    def load_from_csv(cls, file_path: Path, config: "AppConfig") -> "IDMapper":
        """【反序列化】从 nodes.csv 快速恢复一个已 Finalized 的 IDMapper 实例。"""
        if not file_path.exists():
            raise FileNotFoundError(
                f"Cannot load IDMapper. File not found: {file_path}"
            )
        logger.info(f"    - [IDMapper] Rehydrating from '{file_path.name}'...")
        mapper = cls(processor_outputs={}, config=config)
        nodes_df = pd.read_csv(file_path)
        nodes_schema = config.data_structure.schema.internal.nodes_output

        mapper._logic_id_to_type_map = {}
        mapper._logic_id_to_auth_id_map = {}
        mapper._auth_id_to_logic_id_map = {}
        mapper._node_profiles = {}
        mapper.nodes_by_type = {
            t: [] for t in config.knowledge_graph.node_ontology.keys()
        }

        for row in nodes_df.itertuples():
            logic_id = getattr(row, nodes_schema.global_id)
            node_type = getattr(row, nodes_schema.node_type)
            auth_id_raw = getattr(row, nodes_schema.authoritative_id)
            auth_id: AuthID

            # 智能类型恢复: CSV 将 int 读为 str，需还原为 int
            if isinstance(auth_id_raw, str):
                auth_id_raw = auth_id_raw.strip()
                if auth_id_raw.isdigit():
                    auth_id = int(auth_id_raw)
                elif auth_id_raw.replace(".", "", 1).isdigit() and auth_id_raw.endswith(
                    ".0"
                ):
                    auth_id = int(float(auth_id_raw))
                else:
                    auth_id = auth_id_raw
            else:
                auth_id = auth_id_raw
            sources_str = getattr(row, nodes_schema.source_dataset)
            sources_set = (
                set(str(sources_str).split("|"))
                if pd.notna(sources_str) and sources_str != ""
                else set()
            )

            mapper._logic_id_to_type_map[logic_id] = node_type
            mapper._logic_id_to_auth_id_map[logic_id] = auth_id
            mapper._auth_id_to_logic_id_map[auth_id] = logic_id
            mapper._node_profiles[auth_id] = NodeProfile(
                node_type=node_type, sources=sources_set
            )
            mapper.nodes_by_type[node_type].append(auth_id)

        mapper.is_finalized = True
        logger.info(
            f"    - [IDMapper] Rehydration complete. Total nodes: {mapper.num_total_nodes}."
        )
        return mapper

    # --- 公共 Getter 和查询 API ---
    def get_profile_by_auth_id(self, auth_id: AuthID) -> Optional[NodeProfile]:
        """根据【权威ID】，获取一个节点最终的档案。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")

        return self._node_profiles.get(auth_id)

    def get_profile_by_logic_id(self, logic_id: LogicID) -> Optional[NodeProfile]:
        """根据逻辑ID，获取一个节点最终的档案。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")
        auth_id = self._logic_id_to_auth_id_map.get(logic_id)
        return self._node_profiles.get(auth_id) if auth_id else None

    def get_all_final_node_auth_ids(self) -> list[AuthID]:
        """返回所有已被编译为图节点的权威实体 ID。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")
        return list(self._node_profiles.keys())

    def get_ids_by_filter(
        self, filter_func: Callable[[NodeProfile], bool]
    ) -> list[LogicID]:
        """一个通用的查询接口，返回所有元信息满足过滤条件的【逻辑ID】。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized before filtering.")

        return [
            self._auth_id_to_logic_id_map[auth_id]
            for auth_id, profile in self._node_profiles.items()
            if filter_func(profile)
        ]

    def get_ids_by_selector(self, selector: EntitySelectorConfig) -> list[LogicID]:
        """
        【V2 - Executor委托版】
        一个强大的查询接口，它将解析Selector的任务完全委托给SelectorExecutor。
        """
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized before using selectors.")

        # 1. 实例化 Executor (即用即创)
        #    注意：Executor 需要一个 IDMapper 实例，我们把自己传进去
        executor = SelectorExecutor(self)

        # 2. 调用 Executor 获取匹配的【权威ID】集合
        matching_auth_ids = executor.select_entities(selector)
        if not matching_auth_ids:
            return []
        logic_ids = [
            self._auth_id_to_logic_id_map[auth_id]
            for auth_id in matching_auth_ids
            if auth_id in self._auth_id_to_logic_id_map
        ]

        return logic_ids

    @property
    def num_molecules(self) -> int:
        """【V2】返回所有“分子”大类的节点总数。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized before querying counts.")

        # 遍历所有已知的节点类型，累加所有属于“分子”元类型的节点数量
        count = 0
        for node_type in self.node_types:
            if self.is_molecule(node_type):
                count += self.get_num_nodes(node_type)
        return count

    @property
    def num_proteins(self) -> int:
        """【V2】返回所有“蛋白质/基因”大类的节点总数。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized before querying counts.")

        count = 0
        for node_type in self.node_types:
            if self.is_protein(node_type):
                count += self.get_num_nodes(node_type)
        return count

    @property
    def num_total_nodes(self) -> int:
        """【V2】返回所有节点总数。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized before querying counts.")
        return len(self._logic_id_to_auth_id_map)

    def get_num_nodes(self, node_type: NodeType) -> int:
        """
        获取指定【最终】节点类型的节点数量。

        Args:
            node_type (str): 要查询的最终节点类型字符串 (e.g., 'drug', 'protein')。

        Returns:
            int: 该类型的节点数量。如果类型不存在，返回0。
        """
        if not self.is_finalized:
            raise RuntimeError(
                "IDMapper must be finalized before querying node counts."
            )
        return len(self.nodes_by_type.get(node_type, []))

    def get_ordered_ids(self, node_type: NodeType) -> list[AuthID]:
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")
        return self.nodes_by_type.get(node_type, [])

    @property
    def node_types(self) -> list[NodeType]:
        """获取所有最终存在的、排序后的节点类型列表。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")
        return sorted(self.nodes_by_type.keys())

    @property
    def logic_id_to_auth_id_map(self) -> dict[LogicID, AuthID]:
        """获取 逻辑ID -> 权威ID 的映射字典。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")
        return self._logic_id_to_auth_id_map

    @property
    def logic_id_to_type_map(self) -> dict[LogicID, NodeType]:
        """获取 逻辑ID -> 节点类型 的映射字典。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")
        return self._logic_id_to_type_map

    @property
    def auth_id_to_logic_id_map(self) -> dict[AuthID, LogicID]:
        """获取 权威ID -> 逻辑ID 的映射字典。"""
        if not self.is_finalized:
            raise RuntimeError("IDMapper must be finalized first.")
        return self._auth_id_to_logic_id_map

    def is_molecule(self, node_type: NodeType) -> bool:
        """通过查询配置，检查一个节点类型是否属于“分子”大类。"""
        return node_type in self._molecule_subtypes

    def is_protein(self, node_type: NodeType) -> bool:
        """通过查询配置，检查一个节点类型是否属于“蛋白质/基因”大类。"""
        return node_type in self._protein_subtypes
