# 文件: src/helixpipe/data_processing/services/graph_builder.py

import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import DefaultDict, Literal, Union, overload

import faiss
import numpy as np
import pandas as pd
import torch

from helixpipe.configs.graph_ontology import (
    build_routing_table,
)
from helixpipe.typing import (
    AppConfig,
    BaseRelation,
    EdgeTypeName,
    LocalID,
    LocalInteractionQuintuple,
    NodeType,
)

SimilarityResult = tuple[int, int, float, str]
logger = logging.getLogger(__name__)


# ==============================================================================
# 1. Builder 抽象基类 (接口)
# ==============================================================================


class GraphBuilder(ABC):
    """【Builder接口】定义了构建一个异构图所需的所有步骤的抽象方法。"""

    @abstractmethod
    def build(self, train_pairs: list[LocalInteractionQuintuple]) -> None:
        """执行完整的图构建流程。"""
        raise NotImplementedError

    @abstractmethod
    def add_interaction_edges(
        self, train_pairs: list[LocalInteractionQuintuple]
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def add_molecule_similarity_edges(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def add_protein_similarity_edges(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def get_graph(self) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def filter_background_edges_for_strict_mode(self) -> None:
        raise NotImplementedError


# ==============================================================================
# 2. ConcreteBuilder 实现
# ==============================================================================


class HeteroGraphBuilder(GraphBuilder):
    """
    【ConcreteBuilder - 实时计算版】
    在构建图的过程中，实时地、分块地从特征嵌入计算相似度。
    不依赖任何磁盘上的相似度矩阵缓存。
    """

    def __init__(
        self,
        config: AppConfig,
        molecule_embeddings: torch.Tensor,
        protein_embeddings: torch.Tensor,
        local_id_to_type: dict[LocalID, NodeType],
        protein_id_offset: int,
        cold_start_entity_ids_local: Union[set[LocalID], None] = None,
    ):
        self.config = config
        self.kg_config = config.knowledge_graph
        self.molecule_embeddings = molecule_embeddings
        self.protein_embeddings = protein_embeddings
        self.local_id_to_type = local_id_to_type
        self.protein_id_offset = protein_id_offset

        self._edges: list[list] = []
        self._canonical_schema = (
            self.config.data_structure.schema.internal.canonical_interaction
        )
        self._graph_schema = self.config.data_structure.schema.internal.graph_output
        self._cold_start_entity_ids = cold_start_entity_ids_local

        # 从 config 获取路由表
        self._routing_table = build_routing_table(self.kg_config)

        logger.info(
            "--- [HeteroGraphBuilder] Initialized for on-the-fly similarity computation. ---"
        )

    def build(self, train_pairs: list[LocalInteractionQuintuple]) -> None:
        """根据配置的 flags，按预设顺序执行完整的图构建流程。"""
        if self.config.runtime.verbose > 0:
            logger.info(
                "\n--- [HeteroGraphBuilder] Starting graph construction process... ---"
            )

        # 1. 交互边
        if train_pairs:
            if self.config.runtime.verbose > 0:
                logger.info("  -> Adding interaction edges...")
            self.add_interaction_edges(train_pairs)

        # 2. 分子相似性边
        flags = self.config.relations.flags
        if (
            flags.get("drug_drug_similarity", False)
            or flags.get("ligand_ligand_similarity", False)
            or flags.get("drug_ligand_similarity", False)
        ):
            if self.config.runtime.verbose > 0:
                logger.info("  -> Adding molecule similarity edges...")
            self.add_molecule_similarity_edges()

        # 3. 蛋白质相似性边
        if flags.get("protein_protein_similarity", False):
            if self.config.runtime.verbose > 0:
                logger.info("  -> Adding protein similarity edges...")
            self.add_protein_similarity_edges()

        # 4. strict 冷启动过滤
        if self.config.training.coldstart.strictness == "strict":
            if self.config.runtime.verbose > 0:
                logger.info("  -> Applying strict cold-start filter...")
            self.filter_background_edges_for_strict_mode()

        if self.config.runtime.verbose > 0:
            logger.info(
                "--- [HeteroGraphBuilder] Graph construction process finished. ---"
            )

    def _resolve_flag_key(
        self, source_id: LocalID, target_id: LocalID, relation_type: BaseRelation
    ) -> Union[EdgeTypeName, None]:
        """通过查路由表确定最终边类型，返回 None 表示 ontology 中未定义。"""
        source_type = self.local_id_to_type[source_id]
        target_type = self.local_id_to_type[target_id]
        result = self._routing_table.get((source_type, target_type, relation_type))
        if result is not None:
            return result
        # Try swapped order
        swapped = self._routing_table.get((target_type, source_type, relation_type))
        if swapped is not None:
            logger.warning(
                f"    - Edge ({source_id},{target_id}) types ({source_type},{target_type},{relation_type}) "
                f"not in canonical order. Swapped to ({target_type},{source_type},{relation_type}). "
                f"This may indicate upstream data ordering issues."
            )
        return swapped

    def add_interaction_edges(
        self,
        train_pairs: list[LocalInteractionQuintuple],
        *,
        require_all: bool = False,
    ) -> None:
        """根据 ontology 与 flags 添加交互边；required 模式禁止静默丢边。"""
        flags = self.config.relations.flags
        counts: DefaultDict[str, int] = defaultdict(int)

        for u, v, final_edge_type, source_dataset, raw_score in train_pairs:
            flag_key = self._resolve_flag_key(u, v, final_edge_type)
            if flag_key is None:
                if require_all:
                    raise ValueError(
                        "Required interaction has no ontology route: "
                        f"({u}, {v}, {final_edge_type})"
                    )
                logger.warning(
                    f"    - Skipping edge ({u}, {v}): "
                    f"no ontology entry for ({self.local_id_to_type[u]}, "
                    f"{self.local_id_to_type[v]}, {final_edge_type})"
                )
                continue
            if not flags.get(flag_key, False):
                if require_all:
                    raise ValueError(
                        f"Required interaction route '{flag_key}' is disabled by relations.flags"
                    )
                continue
            self._edges.append([u, v, flag_key, source_dataset, raw_score])
            counts[flag_key] += 1

        if counts:
            logger.info("    - Added Interaction Edges:")
            for edge_type, count in counts.items():
                logger.info(f"      - {count} '{edge_type}' edges.")

    def add_molecule_similarity_edges(self) -> None:
        """按具体分子子类型（drug, ligand 等）分别计算并添加相似性边。"""
        node_ontology = getattr(self.kg_config, "node_ontology", None) or {}
        molecule_subtypes = {
            t for t, m in node_ontology.items() if m.category == "molecule"
        }

        type_counts: dict[str, int] = {}
        for _lid, etype in self.local_id_to_type.items():
            if etype in molecule_subtypes:
                type_counts[etype] = type_counts.get(etype, 0) + 1

        offset = 0
        for etype, count in type_counts.items():
            flag_key = self._routing_table.get((etype, etype, "similar_to"))
            if flag_key is None:
                continue
            flags = self.config.relations.flags
            if not flags.get(flag_key, False):
                continue
            chunk = self.molecule_embeddings[offset : offset + count]
            self._add_similarity_edges_ann(
                node_type=etype,
                embeddings=chunk,
                k=self.config.data_params.similarity_top_k,
                id_offset=offset,
            )
            offset += count

    def add_protein_similarity_edges(self) -> None:
        """调用ANN方法计算并添加蛋白质相似性边。"""
        self._add_similarity_edges_ann(
            node_type="protein",
            embeddings=self.protein_embeddings,
            k=self.config.data_params.similarity_top_k,
            id_offset=self.protein_id_offset,
        )

    @overload
    def _add_similarity_edges_ann(
        self,
        *,
        node_type: NodeType,
        embeddings: torch.Tensor,
        k: int,
        id_offset: int = ...,
        analysis_mode: Literal[True],
    ) -> list[SimilarityResult]: ...

    @overload
    def _add_similarity_edges_ann(
        self,
        *,
        node_type: NodeType,
        embeddings: torch.Tensor,
        k: int,
        id_offset: int = ...,
        analysis_mode: Literal[False] = False,
    ) -> None: ...

    def _add_similarity_edges_ann(
        self,
        node_type: NodeType,
        embeddings: torch.Tensor,
        k: int,
        id_offset: int = 0,
        analysis_mode: bool = False,
    ) -> Union[list[SimilarityResult], None]:
        """
        使用 Faiss (ANN) 计算 Top-K 相似邻居。
        - 正常模式：筛选边并添加到 self._edges。
        - 分析模式：返回所有候选相似度对的列表。
        """
        # 从路由表直接获取 flag_key 和 threshold_key
        flag_key = self._routing_table.get((node_type, node_type, "similar_to"))
        if flag_key is None:
            logger.warning(f"No similarity edge defined for node_type '{node_type}'")
            return None if not analysis_mode else []

        threshold_key = f"{node_type}_{node_type}"

        # flag 检查提到循环外
        flags = self.config.relations.flags
        if not analysis_mode and not flags.get(flag_key, False):
            return None

        if not analysis_mode:
            logger.info(
                f"\n    -> Calculating '{node_type}' similarities using ANN (Faiss) for Top-{k} neighbors..."
            )

        num_embeddings = embeddings.shape[0]
        if num_embeddings <= k:
            return None if not analysis_mode else []

        embeddings_np = embeddings.cpu().detach().numpy().astype(np.float32)
        dim = embeddings_np.shape[1]
        index = faiss.IndexFlatL2(dim)
        faiss.normalize_L2(embeddings_np)
        index.add(embeddings_np)  # type: ignore
        distances, indices = index.search(embeddings_np, k + 1)  # type: ignore
        if distances is None or indices is None:
            return [] if analysis_mode else None

        edge_counts: DefaultDict[str, int] = defaultdict(int)
        candidate_pairs: list[SimilarityResult] = []

        logger.debug(
            f"\n    --- [DEBUG] Inside _add_similarity_edges_ann for '{node_type}' ---"
        )
        logger.debug(
            f"    - Thresholds dictionary being used: {self.config.data_params.similarity_thresholds}"
        )

        for i in range(num_embeddings):
            for neighbor_idx in range(1, k + 1):
                j = indices[i, neighbor_idx]
                local_id_i = i + id_offset
                local_id_j = j + id_offset

                if local_id_i >= local_id_j:
                    continue

                similarity = 1 - 0.5 * (distances[i, neighbor_idx] ** 2)

                if analysis_mode:
                    candidate_pairs.append(
                        (local_id_i, local_id_j, similarity, flag_key)
                    )
                else:
                    thresholds = self.config.data_params.similarity_thresholds
                    threshold = getattr(thresholds, threshold_key, 1.1)
                    if similarity > threshold:
                        self._edges.append(
                            [
                                local_id_i,
                                local_id_j,
                                flag_key,
                                "computed",
                                float(similarity),
                            ]
                        )
                        edge_counts[flag_key] += 1
                    if similarity > 0.5:
                        logger.debug(
                            f"      - Candidate Edge: ({local_id_i}, {local_id_j}), "
                            f"Type: {flag_key}, "
                            f"Similarity: {similarity:.4f}, "
                            f"Threshold: {threshold}, "
                            f"Passes?: {similarity > threshold}"
                        )

        if not analysis_mode:
            if edge_counts:
                logger.info("    - Added ANN-based Similarity Edges:")
                for edge_type, count in edge_counts.items():
                    logger.info(f"      - {count} '{edge_type}' edges.")
            return None
        else:
            return candidate_pairs

    def get_graph(self) -> pd.DataFrame:
        """返回构建完成的图 DataFrame，并对 raw_score 列统一归一化。"""
        logger.info(
            f"--- [HeteroGraphBuilder] Finalizing graph with {len(self._edges)} total edges. ---"
        )
        raw_score_col = self._canonical_schema.raw_score  # "raw_score"
        df = pd.DataFrame(
            self._edges,
            columns=[
                self._graph_schema.source_node,
                self._graph_schema.target_node,
                self._graph_schema.edge_type,
                self._graph_schema.source_dataset,
                raw_score_col,
            ],
        )

        # 按 edge_type 分组归一化，然后将 raw_score 列重命名为输出 schema 的 score 列
        if not df.empty:
            df = self._normalize_scores_by_edge_type(df)
        df.rename(columns={raw_score_col: self._graph_schema.score}, inplace=True)

        return df

    def _normalize_scores_by_edge_type(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        按 edge_type 分组，对 raw_score 列做 min-max 归一化。
        归一化后 score 范围为 [0, 1]。
        """
        score_col = self._canonical_schema.raw_score  # "raw_score"
        edge_type_col = self._graph_schema.edge_type

        # 确保 score 列是数值类型
        df[score_col] = pd.to_numeric(df[score_col], errors="coerce").fillna(1.0)

        # 按 edge_type 分组归一化
        normalized_scores = pd.Series(1.0, index=df.index)
        for edge_type, group_idx in df.groupby(edge_type_col).groups.items():
            group_vals = df.loc[group_idx, score_col]
            vmin, vmax = group_vals.min(), group_vals.max()
            if vmax > vmin:
                normalized_scores.loc[group_idx] = (group_vals - vmin) / (vmax - vmin)
            else:
                normalized_scores.loc[group_idx] = 1.0

        df[score_col] = normalized_scores
        logger.info("    - Scores normalized by edge_type (min-max to [0, 1]).")
        return df

    def filter_background_edges_for_strict_mode(self) -> None:
        """
        如果处于 'strict' 模式，从已添加的边中移除接触到冷启动实体的背景知识边。
        """
        logger.info(
            "    - [Builder] Applying 'strict' cold-start filter to background edges..."
        )

        interaction_types = set(self.config.relations.interaction_edge_types)
        cold_start_entity_ids = self._cold_start_entity_ids or set()

        edges_to_keep = []
        num_removed = 0
        for edge in self._edges:
            source, target, edge_type = edge[0], edge[1], edge[2]
            is_background = edge_type not in interaction_types
            is_touching_cold = (source in cold_start_entity_ids) or (
                target in cold_start_entity_ids
            )
            if not is_background or not is_touching_cold:
                edges_to_keep.append(edge)
            else:
                num_removed += 1

        if num_removed > 0:
            logger.info(
                f"      - Removed {num_removed} background edges connected to cold-start entities."
            )
        self._edges = edges_to_keep

    def analyze_similarities(self) -> pd.DataFrame:
        """执行一个"仅分析"的相似度计算，返回所有候选相似度对的 DataFrame。"""
        logger.info(
            "\n--- [HeteroGraphBuilder] Running in ANALYSIS-ONLY mode for similarities..."
        )

        # Split molecule embeddings by concrete type for analysis
        node_ontology = getattr(self.kg_config, "node_ontology", None) or {}
        molecule_subtypes = {
            t for t, m in node_ontology.items() if m.category == "molecule"
        }
        type_counts: dict[str, int] = {}
        for _lid, etype in self.local_id_to_type.items():
            if etype in molecule_subtypes:
                type_counts[etype] = type_counts.get(etype, 0) + 1

        mol_sim_pairs: list[SimilarityResult] = []
        offset = 0
        for etype, count in type_counts.items():
            chunk = self.molecule_embeddings[offset : offset + count]
            pairs = self._add_similarity_edges_ann(
                node_type=etype,
                embeddings=chunk,
                k=self.config.data_params.similarity_top_k,
                id_offset=offset,
                analysis_mode=True,
            )
            if pairs:
                mol_sim_pairs.extend(pairs)
            offset += count

        prot_sim_pairs = self._add_similarity_edges_ann(
            node_type="protein",
            embeddings=self.protein_embeddings,
            k=self.config.data_params.similarity_top_k,
            id_offset=self.protein_id_offset,
            analysis_mode=True,
        )

        all_sim_pairs = mol_sim_pairs + prot_sim_pairs

        if not all_sim_pairs:
            return pd.DataFrame(columns=["source", "target", "similarity", "type"])

        return pd.DataFrame(
            all_sim_pairs, columns=["source", "target", "similarity", "type"]
        )
