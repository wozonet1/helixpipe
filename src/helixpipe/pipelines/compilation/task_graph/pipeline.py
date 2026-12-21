import logging
from typing import Optional

import numpy as np
import torch

import helixlib as hx
from helixpipe.data_processing import (
    HeteroGraphBuilder,
    IDMapper,
    InteractionStore,
    LabelGenerator,
    SelectorExecutor,
)
from helixpipe.data_processing.services.graph_context import (
    build_feature_row_maps,
    build_local_id_mapping,
    build_local_id_to_type,
    convert_dataframe_to_global,
    convert_ids_to_local,
    convert_quintuples_to_local,
    slice_embeddings,
)
from helixpipe.diagnostics import AuditLedger, AuditPipelineContext
from helixpipe.typing import AppConfig
from helixpipe.utils import get_path
from helixpipe.utils.atomic_io import atomic_write_dataframe

from .split_records_step import FoldContext, SplitRecordsStep

logger = logging.getLogger(__name__)


def _stage7_split_and_build_graphs(
    config: AppConfig,
    id_mapper: IDMapper,
    pure_interaction_store: InteractionStore,
    molecule_embeddings: torch.Tensor,
    protein_embeddings: torch.Tensor,
    audit_ledger: Optional[AuditLedger] = None,
) -> AuditLedger:
    """
    【V11 - 最终集成版】
    负责数据采样、划分、图构建和标签生成的总指挥。
    完全基于 InteractionStore 和 Executor-driven 服务进行编排。
    """
    logger.info(
        "--- [Pipeline Stage 7] Orchestrating Sampling, Splitting, and Graph/Label Generation... ---"
    )
    stage7_rng = np.random.default_rng(config.runtime.seed)
    if audit_ledger is None:
        audit_ledger = AuditLedger(
            metadata={
                "run_scope": "standalone_task_graph_pipeline",
                "data_layer": "task_graph",
                "seed": config.runtime.seed,
            },
        )
    else:
        audit_ledger.metadata.setdefault(
            "task_graph",
            {
                "run_scope": "task_graph_pipeline",
                "data_layer": "task_graph",
                "seed": config.runtime.seed,
            },
        )

    # 1. 在所有下游任务开始前，一次性实例化 SelectorExecutor
    executor = SelectorExecutor(id_mapper, verbose=config.runtime.verbose > 1)

    # 2. 对纯净的交互数据执行采样策略
    sampled_store = pure_interaction_store.apply_sampling_strategy(
        config=config, executor=executor, seed=int(stage7_rng.integers(1_000_000))
    )
    if len(sampled_store) == 0:
        logger.warning(
            "Sampling resulted in an empty dataset. Halting downstream tasks."
        )
        return audit_ledger

    audit_context = AuditPipelineContext(data_layer="task_graph")
    split_step = SplitRecordsStep(
        config=config,
        store=sampled_store,
        id_mapper=id_mapper,
        executor=executor,
        seed=int(stage7_rng.integers(1_000_000)),
        audit_context=audit_context.for_step("split_records"),
    )

    # 4. 准备文件路径工厂
    graph_output_path_factory = get_path(config, "processed.specific.graph_template")

    # 5. 获取【采样后】的全局正样本集合，用于所有fold的负采样碰撞检查
    #    这个集合包含的是【权威ID】对
    global_positive_pairs_auth = {
        (row[sampled_store._schema.source_id], row[sampled_store._schema.target_id])
        for _, row in sampled_store.dataframe.iterrows()
    }

    molecule_feature_rows, protein_feature_rows = build_feature_row_maps(id_mapper)

    # 6. 循环每个Fold，执行图构建和标签生成
    for fold_idx in range(1, config.training.k_folds + 1):
        fold_context = FoldContext(
            fold_idx=fold_idx,
            fold_count=config.training.k_folds,
        )
        split_step_result = split_step.run(fold_context)
        fold_data = split_step_result.data
        train_graph_store = fold_data.train_graph_store
        train_labels_store = fold_data.train_labels_store
        test_store = fold_data.test_store
        cold_start_entity_ids_logic = fold_data.cold_start_entity_ids_logic

        if split_step_result.metadata:
            audit_ledger.metadata.setdefault("step_overviews", {})[
                f"split_records:{fold_context.view_id}"
            ] = split_step_result.metadata

        logger.info(
            f"\n{'=' * 30} PROCESSING FOLD {fold_context.fold_idx} / {fold_context.fold_count} {'=' * 30}"
        )

        # a. 实例化 LabelGenerator
        label_manager = LabelGenerator(
            fold_idx=fold_context.fold_idx,
            config=config,
            id_mapper=id_mapper,
            executor=executor,
            global_positive_set=global_positive_pairs_auth,
        )

        # b. 【先行】生成标签文件
        label_manager.generate_and_save(
            train_labels_store=train_labels_store,
            test_store=test_store,
        )

        # c. 构建局部 ID 映射和 embedding 切片
        relevant_auth_ids = train_graph_store.get_all_entity_auth_ids()
        relevant_logic_ids = {
            id_mapper.auth_id_to_logic_id_map[auth_id] for auth_id in relevant_auth_ids
        }

        # 将逻辑ID按分子/蛋白质分类
        relevant_mol_ids_logic = set()
        relevant_prot_ids_logic = set()
        for lid in relevant_logic_ids:
            node_type = id_mapper.logic_id_to_type_map.get(lid)
            if node_type is not None:
                if id_mapper.is_molecule(node_type):
                    relevant_mol_ids_logic.add(lid)
                elif id_mapper.is_protein(node_type):
                    relevant_prot_ids_logic.add(lid)

        g2l, l2g, num_local_mols = build_local_id_mapping(
            relevant_mol_ids_logic, relevant_prot_ids_logic
        )
        local_mol_emb, local_prot_emb = slice_embeddings(
            l2g,
            num_local_mols,
            molecule_embeddings,
            protein_embeddings,
            molecule_feature_rows,
            protein_feature_rows,
        )
        local_id_to_type = build_local_id_to_type(l2g, id_mapper)

        # d. 将逻辑ID的训练图交互转换为局部ID（含 source_dataset 和 score）
        train_graph_quintuples_logic = (
            train_graph_store.get_mapped_positive_pairs_with_metadata(id_mapper)
        )
        local_train_quintuples = convert_quintuples_to_local(
            train_graph_quintuples_logic, g2l
        )

        # e. 实例化Builder并构建图
        builder = HeteroGraphBuilder(
            config=config,
            molecule_embeddings=local_mol_emb,
            protein_embeddings=local_prot_emb,
            local_id_to_type=local_id_to_type,
            protein_id_offset=num_local_mols,
            cold_start_entity_ids_local=convert_ids_to_local(
                cold_start_entity_ids_logic, g2l
            ),
        )
        builder.build(local_train_quintuples)
        local_graph_df = builder.get_graph()

        # f. 将图转换回全局ID空间并保存
        graph_schema = config.data_structure.schema.internal.graph_output
        global_graph_df = convert_dataframe_to_global(
            local_graph_df,
            source_col=graph_schema.source_node,
            target_col=graph_schema.target_node,
            local_to_global=l2g,
        )

        graph_output_path = graph_output_path_factory(
            prefix=fold_context.view_id, suffix="train"
        )
        hx.ensure_path_exists(graph_output_path)
        atomic_write_dataframe(graph_output_path, global_graph_df)

        logger.info(
            f"--> Graph for Fold {fold_context.fold_idx} saved to '{graph_output_path.name}' with {len(global_graph_df)} edges."
        )

    return audit_ledger
