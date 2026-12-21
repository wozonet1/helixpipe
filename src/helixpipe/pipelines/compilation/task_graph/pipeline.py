import logging
from typing import Optional

import numpy as np
import pandas as pd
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

    # 5. 负样本必须排除 HelixPipe 仍认定为 positive 的完整权威总体，不能只看
    #    本次 sampled_store，否则被上游抽样排除的正例可能被重新标成负例。
    global_positive_pairs_auth = {
        (
            row[pure_interaction_store._schema.source_id],
            row[pure_interaction_store._schema.target_id],
        )
        for _, row in pure_interaction_store.dataframe.iterrows()
    }

    evaluation_scope = config.training.coldstart.evaluation_scope
    if evaluation_scope is None:
        raise RuntimeError("evaluation_scope is not specified after task partitioning")
    task_auth_ids = executor.select_entities(
        evaluation_scope.source_selector
    ) | executor.select_entities(evaluation_scope.target_selector)
    task_logic_ids = {
        id_mapper.auth_id_to_logic_id_map[auth_id]
        for auth_id in task_auth_ids
        if auth_id in id_mapper.auth_id_to_logic_id_map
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
        train_targets_df, test_targets_df = label_manager.generate_and_save(
            train_labels_store=train_labels_store,
            test_store=test_store,
        )

        labels_schema = config.data_structure.schema.internal.labeled_edges_output
        for split_name, targets_df in (
            ("train", train_targets_df),
            ("test", test_targets_df),
        ):
            if not set(targets_df[labels_schema.label].unique()).issubset({0, 1}):
                raise ValueError(f"Fold {fold_idx} {split_name} labels are not binary")
            target_ids = set(targets_df[labels_schema.source_node]) | set(
                targets_df[labels_schema.target_node]
            )
            outside = target_ids - task_logic_ids
            if outside:
                raise ValueError(
                    f"Fold {fold_idx} {split_name} targets contain entities outside "
                    f"the task entity universe: {sorted(outside)[:10]}"
                )

        # c. 构建局部 ID 映射和 embedding 切片
        relevant_auth_ids = train_graph_store.get_all_entity_auth_ids() | task_auth_ids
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
        if len(local_train_quintuples) != len(train_graph_quintuples_logic):
            raise ValueError(
                f"Fold {fold_idx} graph conversion dropped required relation endpoints"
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

        # g. 额外形成 NASNet 主 baseline 的 committed train-positive DTI graph。
        #    这里不从 mixed graph 过滤，因为 exporter 不拥有 scope 决策；它直接消费
        #    split producer 已经给出的 train target positives。
        train_target_quintuples_logic = (
            train_labels_store.get_mapped_positive_pairs_with_metadata(id_mapper)
        )
        local_train_target_quintuples = convert_quintuples_to_local(
            train_target_quintuples_logic, g2l
        )
        if len(local_train_target_quintuples) != len(train_target_quintuples_logic):
            raise ValueError(
                f"Fold {fold_idx} committed DTI conversion dropped target endpoints"
            )
        committed_builder = HeteroGraphBuilder(
            config=config,
            molecule_embeddings=local_mol_emb,
            protein_embeddings=local_prot_emb,
            local_id_to_type=local_id_to_type,
            protein_id_offset=num_local_mols,
            cold_start_entity_ids_local=convert_ids_to_local(
                cold_start_entity_ids_logic, g2l
            ),
        )
        committed_builder.add_interaction_edges(
            local_train_target_quintuples, require_all=True
        )
        local_committed_df = committed_builder.get_graph()
        committed_df = convert_dataframe_to_global(
            local_committed_df,
            source_col=graph_schema.source_node,
            target_col=graph_schema.target_node,
            local_to_global=l2g,
        )
        actual_pairs = set(
            zip(
                committed_df[graph_schema.source_node],
                committed_df[graph_schema.target_node],
            )
        )
        missing_pairs = {
            (source, target)
            for source, target, *_rest in train_target_quintuples_logic
            if (source, target) not in actual_pairs
            and (target, source) not in actual_pairs
        }
        if missing_pairs:
            raise ValueError(
                f"Fold {fold_idx} committed graph misses {len(missing_pairs)} "
                f"train-positive target pairs: {sorted(missing_pairs)[:10]}"
            )

        committed_path = graph_output_path_factory(
            prefix=fold_context.view_id, suffix="committed_dti"
        )
        atomic_write_dataframe(committed_path, committed_df)

        entity_rows = [
            {
                "global_id": logic_id,
                "node_type": id_mapper.logic_id_to_type_map[logic_id],
            }
            for logic_id in sorted(task_logic_ids)
        ]
        entity_universe_path = committed_path.with_name(
            f"{committed_path.stem}_entities.csv"
        )
        atomic_write_dataframe(entity_universe_path, pd.DataFrame(entity_rows))

    return audit_ledger
