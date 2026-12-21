# 文件: tests/pipelines/test_main_pipeline.py (全新集成测试版)

import json
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import hydra
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from helixpipe.analysis.scripts.validate_pipeline_output import (
    check_id_alignment,
    check_label_quality,
    check_network_health,
    check_structure,
)
from helixpipe.configs import register_all_schemas
from helixpipe.data_loader_strategy import load_datasets
from helixpipe.pipelines.compilation.physical_graph.validate_entities_step import (
    ValidateEntitiesData,
    ValidateEntitiesStepResult,
    build_validate_entities_metadata,
    run_validate_entities_step,
)
from helixpipe.pipelines.main_pipeline import prepare_physical_graph, process_data

# 导入所有需要的真实模块
from helixpipe.typing import AppConfig
from helixpipe.utils import get_path, register_hydra_resolvers

# 全局注册
register_all_schemas()
register_hydra_resolvers()


class TestMainPipeline(unittest.TestCase):
    def setUp(self):
        """为测试创建一个完全隔离的沙箱文件环境。"""
        self.test_dir = Path("./test_temp_main_pipeline").resolve()
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
        # 将包含伪造数据的目录复制到沙箱中
        shutil.copytree("tests/fixtures/mini_dti", self.test_dir / "data")

    def tearDown(self):
        """清理测试环境。"""
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def _get_test_config(self, overrides: list) -> AppConfig:
        """加载配置，并强制所有路径指向我们的沙箱。"""
        with hydra.initialize(config_path="../../conf", version_base=None):
            cfg = hydra.compose("config", overrides=overrides)

        cfg.global_paths.data_root = str(self.test_dir / "data")
        cfg.global_paths.cache_root = str(self.test_dir / "data" / "cache")
        return cast(AppConfig, cfg)

    def test_prepare_physical_graph_returns_failure_result_for_empty_entities(self):
        cfg = self._get_test_config(
            overrides=[
                "data_structure=bindingdb",
                "dataset_collection=baseline",
                "data_params=test_main_pipeline",
                "runtime.dump_physical_graph=false",
            ]
        )

        result = prepare_physical_graph(cfg, {})

        self.assertFalse(result.success)
        self.assertIn("No entities found", result.message or "")
        self.assertIsNone(result.id_mapper)
        self.assertIsNone(result.relation_store)
        self.assertIsNone(result.valid_entities_df)
        self.assertIsNone(result.audit_ledger)

    def test_prepare_physical_graph_can_create_standalone_audit_ledger(self):
        cfg = self._get_test_config(
            overrides=[
                "data_structure=bindingdb",
                "dataset_collection=baseline",
                "data_params=test_main_pipeline",
                "runtime.dump_physical_graph=false",
                "diagnostics.create_standalone_physical_graph_audit=true",
            ]
        )

        result = prepare_physical_graph(cfg, {})

        self.assertFalse(result.success)
        self.assertIsNotNone(result.audit_ledger)
        self.assertEqual(
            result.audit_ledger.metadata["run_scope"],
            "standalone_physical_graph_compilation",
        )

    def test_validate_entities_metadata_uses_step_overview_counts(self):
        enriched_df = pd.DataFrame(
            {
                "entity_id": [101, 102, "P05067"],
                "entity_type": ["drug", "drug", "protein"],
            }
        )
        valid_df = enriched_df[enriched_df["entity_id"].isin([101, "P05067"])]
        metadata = build_validate_entities_metadata(
            enriched_df=enriched_df,
            valid_df=valid_df,
        )

        self.assertEqual(metadata["input_count"], 3)
        self.assertEqual(metadata["output_count"], 2)
        self.assertEqual(metadata["dropped_count"], 1)
        self.assertEqual(metadata["view_kind"], "entity_validation_overview")

    @patch(
        "helixpipe.pipelines.compilation.physical_graph.validate_entities_step.ProteinEntityValidator"
    )
    @patch(
        "helixpipe.pipelines.compilation.physical_graph.validate_entities_step.MoleculePropertyFilterer"
    )
    @patch(
        "helixpipe.pipelines.compilation.physical_graph.validate_entities_step.MoleculeEntityValidator"
    )
    def test_validate_entities_step_dispatches_by_node_ontology_category(
        self, mock_molecule_cls, mock_property_filter_cls, mock_protein_cls
    ):
        cfg = OmegaConf.create(
            {
                "knowledge_graph": {
                    "node_ontology": {
                        "drug": {"category": "molecule", "priority": 0},
                        "enzyme": {"category": "protein", "priority": 10},
                        "disease": {"category": "disease", "priority": 30},
                    }
                }
            }
        )
        enriched_df = pd.DataFrame(
            {
                "entity_id": ["D1", "E1", "X1"],
                "entity_type": ["drug", "enzyme", "disease"],
                "structure": ["CCO", "MKTLL", None],
            }
        )

        def validation_result(df):
            return SimpleNamespace(
                data=SimpleNamespace(
                    valid_mask=pd.Series(True, index=df.index, dtype=bool)
                ),
                audit_facts=(),
            )

        mock_molecule_cls.return_value.validate.side_effect = lambda df: (
            validation_result(df)
        )
        mock_property_filter_cls.return_value.filter.side_effect = lambda df: (
            validation_result(df)
        )
        mock_protein_cls.return_value.validate.side_effect = lambda df: (
            validation_result(df)
        )

        result = run_validate_entities_step(enriched_df, cast(AppConfig, cfg))

        molecule_df = mock_molecule_cls.return_value.validate.call_args.args[0]
        property_df = mock_property_filter_cls.return_value.filter.call_args.args[0]
        protein_df = mock_protein_cls.return_value.validate.call_args.args[0]
        self.assertEqual(molecule_df["entity_type"].tolist(), ["drug"])
        self.assertEqual(property_df["entity_type"].tolist(), ["drug"])
        self.assertEqual(protein_df["entity_type"].tolist(), ["enzyme"])
        self.assertEqual(
            result.data.valid_entities_df["entity_id"].tolist(), ["D1", "E1"]
        )
        self.assertEqual(result.metadata["input_count"], 3)
        self.assertEqual(result.metadata["output_count"], 2)
        self.assertEqual(result.metadata["dropped_count"], 1)
        self.assertEqual(len(result.warnings), 1)
        warning = result.warnings[0]
        self.assertEqual(warning.code, "unrouted_entity_type")
        self.assertEqual(warning.owner, "validate_entities")
        self.assertEqual(warning.count, 1)
        self.assertEqual(
            warning.metadata["unrouted_entity_type_counts"], {"disease": 1}
        )
        self.assertEqual(
            warning.affected_record_samples,
            [{"entity_id": "X1", "entity_type": "disease", "structure": None}],
        )

    def test_validate_entities_step_requires_dti_entity_categories(self):
        cfg = OmegaConf.create(
            {
                "knowledge_graph": {
                    "node_ontology": {
                        "drug": {"category": "molecule", "priority": 0},
                        "protein": {"category": "protein", "priority": 10},
                    }
                }
            }
        )

        cases = [
            pd.DataFrame({"entity_id": ["D1"], "entity_type": ["drug"]}),
            pd.DataFrame({"entity_id": ["P1"], "entity_type": ["protein"]}),
        ]

        for enriched_df in cases:
            with self.subTest(entity_types=enriched_df["entity_type"].tolist()):
                with self.assertRaisesRegex(ValueError, "requires both molecule"):
                    run_validate_entities_step(enriched_df, cast(AppConfig, cfg))

    # 使用 @patch 装饰器来模拟所有外部和耗时的调用
    @patch("helixpipe.pipelines.compilation.physical_graph.pipeline.StructureProvider")
    @patch("helixpipe.pipelines.compilation.feature_pipeline.extract_features")
    @patch(
        "helixpipe.pipelines.compilation.physical_graph.pipeline.run_validate_entities_step"
    )
    def test_end_to_end_pipeline_with_brenda(
        self,
        mock_validate_entities_step,
        mock_extract_features,
        mock_structure_provider_cls,
    ):
        print(
            "\n"
            + "=" * 80
            + "\n--- Running Test: End-to-End Main Pipeline (Correct Mocks) ---"
        )

        # --- 1. 准备 Mock ---

        # a. 模拟 StructureProvider
        mock_sp_instance = mock_structure_provider_cls.return_value
        mock_sp_instance.get_sequences.return_value = {
            "P00533": "SEQ_P00533",
            "P04637": "SEQ_P04637",
        }
        mock_sp_instance.get_smiles.return_value = {
            101: "CCO",
            102: "CCC",
            201: "C1=CC=C(C=C1)C(=O)O",
            202: "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        }

        # c. 模拟 extract_features
        def extract_features_side_effect(
            node_type, config, device, authoritative_ids, **kwargs
        ):
            print(
                f"--- [MOCK] Simulating feature extraction for {len(authoritative_ids)} '{node_type}' nodes. ---"
            )
            if node_type == "molecule":
                return {mid: torch.randn(128) for mid in authoritative_ids}
            elif node_type == "protein":
                return {pid: torch.randn(128) for pid in authoritative_ids}
            return {}

        mock_extract_features.side_effect = extract_features_side_effect

        # --- 2. 获取配置并运行 ---
        cfg = self._get_test_config(
            overrides=[
                "data_structure=bindingdb",
                "dataset_collection=brenda_aux",  # 加载brenda作为辅助
                "relations=DPL_sim",  # 打开所有边
                "data_params=test_main_pipeline",  # 使用一个特定的测试参数集
                "training.k_folds=1",  # 测试单折即可
                "runtime.dump_physical_graph=false",
                "runtime.verbose=1",
            ]
        )

        diagnostics_dir = self.test_dir / "diagnostics"
        cfg.diagnostics.enabled = True
        cfg.diagnostics.output.output_dir = str(diagnostics_dir)
        cfg.diagnostics.output.table_preview_rows = 1

        def smart_validation_mock(enriched_entities_df, config):
            print(
                "--- [SMART MOCK] Simulating entity validation by checking for non-null structures. ---"
            )

            # 1. 找到所有 structure 字段不是 None 的行
            valid_mask = enriched_entities_df["structure"].notna()

            # 2. 返回这些行的拷贝
            validated_df = enriched_entities_df[valid_mask].copy()

            print(
                f"--- [SMART MOCK] {len(validated_df)} / {len(enriched_entities_df)} entities passed mock validation."
            )
            return ValidateEntitiesStepResult(
                data=ValidateEntitiesData(valid_entities_df=validated_df),
                metadata=build_validate_entities_metadata(
                    enriched_df=enriched_entities_df,
                    valid_df=validated_df,
                ),
            )

        mock_validate_entities_step.side_effect = smart_validation_mock
        # a. 模拟主入口的调用流程
        processor_outputs = load_datasets(cfg)
        audit_ledger = process_data(cfg, processor_outputs)
        self.assertIn("validate_entities", audit_ledger.metadata["step_overviews"])

        # --- 3. 验证最终产出物 (以 fold_1 为例) ---
        print("\n--- Verifying pipeline outputs for Fold 1 ---")

        # a. 验证通用文件
        nodes_path = get_path(cfg, "processed.common.nodes_metadata")
        features_path = get_path(cfg, "processed.common.node_features")
        self.assertTrue(nodes_path.exists(), "nodes.csv was not created.")
        self.assertTrue(features_path.exists(), "node_features.npy was not created.")

        nodes_df = pd.read_csv(nodes_path)
        features_np = np.load(features_path)
        self.assertEqual(len(nodes_df), 5, "Incorrect number of nodes in nodes.csv.")
        self.assertEqual(
            features_np.shape[0],
            5,
            "Incorrect number of embeddings in node_features.npy.",
        )

        # b. 验证特定于fold的文件
        graph_path = get_path(
            cfg, "processed.specific.graph_template", prefix="fold_1", suffix="train"
        )()
        train_labels_path = get_path(
            cfg, "processed.specific.labels_template", prefix="fold_1", suffix="train"
        )()
        test_labels_path = get_path(
            cfg, "processed.specific.labels_template", prefix="fold_1", suffix="test"
        )()
        committed_graph_path = get_path(
            cfg,
            "processed.specific.graph_template",
            prefix="fold_1",
            suffix="committed_dti",
        )()
        committed_entities_path = committed_graph_path.with_name(
            f"{committed_graph_path.stem}_entities.csv"
        )
        manifest_path = graph_path.parent / "materialization_manifest.json"

        self.assertTrue(graph_path.exists(), "Graph file was not created.")
        self.assertTrue(
            train_labels_path.exists(), "Train labels file was not created."
        )
        self.assertTrue(test_labels_path.exists(), "Test labels file was not created.")
        self.assertTrue(committed_graph_path.exists())
        self.assertTrue(committed_entities_path.exists())
        self.assertTrue(manifest_path.exists())

        # c. (可选) 抽样检查文件内容
        graph_df = pd.read_csv(graph_path)

        self.assertGreater(len(graph_df), 0, "Graph file should not be empty.")

        train_df = pd.read_csv(train_labels_path)
        test_df = pd.read_csv(test_labels_path)
        total_positives = (train_df["label"] == 1).sum() + (test_df["label"] == 1).sum()
        self.assertEqual(
            total_positives,
            2,
            "Total positive samples in train/test labels is incorrect.",
        )
        self.assertEqual(set(train_df["label"]), {0, 1})
        self.assertEqual(set(test_df["label"]), {0, 1})

        committed_df = pd.read_csv(committed_graph_path)
        committed_pairs = set(zip(committed_df["source"], committed_df["target"]))
        train_positive_pairs = set(
            zip(
                train_df.loc[train_df["label"] == 1, "source"],
                train_df.loc[train_df["label"] == 1, "target"],
            )
        )
        self.assertTrue(train_positive_pairs.issubset(committed_pairs))
        committed_entities = pd.read_csv(committed_entities_path)
        self.assertEqual(set(committed_entities["node_type"]), {"drug", "protein"})
        connected_ids = set(committed_df["source"]) | set(committed_df["target"])
        self.assertTrue(connected_ids.issubset(set(committed_entities["global_id"])))
        self.assertGreater(len(committed_entities), len(connected_ids))

        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(
            manifest["run_id"], audit_ledger.metadata["materialization_run_id"]
        )

        for check in (
            check_structure(cfg, 1),
            check_label_quality(cfg, 1),
            check_id_alignment(cfg, 1),
            check_network_health(cfg, 1),
        ):
            self.assertEqual(check.status, "PASS", check.details)

        diagnostics_json_path = (
            diagnostics_dir
            / cfg.data_structure.name
            / cfg.data_params.name
            / cfg.relations.name
            / "physical_graph"
            / "helixpipe_diagnostics_physical_graph.json"
        )
        diagnostics_md_path = (
            diagnostics_dir
            / cfg.data_structure.name
            / cfg.data_params.name
            / cfg.relations.name
            / "physical_graph"
            / "helixpipe_diagnostics_physical_graph.md"
        )
        self.assertTrue(
            diagnostics_json_path.exists(), "Diagnostics JSON report was not created."
        )
        self.assertTrue(
            diagnostics_md_path.exists(),
            "Diagnostics Markdown report was not created.",
        )

        diagnostics_payload = json.loads(diagnostics_json_path.read_text())
        self.assertEqual(diagnostics_payload["stage"], "physical_graph")
        self.assertEqual(diagnostics_payload["table_rendering"]["preview_rows"], 1)
        self.assertFalse(diagnostics_payload["table_rendering"]["include_full_tables"])
        self.assertTrue(
            any(
                result["name"] == "basic_counts"
                for result in diagnostics_payload["results"]
            )
        )
        node_type_result = next(
            result
            for result in diagnostics_payload["results"]
            if result["name"] == "node_type_distribution"
        )
        node_type_table = node_type_result["tables"]["node_type_counts"]
        self.assertEqual(len(node_type_table["preview"]), 1)
        self.assertTrue(node_type_table["truncated"])
        self.assertNotIn("records", node_type_table)

        print("\n✅ End-to-End Main Pipeline test passed successfully!")

    @patch("helixpipe.pipelines.compilation.physical_graph.pipeline.StructureProvider")
    @patch("helixpipe.pipelines.compilation.feature_pipeline.extract_features")
    @patch(
        "helixpipe.pipelines.compilation.physical_graph.pipeline.run_validate_entities_step"
    )
    def test_ppi_pipeline_smoke(
        self,
        mock_validate_entities_step,
        mock_extract_features,
        mock_structure_provider_cls,
    ):
        """Smoke test: STRING PPI edges enter the graph as protein_protein_association."""
        print("\n" + "=" * 80 + "\n--- Running Test: PPI Pipeline Smoke Test ---")

        # --- 1. 准备 Mock (与 DTI 测试相同的蛋白质) ---
        mock_sp_instance = mock_structure_provider_cls.return_value
        mock_sp_instance.get_sequences.return_value = {
            "P00533": "SEQ_P00533",
            "P04637": "SEQ_P04637",
        }
        mock_sp_instance.get_smiles.return_value = {
            101: "CCO",
            102: "CCC",
            201: "C1=CC=C(C=C1)C(=O)O",
            202: "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        }

        def extract_features_side_effect(
            node_type, config, device, authoritative_ids, **kwargs
        ):
            if node_type == "molecule":
                return {mid: torch.randn(128) for mid in authoritative_ids}
            elif node_type == "protein":
                return {pid: torch.randn(128) for pid in authoritative_ids}
            return {}

        mock_extract_features.side_effect = extract_features_side_effect

        def smart_validation_mock(enriched_entities_df, config):
            valid_mask = enriched_entities_df["structure"].notna()
            validated_df = enriched_entities_df[valid_mask].copy()
            return ValidateEntitiesStepResult(
                data=ValidateEntitiesData(valid_entities_df=validated_df),
                metadata=build_validate_entities_metadata(
                    enriched_df=enriched_entities_df,
                    valid_df=validated_df,
                ),
            )

        mock_validate_entities_step.side_effect = smart_validation_mock

        # --- 2. 配置: 加载 stringdb 辅助数据, 启用 PPI 边 ---
        cfg = self._get_test_config(
            overrides=[
                "data_structure=bindingdb",
                "dataset_collection=stringdb_aux",
                "relations=DPL_PPI_sim",  # 启用 protein_protein_association
                "data_params=test_main_pipeline",
                "training.k_folds=1",
                "runtime.dump_physical_graph=false",
                "runtime.verbose=1",
            ]
        )
        cfg.diagnostics.enabled = False

        processor_outputs = load_datasets(cfg)
        process_data(cfg, processor_outputs)

        # --- 3. 验证 PPI 边存在 ---
        graph_path = get_path(
            cfg, "processed.specific.graph_template", prefix="fold_1", suffix="train"
        )()
        self.assertTrue(graph_path.exists(), "Graph file was not created.")

        graph_df = pd.read_csv(graph_path)
        ppi_edges = graph_df[graph_df["edge_type"] == "protein_protein_association"]
        self.assertGreater(
            len(ppi_edges), 0, "No protein_protein_association edges in graph."
        )
        # 验证 score 列存在且已归一化
        self.assertIn("score", graph_df.columns)
        self.assertTrue(
            (ppi_edges["score"] >= 0).all() and (ppi_edges["score"] <= 1).all(),
            "PPI edge scores should be normalized to [0, 1].",
        )

        print("\n✅ PPI Pipeline Smoke Test passed!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
