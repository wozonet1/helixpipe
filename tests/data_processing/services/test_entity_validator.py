# tests/data_processing/services/test_entity_validator.py

import unittest
from unittest.mock import patch

import pandas as pd
from omegaconf import OmegaConf

from helixpipe.data_processing.services.capabilities.molecular_properties import (
    COL_IS_PAINS,
    COL_LOGP,
    COL_MW,
    MolecularPropertyCalculationResult,
)
from helixpipe.data_processing.services.components.entity_validation import (
    MoleculeEntityValidator,
    ProteinEntityValidator,
    validate_and_filter_entities,
)
from helixpipe.data_processing.services.components.molecule_property_filtering import (
    MoleculePropertyFilterer,
)


# --- 辅助函数：快速构建 Mock 配置 ---
def create_mock_config(global_mw_max=500, bindingdb_mw_max=None, brenda_enabled=True):
    """
    创建一个包含全局配置和特定数据源配置的 Mock AppConfig。
    """
    # 1. 定义字典结构
    conf_dict = {
        "runtime": {"verbose": 0, "cpus": 1},
        "knowledge_graph": {
            "node_types": {
                "drug": "drug",
                "ligand": "ligand",
                "protein": "protein",
                "ligand_endo": "endogenous_ligand",
                "ligand_exo": "exogenous_ligand",
            }
        },
        "data_params": {
            "filtering": {
                "enabled": True,
                "apply_pains_filter": True,
                "molecular_weight": {"max": global_mw_max},
            },
            # BindingDB 配置
            "bindingdb": {
                "filtering": {
                    "enabled": True,
                    "apply_pains_filter": True,
                    "molecular_weight": {"max": bindingdb_mw_max}
                    if bindingdb_mw_max
                    else None,
                }
                if bindingdb_mw_max
                else None
            },
            # BRENDA 配置
            "brenda": {
                "filtering": {
                    "enabled": brenda_enabled,  # 用于测试禁用过滤的场景
                    "molecular_weight": {"max": 100},  # 故意设得很小，看是否被忽略
                }
            },
            # GtoPdb (未配置，测试默认行为)
            "gtopdb": None,
        },
    }
    # 2. 转换为 DictConfig 以支持点号访问 (config.data_params.bindingdb...)
    return OmegaConf.create(conf_dict)


def _passed_ids(input_df, result):
    return set(input_df.loc[result.data.valid_mask, "entity_id"])


class TestMoleculePropertyFiltererSourceAware(unittest.TestCase):
    def setUp(self):
        # 准备测试数据：包含不同来源、不同分子量的实体
        self.entities_df = pd.DataFrame(
            {
                "entity_id": [101, 102, 103, 104, 105],
                "entity_type": ["drug"] * 5,
                "structure": [
                    "C",  # 1. MW ~16 (极小)
                    "C" * 40,  # 2. MW ~560 (中等，>500)
                    "C" * 80,  # 3. MW ~1100 (巨大)
                    "C" * 40,  # 4. MW ~560
                    "C" * 80,  # 5. MW ~1100
                ],
                "source_dataset": [
                    ["other"],  # 101: 仅全局规则
                    ["other"],  # 102: 仅全局规则
                    ["bindingdb"],  # 103: BindingDB 来源
                    ["bindingdb", "other"],  # 104: BindingDB + 其他
                    ["brenda"],  # 105: BRENDA 来源
                ],
            }
        )

    def test_source_aware_relaxation(self):
        """
        测试核心逻辑：来源感知放宽 (Source-Aware Relaxation).
        """
        print("\n--- Running Test: Source-Aware Filtering Logic ---")

        # --- 场景配置 ---
        # 全局限制: MW <= 500
        # BindingDB 限制: MW <= 1200 (放宽)
        # BRENDA: 禁用过滤 (完全放行)
        cfg = create_mock_config(
            global_mw_max=500, bindingdb_mw_max=1200, brenda_enabled=False
        )

        # --- 执行测试 ---
        result = MoleculePropertyFilterer(config=cfg).filter(self.entities_df)
        passed_ids = _passed_ids(self.entities_df, result)

        print(f"  Passed IDs: {passed_ids}")

        # --- 断言分析 ---

        # 1. ID 101 (MW~16): 来源 'other'。
        #    规则：全局 (Max 500)。
        #    结果：Pass (16 < 500)。
        self.assertIn(101, passed_ids, "ID 101 should pass global rules.")

        # 2. ID 102 (MW~560): 来源 'other'。
        #    规则：全局 (Max 500)。
        #    结果：Fail (560 > 500)。
        self.assertNotIn(102, passed_ids, "ID 102 should fail global rules.")

        # 3. ID 103 (MW~1100): 来源 'bindingdb'。
        #    规则：max(全局 500, BindingDB 1200) = 1200。
        #    结果：Pass (1100 < 1200)。
        #    【关键】：这证明了 BindingDB 的宽松配置覆盖了全局严格配置。
        self.assertIn(
            103, passed_ids, "ID 103 should pass due to BindingDB relaxation."
        )

        # 4. ID 104 (MW~560): 来源 'bindingdb', 'other'。
        #    规则：max(全局 500, BindingDB 1200, Other用全局) = 1200。
        #    结果：Pass (560 < 1200)。
        #    【关键】：只要有一个来源允许，就应该通过。
        self.assertIn(
            104, passed_ids, "ID 104 should pass due to partial BindingDB source."
        )

        # 5. ID 105 (MW~1100): 来源 'brenda'。
        #    规则：BRENDA 禁用过滤 -> 阈值无限大。
        #    结果：Pass。
        self.assertIn(
            105, passed_ids, "ID 105 should pass because BRENDA filtering is disabled."
        )
        self.assertEqual(len(result.audit_facts), 1)
        fact = result.audit_facts[0]
        self.assertEqual(fact.context.component, "MoleculePropertyFilterer")
        self.assertEqual(fact.subject_selector.auth_ids, ("102",))
        self.assertEqual(fact.subject_selector.node_types, ("drug",))
        self.assertEqual(fact.subject_selector.node_categories, ("molecule",))
        self.assertEqual(fact.subject_selector.sources, ("other",))
        self.assertEqual(fact.event.event_type, "dropped")
        self.assertEqual(fact.event.event_code, "molecule_property_criteria_failed")
        self.assertEqual(fact.event.condition_code, "MW_above_max")
        failure = fact.event.detail["failures"][0]
        self.assertEqual(failure["code"], "MW_above_max")
        self.assertGreater(failure["observed_value"], 500.0)
        self.assertEqual(failure["threshold"], 500.0)
        self.assertEqual(failure["policy_sources"], ["global"])

        print("  ✅ All source-aware logic verified.")

    def test_global_fallback(self):
        """
        测试：当来源没有特殊配置时，是否正确回退到全局配置。
        """
        print("\n--- Running Test: Global Fallback ---")

        # 配置：全局 500，BindingDB 没有配置 (None)
        cfg = create_mock_config(global_mw_max=500, bindingdb_mw_max=None)

        # 数据：ID 103 (MW~1100), 来源 bindingdb
        df = self.entities_df[self.entities_df["entity_id"] == 103]

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        # 结果：应该被过滤，因为 BindingDB 没有配置，回退使用全局 500，而 1100 > 500。
        self.assertTrue(
            not result.data.valid_mask.any(),
            "ID 103 should fail when BindingDB has no specific config.",
        )
        print("  ✅ Global fallback verified.")

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_disabled_filters_skip_property_calculation(self, mock_calc_props):
        """禁用所有分子属性过滤时，不应计算 RDKit properties。"""
        cfg = OmegaConf.create(
            {
                "runtime": {"verbose": 0, "cpus": 1},
                "knowledge_graph": {
                    "node_types": {
                        "drug": "drug",
                        "ligand": "ligand",
                        "protein": "protein",
                        "ligand_endo": "endogenous_ligand",
                        "ligand_exo": "exogenous_ligand",
                    }
                },
                "data_params": {
                    "filtering": {"enabled": False},
                    "bindingdb": None,
                    "brenda": {"filtering": {"enabled": False}},
                    "gtopdb": None,
                },
            }
        )
        df = self.entities_df[self.entities_df["entity_id"].isin([101, 102])]

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertEqual(_passed_ids(df, result), {101, 102})
        mock_calc_props.assert_not_called()

    def test_source_filtering_configs_are_discovered(self):
        """新的 source params 只要暴露 filtering 字段，就应参与来源感知策略。"""
        cfg = OmegaConf.create(
            {
                "runtime": {"verbose": 0, "cpus": 1},
                "knowledge_graph": {
                    "node_types": {
                        "drug": "drug",
                        "ligand": "ligand",
                        "protein": "protein",
                        "ligand_endo": "endogenous_ligand",
                        "ligand_exo": "exogenous_ligand",
                    }
                },
                "data_params": {
                    "filtering": {
                        "enabled": True,
                        "molecular_weight": {"max": 100},
                    },
                    "chembl": {"filtering": {"enabled": False}},
                },
            }
        )
        df = pd.DataFrame(
            {
                "entity_id": [201],
                "entity_type": ["drug"],
                "structure": ["C" * 80],
                "source_dataset": [["chembl"]],
            }
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertEqual(_passed_ids(df, result), {201})

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_property_calculation_failure_has_its_own_event(
        self, mock_calculate_properties
    ):
        cfg = create_mock_config()
        df = pd.DataFrame(
            {
                "entity_id": [301],
                "entity_type": ["drug"],
                "structure": ["not-a-smiles"],
                "source_dataset": [["bindingdb"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame(),
            failure_codes_by_row={0: "invalid_smiles"},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertFalse(result.data.valid_mask.iloc[0])
        self.assertEqual(len(result.audit_facts), 1)
        fact = result.audit_facts[0]
        self.assertEqual(fact.event.event_code, "molecule_property_calculation_failed")
        self.assertEqual(fact.event.condition_code, "invalid_smiles")
        self.assertEqual(fact.event.detail, {})

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_criteria_audit_keeps_effective_threshold_and_policy_source(
        self, mock_calculate_properties
    ):
        cfg = create_mock_config(global_mw_max=500, bindingdb_mw_max=1200)
        df = pd.DataFrame(
            {
                "entity_id": [401, 402],
                "entity_type": ["drug", "drug"],
                "structure": ["C", "CC"],
                "source_dataset": [["other"], ["bindingdb"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame(
                {
                    COL_MW: [600.0, 1300.0],
                    COL_IS_PAINS: [False, False],
                },
                index=[0, 1],
            ),
            failure_codes_by_row={},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertFalse(result.data.valid_mask.any())
        self.assertEqual(
            [fact.event.detail for fact in result.audit_facts],
            [
                {
                    "failures": [
                        {
                            "code": "MW_above_max",
                            "observed_value": 600.0,
                            "threshold": 500.0,
                            "policy_sources": ["global"],
                        }
                    ]
                },
                {
                    "failures": [
                        {
                            "code": "MW_above_max",
                            "observed_value": 1300.0,
                            "threshold": 1200.0,
                            "policy_sources": ["bindingdb"],
                        }
                    ]
                },
            ],
        )

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_equal_source_thresholds_keep_all_effective_policy_sources(
        self, mock_calculate_properties
    ):
        cfg = create_mock_config(global_mw_max=500, bindingdb_mw_max=1200)
        cfg.data_params.chembl = {
            "filtering": {
                "enabled": True,
                "molecular_weight": {"max": 1200},
            }
        }
        df = pd.DataFrame(
            {
                "entity_id": [451],
                "entity_type": ["drug"],
                "structure": ["C"],
                "source_dataset": [["bindingdb", "chembl"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame(
                {COL_MW: [1300.0], COL_IS_PAINS: [False]}, index=[0]
            ),
            failure_codes_by_row={},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertEqual(
            result.audit_facts[0].event.detail["failures"][0],
            {
                "code": "MW_above_max",
                "observed_value": 1300.0,
                "threshold": 1200.0,
                "policy_sources": ["bindingdb", "chembl"],
            },
        )

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_multiple_source_policies_choose_the_most_permissive_threshold(
        self, mock_calculate_properties
    ):
        cfg = create_mock_config(global_mw_max=500, bindingdb_mw_max=1200)
        cfg.data_params.chembl = {
            "filtering": {
                "enabled": True,
                "molecular_weight": {"max": 1000},
            }
        }
        df = pd.DataFrame(
            {
                "entity_id": [454],
                "entity_type": ["drug"],
                "structure": ["C"],
                "source_dataset": [["bindingdb", "chembl"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame(
                {COL_MW: [1300.0], COL_IS_PAINS: [False]}, index=[0]
            ),
            failure_codes_by_row={},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertEqual(
            result.audit_facts[0].event.detail["failures"][0],
            {
                "code": "MW_above_max",
                "observed_value": 1300.0,
                "threshold": 1200.0,
                "policy_sources": ["bindingdb"],
            },
        )

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_source_relaxation_keeps_global_provenance_for_unconfigured_criterion(
        self, mock_calculate_properties
    ):
        cfg = create_mock_config(global_mw_max=500, bindingdb_mw_max=1200)
        cfg.data_params.filtering.logp = {"max": 3}
        df = pd.DataFrame(
            {
                "entity_id": [452],
                "entity_type": ["drug"],
                "structure": ["C"],
                "source_dataset": [["bindingdb"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame(
                {COL_MW: [600.0], COL_LOGP: [4.0], COL_IS_PAINS: [False]},
                index=[0],
            ),
            failure_codes_by_row={},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        fact = result.audit_facts[0]
        self.assertFalse(result.data.valid_mask.iloc[0])
        self.assertEqual(fact.event.condition_code, "LogP_above_max")
        self.assertEqual(
            fact.event.detail["failures"],
            [
                {
                    "code": "LogP_above_max",
                    "observed_value": 4.0,
                    "threshold": 3.0,
                    "policy_sources": ["global"],
                }
            ],
        )

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_source_can_disable_global_pains_criterion(self, mock_calculate_properties):
        cfg = create_mock_config(global_mw_max=500, bindingdb_mw_max=1200)
        cfg.data_params.bindingdb.filtering.apply_pains_filter = False
        df = pd.DataFrame(
            {
                "entity_id": [453],
                "entity_type": ["drug"],
                "structure": ["C"],
                "source_dataset": [["bindingdb"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame({COL_MW: [100.0], COL_IS_PAINS: [True]}, index=[0]),
            failure_codes_by_row={},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertTrue(result.data.valid_mask.iloc[0])
        self.assertEqual(result.audit_facts, ())

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_equal_pains_policies_keep_all_effective_policy_sources(
        self, mock_calculate_properties
    ):
        cfg = create_mock_config(global_mw_max=500, bindingdb_mw_max=1200)
        df = pd.DataFrame(
            {
                "entity_id": [455],
                "entity_type": ["drug"],
                "structure": ["C"],
                "source_dataset": [["bindingdb"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame({COL_MW: [100.0], COL_IS_PAINS: [True]}, index=[0]),
            failure_codes_by_row={},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertEqual(
            result.audit_facts[0].event.detail["failures"],
            [
                {
                    "code": "is_pains",
                    "observed_value": True,
                    "policy_sources": ["global", "bindingdb"],
                }
            ],
        )

    @patch(
        "helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer.calculate_molecular_properties"
    )
    def test_multiple_criteria_failures_share_one_drop_fact(
        self, mock_calculate_properties
    ):
        cfg = create_mock_config(global_mw_max=500)
        cfg.data_params.filtering.logp = {"max": 3}
        df = pd.DataFrame(
            {
                "entity_id": [501],
                "entity_type": ["drug"],
                "structure": ["C"],
                "source_dataset": [["other"]],
            }
        )
        mock_calculate_properties.return_value = MolecularPropertyCalculationResult(
            properties=pd.DataFrame(
                {
                    COL_MW: [600.0],
                    COL_LOGP: [4.0],
                    COL_IS_PAINS: [False],
                },
                index=[0],
            ),
            failure_codes_by_row={},
        )

        result = MoleculePropertyFilterer(config=cfg).filter(df)

        self.assertEqual(len(result.audit_facts), 1)
        fact = result.audit_facts[0]
        self.assertIsNone(fact.event.condition_code)
        self.assertEqual(
            fact.event.detail,
            {
                "failures": [
                    {
                        "code": "MW_above_max",
                        "observed_value": 600.0,
                        "threshold": 500.0,
                        "policy_sources": ["global"],
                    },
                    {
                        "code": "LogP_above_max",
                        "observed_value": 4.0,
                        "threshold": 3.0,
                        "policy_sources": ["global"],
                    },
                ]
            },
        )


class TestMoleculeEntityValidatorIdentity(unittest.TestCase):
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.get_valid_pubchem_cids"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.validate_smiles_structure"
    )
    def test_molecule_validator_only_checks_identity_and_structure(
        self, mock_validate_smiles, mock_get_cids
    ):
        """分子 validator 不再执行理化性质过滤。"""
        mock_get_cids.return_value = {101}
        mock_validate_smiles.return_value = pd.Series(["C", None], index=[0, 1])
        cfg = create_mock_config(global_mw_max=1)
        df = pd.DataFrame(
            {
                "entity_id": [101, 102],
                "entity_type": ["drug", "drug"],
                "structure": ["C", "invalid"],
                "source_dataset": [["bindingdb"], ["bindingdb"]],
            }
        )

        result = MoleculeEntityValidator(config=cfg).validate(df)

        self.assertEqual(_passed_ids(df, result), {101})
        self.assertEqual(len(result.audit_facts), 1)
        fact = result.audit_facts[0]
        self.assertEqual(fact.context.component, "MoleculeEntityValidator")
        self.assertEqual(fact.subject_selector.auth_ids, ("102",))
        self.assertEqual(fact.event.event_code, "failed_molecule_identity_or_structure")


class TestProteinEntityValidatorLayeredValidation(unittest.TestCase):
    """测试蛋白质的来源感知分层过滤。"""

    @patch(
        "helixpipe.data_processing.services.components.entity_validation.validate_protein_structure"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.get_human_uniprot_whitelist"
    )
    def test_string_proteins_bypass_whitelist(self, mock_whitelist, mock_structure):
        """纯 STRING 来源的蛋白应跳过白名单，只做格式验证。"""
        mock_whitelist.return_value = {"P05067"}  # 白名单只有一个
        mock_structure.return_value = pd.Series([True, True], index=[0, 1])

        cfg = OmegaConf.create(
            {
                "runtime": {"verbose": 0},
                "knowledge_graph": {
                    "node_types": {
                        "drug": "drug",
                        "ligand": "ligand",
                        "protein": "protein",
                        "ligand_endo": "endogenous_ligand",
                        "ligand_exo": "exogenous_ligand",
                    }
                },
            }
        )
        df = pd.DataFrame(
            {
                "entity_id": ["P05067", "P99999"],  # P99999 不在白名单
                "entity_type": ["protein", "protein"],
                "structure": ["MKTLL", "MKTLL"],
                "source_dataset": [["stringdb"], ["stringdb"]],  # 都是 STRING
            }
        )

        result = ProteinEntityValidator(config=cfg).validate(df)
        passed = _passed_ids(df, result)
        self.assertEqual(passed, {"P05067", "P99999"})  # 两个都应通过
        self.assertEqual(result.audit_facts, ())
        # 白名单不应被调用（因为没有非 STRING 蛋白）
        mock_whitelist.assert_not_called()

    @patch(
        "helixpipe.data_processing.services.components.entity_validation.validate_protein_structure"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.get_human_uniprot_whitelist"
    )
    def test_non_string_proteins_use_whitelist(self, mock_whitelist, mock_structure):
        """非 STRING 来源的蛋白应走白名单验证。"""
        mock_whitelist.return_value = {"P05067"}
        mock_structure.return_value = pd.Series([True, True], index=[0, 1])

        cfg = OmegaConf.create(
            {
                "runtime": {"verbose": 0},
                "knowledge_graph": {
                    "node_types": {
                        "drug": "drug",
                        "ligand": "ligand",
                        "protein": "protein",
                        "ligand_endo": "endogenous_ligand",
                        "ligand_exo": "exogenous_ligand",
                    }
                },
            }
        )
        df = pd.DataFrame(
            {
                "entity_id": ["P05067", "P99999"],
                "entity_type": ["protein", "protein"],
                "structure": ["MKTLL", "MKTLL"],
                "source_dataset": [["bindingdb"], ["bindingdb"]],  # 都是 DTI 来源
            }
        )

        result = ProteinEntityValidator(config=cfg).validate(df)
        passed = _passed_ids(df, result)
        self.assertEqual(passed, {"P05067"})  # 只有白名单中的通过
        self.assertEqual(len(result.audit_facts), 1)
        self.assertEqual(
            result.audit_facts[0].context.component, "ProteinEntityValidator"
        )
        self.assertEqual(
            result.audit_facts[0].event.event_code, "failed_protein_validation"
        )

    @patch(
        "helixpipe.data_processing.services.components.entity_validation.validate_protein_structure"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.get_human_uniprot_whitelist"
    )
    def test_mixed_source_proteins_use_strict(self, mock_whitelist, mock_structure):
        """同时来自 STRING 和 DTI 的蛋白应走严格白名单验证。"""
        mock_whitelist.return_value = {"P05067"}
        mock_structure.return_value = pd.Series([True, True], index=[0, 1])

        cfg = OmegaConf.create(
            {
                "runtime": {"verbose": 0},
                "knowledge_graph": {
                    "node_types": {
                        "drug": "drug",
                        "ligand": "ligand",
                        "protein": "protein",
                        "ligand_endo": "endogenous_ligand",
                        "ligand_exo": "exogenous_ligand",
                    }
                },
            }
        )
        df = pd.DataFrame(
            {
                "entity_id": ["P05067", "P99999"],
                "entity_type": ["protein", "protein"],
                "structure": ["MKTLL", "MKTLL"],
                "source_dataset": [
                    ["stringdb", "bindingdb"],
                    ["stringdb"],
                ],  # 混合 vs 纯 STRING
            }
        )

        result = ProteinEntityValidator(config=cfg).validate(df)
        passed = _passed_ids(df, result)
        # P05067: 混合来源 → 严格验证 → 在白名单中 → 通过
        # P99999: 纯 STRING → 格式验证 → 通过
        self.assertEqual(passed, {"P05067", "P99999"})

    @patch(
        "helixpipe.data_processing.services.components.entity_validation.validate_protein_structure"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.get_human_uniprot_whitelist"
    )
    def test_string_invalid_format_rejected(self, mock_whitelist, mock_structure):
        """纯 STRING 来源但格式非法的蛋白应被拒绝。"""
        mock_whitelist.return_value = set()
        mock_structure.return_value = pd.Series([True, True], index=[0, 1])

        cfg = OmegaConf.create(
            {
                "runtime": {"verbose": 0},
                "knowledge_graph": {
                    "node_types": {
                        "drug": "drug",
                        "ligand": "ligand",
                        "protein": "protein",
                        "ligand_endo": "endogenous_ligand",
                        "ligand_exo": "exogenous_ligand",
                    }
                },
            }
        )
        df = pd.DataFrame(
            {
                "entity_id": ["P05067", "INVALID_ID"],
                "entity_type": ["protein", "protein"],
                "structure": ["MKTLL", "MKTLL"],
                "source_dataset": [["stringdb"], ["stringdb"]],
            }
        )

        result = ProteinEntityValidator(config=cfg).validate(df)
        passed = _passed_ids(df, result)
        self.assertEqual(passed, {"P05067"})  # 非法格式被拒绝


class TestValidateAndFilterEntitiesFacade(unittest.TestCase):
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.get_valid_pubchem_cids"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.validate_smiles_structure"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.validate_protein_structure"
    )
    @patch(
        "helixpipe.data_processing.services.components.entity_validation.get_human_uniprot_whitelist"
    )
    def test_facade_combines_molecule_and_protein_validators(
        self, mock_whitelist, mock_protein_structure, mock_smiles, mock_cids
    ):
        mock_cids.return_value = {101}
        mock_smiles.side_effect = lambda s: s
        mock_whitelist.return_value = {"P05067"}
        mock_protein_structure.return_value = pd.Series([True, True], index=[2, 3])

        cfg = create_mock_config()
        df = pd.DataFrame(
            {
                "entity_id": [101, 102, "P05067", "P99999"],
                "entity_type": ["drug", "drug", "protein", "protein"],
                "structure": ["C", "C", "MKTLL", "MKTLL"],
                "source_dataset": [
                    ["bindingdb"],
                    ["bindingdb"],
                    ["bindingdb"],
                    ["bindingdb"],
                ],
            }
        )

        result = validate_and_filter_entities(df, cfg)

        self.assertEqual(set(result["entity_id"]), {101, "P05067"})

    def test_facade_requires_dti_entity_categories(self):
        cfg = create_mock_config()
        cases = [
            pd.DataFrame(
                {
                    "entity_id": [101],
                    "entity_type": ["drug"],
                    "structure": ["C"],
                    "source_dataset": [["bindingdb"]],
                }
            ),
            pd.DataFrame(
                {
                    "entity_id": ["P05067"],
                    "entity_type": ["protein"],
                    "structure": ["MKTLL"],
                    "source_dataset": [["bindingdb"]],
                }
            ),
        ]

        for df in cases:
            with self.subTest(entity_types=df["entity_type"].tolist()):
                with self.assertRaisesRegex(ValueError, "requires both molecule"):
                    validate_and_filter_entities(df, cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
