# tests/data_processing/services/test_filter_service.py

import unittest
from unittest.mock import patch

import pandas as pd

# 导入我们需要独立测试的函数
from helixpipe.data_processing.services.capabilities.criteria_evaluator import (
    CRITERION_FIELD,
    CRITERION_ID,
    CRITERION_OPERATOR,
    CRITERION_ROW_ID,
    CRITERION_VALUE,
    OP_GTE,
    OP_IS_FALSE,
    OP_LTE,
    evaluate_criteria,
)
from helixpipe.data_processing.services.capabilities.molecular_properties import (
    COL_IS_PAINS,
    COL_LOGP,
    COL_MW,
    FAILURE_CODE_DESCRIPTOR_CALCULATION_FAILED,
    FAILURE_CODE_INVALID_SMILES,
    FAILURE_CODE_INVALID_STRUCTURE_VALUE,
    MolecularPropertyCalculationResult,
    calculate_molecular_properties,
)
from helixpipe.data_processing.services.components.molecule_property_filtering import (
    filter_molecules_by_properties,
)
from helixpipe.data_processing.services.components.molecule_property_filtering.molecule_property_filterer_policy import (
    CRITERION_IS_PAINS_FALSE,
    CRITERION_LOGP_MAX,
    CRITERION_MW_MAX,
    CRITERION_MW_MIN,
)


def _test_criteria(index):
    rows = []
    for row_id in index:
        rows.extend(
            [
                {
                    CRITERION_ROW_ID: row_id,
                    CRITERION_ID: CRITERION_MW_MIN,
                    CRITERION_FIELD: COL_MW,
                    CRITERION_OPERATOR: OP_GTE,
                    CRITERION_VALUE: 100.0,
                },
                {
                    CRITERION_ROW_ID: row_id,
                    CRITERION_ID: CRITERION_MW_MAX,
                    CRITERION_FIELD: COL_MW,
                    CRITERION_OPERATOR: OP_LTE,
                    CRITERION_VALUE: 200.0,
                },
                {
                    CRITERION_ROW_ID: row_id,
                    CRITERION_ID: CRITERION_LOGP_MAX,
                    CRITERION_FIELD: COL_LOGP,
                    CRITERION_OPERATOR: OP_LTE,
                    CRITERION_VALUE: 3.0,
                },
                {
                    CRITERION_ROW_ID: row_id,
                    CRITERION_ID: CRITERION_IS_PAINS_FALSE,
                    CRITERION_FIELD: COL_IS_PAINS,
                    CRITERION_OPERATOR: OP_IS_FALSE,
                    CRITERION_VALUE: None,
                },
            ]
        )
    return pd.DataFrame(rows)


class TestFilterService(unittest.TestCase):
    def test_filter_molecules_by_properties_logic(self):
        """
        白盒测试：精确验证 filter_molecules_by_properties 的过滤逻辑。
        """
        print("\n--- Running Test: filter_molecules_by_properties (Whitebox) ---")

        # 1. 准备一个包含所有关键测试用例的输入Series
        #    我们使用一个有意义的字符串索引，便于调试
        input_smiles = pd.Series(
            [
                "CCO",  # case_1: MW太小 (46.07)
                "C1=CC=C(C=C1)C(=O)O",  # case_2: 完全通过 (MW=122.12, LogP=1.87)
                "InvalidSMILES",  # case_3: 结构无效
                "O=C1NC(=S)S/C1=C/c2ccccc2",  # case_4: 是PAINS分子 (MW=139.11)
                "C1=CC=C(C=C1)C1=CC=CC=C1",  # case_5: LogP太高 (MW=154.21, LogP=3.9)
                None,  # case_6: 输入为None
            ],
            index=[
                "case_1_ethanol",
                "case_2_benzoic_acid",
                "case_3_invalid",
                "case_4_pains",
                "case_5_biphenyl",
                "case_6_none",
            ],
        )

        # 2. 调用被测函数；capability 只接收展开后的 criteria
        result_mask = filter_molecules_by_properties(
            input_smiles, _test_criteria(input_smiles.index)
        )

        # 3. 逐一断言每个用例的结果

        # a. 检查返回值的类型和索引
        self.assertIsInstance(
            result_mask, pd.Series, "Return value should be a Pandas Series."
        )
        self.assertTrue(result_mask.dtype == bool, "Series dtype should be boolean.")
        self.assertListEqual(
            result_mask.index.tolist(),
            input_smiles.index.tolist(),
            "Index of the mask should match the input index.",
        )

        # b. 精确断言每个case的过滤结果
        self.assertFalse(
            result_mask["case_1_ethanol"], "Case 1 (MW too low) should be filtered."
        )
        self.assertTrue(
            result_mask["case_2_benzoic_acid"], "Case 2 (Valid) should pass."
        )
        self.assertFalse(
            result_mask["case_3_invalid"], "Case 3 (Invalid SMILES) should be filtered."
        )
        self.assertFalse(
            result_mask["case_4_pains"], "Case 4 (PAINS) should be filtered."
        )
        self.assertFalse(
            result_mask["case_5_biphenyl"], "Case 5 (LogP too high) should be filtered."
        )
        self.assertFalse(
            result_mask["case_6_none"], "Case 6 (None input) should be filtered."
        )

        # c. 断言最终通过的总数
        self.assertEqual(
            result_mask.sum(), 1, "Only one molecule (case 2) should pass all filters."
        )

        print(
            "  ✅ Test passed: filter_molecules_by_properties behaves exactly as expected."
        )

    def test_evaluate_criteria_reports_failed_criterion_ids(self):
        props = pd.DataFrame(
            {
                COL_MW: [50.0, 150.0, 150.0],
                COL_LOGP: [1.0, 4.0, 1.0],
                COL_IS_PAINS: [False, False, True],
            },
            index=["low_mw", "high_logp", "pains"],
        )

        result = evaluate_criteria(props, _test_criteria(props.index))

        self.assertFalse(result.passed_mask.any())
        self.assertEqual(
            result.failed_criterion_ids_by_row["low_mw"], [CRITERION_MW_MIN]
        )
        self.assertEqual(
            result.failed_criterion_ids_by_row["high_logp"], [CRITERION_LOGP_MAX]
        )
        self.assertEqual(
            result.failed_criterion_ids_by_row["pains"], [CRITERION_IS_PAINS_FALSE]
        )

    def test_molecular_property_capability_reports_mechanical_failures(self):
        result = calculate_molecular_properties(
            pd.Series(
                ["CCO", "invalid-smiles", None],
                index=["valid", "invalid", "missing"],
            ),
            cpus=1,
        )

        self.assertEqual(result.properties.index.tolist(), ["valid"])
        self.assertEqual(
            result.failure_codes_by_row,
            {
                "invalid": FAILURE_CODE_INVALID_SMILES,
                "missing": FAILURE_CODE_INVALID_STRUCTURE_VALUE,
            },
        )

    @patch(
        "helixpipe.data_processing.services.capabilities.molecular_properties.QED.qed",
        return_value=float("nan"),
    )
    def test_molecular_property_capability_treats_descriptor_nan_as_failure(
        self, mock_qed
    ):
        result = calculate_molecular_properties(
            pd.Series(["CCO"], index=["valid"]), cpus=1
        )

        self.assertIsInstance(result, MolecularPropertyCalculationResult)
        self.assertTrue(result.properties.empty)
        self.assertEqual(
            result.failure_codes_by_row,
            {"valid": FAILURE_CODE_DESCRIPTOR_CALCULATION_FAILED},
        )
        mock_qed.assert_called_once()

    @patch(
        "helixpipe.data_processing.services.capabilities.molecular_properties.QED.qed",
        side_effect=RuntimeError("descriptor failure"),
    )
    def test_molecular_property_capability_treats_descriptor_exception_as_failure(
        self, mock_qed
    ):
        result = calculate_molecular_properties(
            pd.Series(["CCO"], index=["valid"]), cpus=1
        )

        self.assertTrue(result.properties.empty)
        self.assertEqual(
            result.failure_codes_by_row,
            {"valid": FAILURE_CODE_DESCRIPTOR_CALCULATION_FAILED},
        )
        mock_qed.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
