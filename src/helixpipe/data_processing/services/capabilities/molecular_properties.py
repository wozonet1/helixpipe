import logging
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from rdkit.Chem import QED, Descriptors, FilterCatalog
from rdkit.Contrib.SA_Score import sascorer  # type: ignore

# 【核心】导入SA Score的计算器和PAINS的过滤器
# 现在，我们可以直接像导入顶层模块一样导入它
from tqdm import tqdm

logger = logging.getLogger(__name__)
# --- 全局初始化 (在模块级别执行一次，避免在每个并行进程中重复加载) ---

# a. 初始化PAINS过滤器
#    这是一个比较耗时的操作，放在全局可以显著提速
params = FilterCatalog.FilterCatalogParams()
params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_A)  # type: ignore
params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_B)  # type: ignore
params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS_C)  # type: ignore
PAINS_CATALOG = FilterCatalog.FilterCatalog(params)
RDLogger.logger().setLevel(RDLogger.CRITICAL)  # 全局关闭RDKit的冗余日志

COL_MW = "MW"
COL_LOGP = "LogP"
COL_HBD = "HBD"
COL_HBA = "HBA"
COL_QED = "QED"
COL_SA = "SA_Score"
COL_IS_PAINS = "is_pains"

FAILURE_CODE_INVALID_STRUCTURE_VALUE = "invalid_structure_value"
FAILURE_CODE_INVALID_SMILES = "invalid_smiles"
FAILURE_CODE_DESCRIPTOR_CALCULATION_FAILED = "descriptor_calculation_failed"

_CALCULATION_FAILURE_CODE = "calculation_failure_code"
_PROPERTY_COLUMNS = (
    COL_MW,
    COL_LOGP,
    COL_HBD,
    COL_HBA,
    COL_QED,
    COL_SA,
    COL_IS_PAINS,
)


@dataclass(frozen=True)
class MolecularPropertyCalculationResult:
    """分子属性 capability 的机械计算结果，不解释业务过滤语义。"""

    properties: pd.DataFrame
    failure_codes_by_row: dict[Any, str]


# 让tqdm能和pandas的apply方法优雅地协作
# 在并行化场景下，我们将主要用tqdm来包裹joblib的调用
tqdm.pandas()


def _calculate_chunk(smiles_series: pd.Series) -> pd.DataFrame:
    """
    (私有) 处理一个 SMILES 分块，计算所有理化性质。
    """
    results = []
    # 再次确保子进程中日志关闭
    RDLogger.logger().setLevel(RDLogger.CRITICAL)

    for index, smiles in smiles_series.items():
        if not isinstance(smiles, str):
            continue

        mol = Chem.MolFromSmiles(smiles)

        # 默认值为 NaN
        row: dict[str, Any] = {
            "original_index": index,
            COL_MW: np.nan,
            COL_LOGP: np.nan,
            COL_HBD: np.nan,
            COL_HBA: np.nan,
            COL_QED: np.nan,
            COL_SA: np.nan,
            COL_IS_PAINS: True,  # 默认设为 True (最坏情况)，只有计算成功且无匹配才设为 False
            _CALCULATION_FAILURE_CODE: None,
        }

        if mol is None:
            row[_CALCULATION_FAILURE_CODE] = FAILURE_CODE_INVALID_SMILES
        else:
            try:
                row[COL_MW] = Descriptors.MolWt(mol)
                row[COL_LOGP] = Descriptors.MolLogP(mol)  # type: ignore
                row[COL_HBD] = Descriptors.NumHDonors(mol)  # type: ignore
                row[COL_HBA] = Descriptors.NumHAcceptors(mol)  # type: ignore
                row[COL_QED] = QED.qed(mol)
                row[COL_SA] = sascorer.calculateScore(mol)
                row[COL_IS_PAINS] = PAINS_CATALOG.HasMatch(mol)
                if not all(pd.notna(row[column]) for column in _PROPERTY_COLUMNS):
                    row[_CALCULATION_FAILURE_CODE] = (
                        FAILURE_CODE_DESCRIPTOR_CALCULATION_FAILED
                    )
            except Exception:
                row[_CALCULATION_FAILURE_CODE] = (
                    FAILURE_CODE_DESCRIPTOR_CALCULATION_FAILED
                )

        results.append(row)

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).set_index("original_index")


def calculate_molecular_properties(
    smiles_series: pd.Series, cpus: int
) -> MolecularPropertyCalculationResult:
    """
    【公共 API】纯粹的属性计算函数。

    Args:
        smiles_series: 包含 SMILES 字符串的 Series。
        cpus: 并行计算使用的 CPU 核心数。

    Returns:
        MolecularPropertyCalculationResult: 成功的属性表和逐行机械失败码。
    """
    if smiles_series.empty:
        return _empty_calculation_result()

    # 1. 准备数据
    #    只计算非空且唯一的 SMILES 以节省资源?
    #    注: 为了保持索引对齐逻辑简单，这里暂时不对 unique 进行去重，
    #    因为 IDMapper 阶段已经大致去重了。如果需要极致性能可优化。
    failure_codes_by_row = {
        row_id: FAILURE_CODE_INVALID_STRUCTURE_VALUE
        for row_id, structure in smiles_series.items()
        if not isinstance(structure, str)
    }
    smiles_to_process = smiles_series[
        smiles_series.apply(lambda structure: isinstance(structure, str))
    ]

    if smiles_to_process.empty:
        return MolecularPropertyCalculationResult(
            properties=_empty_properties_frame(),
            failure_codes_by_row=failure_codes_by_row,
        )

    # 2. 并行计算
    n_jobs = max(1, cpus)
    # 动态决定 chunk size，避免小任务切分过细
    num_chunks = min(len(smiles_to_process) // 50 + 1, n_jobs * 4)
    chunk_indices = np.array_split(smiles_to_process.index.to_numpy(), num_chunks)
    chunks = [smiles_to_process.loc[index_chunk] for index_chunk in chunk_indices]

    # 使用 tqdm 显示进度
    # 这里的 total 虽然不精确，但足够看进度
    results = Parallel(n_jobs=n_jobs)(
        delayed(_calculate_chunk)(chunk)
        for chunk in tqdm(chunks, desc="Calculating Molecular Properties", leave=False)
    )
    result_frames = [
        result for result in results if result is not None and not result.empty
    ]
    if not result_frames:
        return MolecularPropertyCalculationResult(
            properties=_empty_properties_frame(),
            failure_codes_by_row=failure_codes_by_row,
        )

    calculated_df = cast(pd.DataFrame, pd.concat(result_frames))
    failure_series = calculated_df[_CALCULATION_FAILURE_CODE].dropna()
    failure_codes_by_row.update(
        {row_id: str(code) for row_id, code in failure_series.items()}
    )
    properties = calculated_df.loc[
        calculated_df[_CALCULATION_FAILURE_CODE].isna(), list(_PROPERTY_COLUMNS)
    ].copy()
    return MolecularPropertyCalculationResult(
        properties=properties,
        failure_codes_by_row=failure_codes_by_row,
    )


def _empty_properties_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=list(_PROPERTY_COLUMNS))


def _empty_calculation_result() -> MolecularPropertyCalculationResult:
    return MolecularPropertyCalculationResult(
        properties=_empty_properties_frame(),
        failure_codes_by_row={},
    )
