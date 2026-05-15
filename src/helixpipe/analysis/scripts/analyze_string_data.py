"""
STRING PPI 数据特征分析工具

分析内容:
1. combined_score 分布 (直方图 + 统计量)
2. PPI 交互对数量与蛋白质覆盖度
3. 与项目 UniProt 白名单的交集覆盖率
4. 不同 score 阈值下的数据规模变化
5. 度分布 (每个蛋白质的交互伙伴数)
6. PPI 蛋白与 DTI 数据集蛋白的重叠分析

使用方式:
    python -m helixpipe.analysis.scripts.analyze_string_data
"""

import numpy as np
import pandas as pd

import helixlib as hx

# --- 路径常量 ---
PROJECT_ROOT = hx.get_project_root()
STRING_RAW_DIR = PROJECT_ROOT / "data" / "string" / "raw"
LINKS_FILE = STRING_RAW_DIR / "9606.protein.physical.links.v12.0.min700.onlyAB.tsv.gz"
ALIASES_FILE = STRING_RAW_DIR / "9606.protein.aliases.v12.0.txt.gz"
PROTEOME_FILE = PROJECT_ROOT / "data" / "assets" / "uniprotkb_proteome_UP000005640.tsv"
OUTPUT_DIR = PROJECT_ROOT / "analysis_outputs" / "string_data_analysis"

# DTI 数据集路径
DTI_FILES = {
    "bindingdb": PROJECT_ROOT
    / "data"
    / "bindingdb"
    / "raw"
    / "bindingdb_interactions.csv",
    "gtopdb": PROJECT_ROOT / "data" / "gtopdb" / "raw" / "gtopdb_interactions.csv",
    "brenda": PROJECT_ROOT / "data" / "brenda" / "raw" / "brenda_interactions.csv",
}


def load_links() -> pd.DataFrame:
    """加载 PPI links 文件。"""
    print(f"Loading links from: {LINKS_FILE.name}")
    df = pd.read_csv(LINKS_FILE, sep="\t", compression="gzip")
    print(f"  Raw rows: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")
    return df


def load_aliases() -> pd.DataFrame:
    """加载 protein aliases 文件。"""
    print(f"Loading aliases from: {ALIASES_FILE.name}")
    df = pd.read_csv(ALIASES_FILE, sep="\t", compression="gzip")
    df.columns = [c.lstrip("#").strip() for c in df.columns]
    print(f"  Raw rows: {len(df):,}")
    print(f"  Columns: {list(df.columns)}")
    return df


def build_id_map(aliases_df: pd.DataFrame) -> dict[str, str]:
    """构建 STRING protein_id -> UniProt AC 映射字典。"""
    cols = {c.lower(): c for c in aliases_df.columns}
    string_id_col = cols.get("string_protein_id", "string_protein_id")
    alias_col = cols.get("alias", "alias")
    source_col = cols.get("source", "source")

    uniprot = aliases_df[
        aliases_df[source_col].str.contains("UniProt_AC", na=False)
    ].copy()
    uniprot = uniprot.drop_duplicates(subset=[string_id_col, alias_col])
    id_map = uniprot.drop_duplicates(subset=[string_id_col], keep="first")
    mapping = pd.Series(id_map[alias_col].values, index=id_map[string_id_col]).to_dict()
    print(f"  STRING->UniProt mapping entries: {len(mapping):,}")
    return mapping


def load_dti_proteins() -> dict[str, set[str]]:
    """加载各 DTI 数据集中的蛋白质 ID 集合。"""
    result: dict[str, set[str]] = {}
    for name, path in DTI_FILES.items():
        if not path.exists():
            print(f"  [SKIP] {name}: file not found at {path}")
            continue
        df = pd.read_csv(
            path, usecols=["source_id", "source_type", "target_id", "target_type"]
        )
        proteins = set()
        proteins.update(df.loc[df["source_type"] == "protein", "source_id"].astype(str))
        proteins.update(df.loc[df["target_type"] == "protein", "target_id"].astype(str))
        result[name] = proteins
        print(f"  {name}: {len(proteins):,} unique proteins")
    return result


def load_human_proteome() -> set[str]:
    """从项目白名单文件加载 reviewed human UniProt IDs。"""
    if not PROTEOME_FILE.exists():
        print(f"  Proteome file not found: {PROTEOME_FILE}")
        return set()
    df = pd.read_csv(PROTEOME_FILE, sep="\t")
    df.columns = [c.lstrip("#").strip() for c in df.columns]
    reviewed_human = df[(df["Reviewed"] == "reviewed") & (df["Organism (ID)"] == 9606)]
    ids = set(reviewed_human["Entry"].astype(str))
    print(f"  Reviewed human UniProt IDs in whitelist: {len(ids):,}")
    return ids


# ==================== 分析函数 ====================


def analyze_score_distribution(df: pd.DataFrame, out: list[str]) -> None:
    """分析 combined_score 分布。"""
    score_col = "combined_score"
    scores = df[score_col].astype(float)

    lines = [
        "",
        "=" * 60,
        "1. COMBINED SCORE DISTRIBUTION",
        "=" * 60,
        f"  Count:    {len(scores):>12,}",
        f"  Mean:     {scores.mean():>12.1f}",
        f"  Std:      {scores.std():>12.1f}",
        f"  Min:      {scores.min():>12.0f}",
        f"  25%:      {scores.quantile(0.25):>12.0f}",
        f"  50%:      {scores.quantile(0.50):>12.0f}",
        f"  75%:      {scores.quantile(0.75):>12.0f}",
        f"  90%:      {scores.quantile(0.90):>12.0f}",
        f"  95%:      {scores.quantile(0.95):>12.0f}",
        f"  99%:      {scores.quantile(0.99):>12.0f}",
        f"  Max:      {scores.max():>12.0f}",
        "",
        "  Score histogram (text):",
    ]

    bins = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 950, 1000]
    hist, edges = np.histogram(scores, bins=bins)
    max_count = max(hist) if max(hist) > 0 else 1
    for i in range(len(hist)):
        bar_len = int(40 * hist[i] / max_count)
        pct = 100 * hist[i] / len(scores)
        lines.append(
            f"    [{edges[i]:>4.0f}-{edges[i + 1]:>4.0f})  {'█' * bar_len:<40s}  {hist[i]:>10,} ({pct:5.1f}%)"
        )

    out.extend(lines)
    print("\n".join(lines))


def analyze_threshold_curve(df: pd.DataFrame, out: list[str]) -> None:
    """分析不同 score 阈值下的数据规模。"""
    score_col = "combined_score"
    scores = df[score_col].astype(float)
    p1_col, p2_col = "protein1", "protein2"

    lines = [
        "",
        "=" * 60,
        "2. THRESHOLD vs DATA SCALE",
        "=" * 60,
        f"  {'Threshold':>10s}  {'Interactions':>14s}  {'Retention%':>11s}  {'Proteins':>10s}",
        f"  {'-' * 10}  {'-' * 14}  {'-' * 11}  {'-' * 10}",
    ]

    for threshold in [0, 150, 300, 400, 500, 600, 700, 800, 900, 950]:
        subset = df[scores >= threshold]
        n_interactions = len(subset)
        n_proteins = len(set(subset[p1_col]) | set(subset[p2_col]))
        pct = 100 * n_interactions / len(df) if len(df) > 0 else 0
        lines.append(
            f"  {threshold:>10d}  {n_interactions:>14,}  {pct:>10.1f}%  {n_proteins:>10,}"
        )

    out.extend(lines)
    print("\n".join(lines))


def analyze_id_mapping_coverage(
    df: pd.DataFrame, id_map: dict[str, str], human_ids: set[str], out: list[str]
) -> None:
    """分析 STRING ID -> UniProt 映射覆盖率。"""
    p1_col, p2_col = "protein1", "protein2"

    all_string_ids = set(df[p1_col]) | set(df[p2_col])
    mapped_ids = all_string_ids & set(id_map.keys())
    unmapped_ids = all_string_ids - mapped_ids

    mapped_uniprot = {id_map[sid] for sid in mapped_ids}
    human_overlap = mapped_uniprot & human_ids
    non_human = mapped_uniprot - human_ids

    df_mapped = df[df[p1_col].isin(id_map) & df[p2_col].isin(id_map)]
    df_h = df_mapped.copy()
    df_h["p1u"] = df_h[p1_col].map(id_map)
    df_h["p2u"] = df_h[p2_col].map(id_map)
    df_human_only = df_h[df_h["p1u"].isin(human_ids) & df_h["p2u"].isin(human_ids)]

    lines = [
        "",
        "=" * 60,
        "3. ID MAPPING & HUMAN PROTEOME COVERAGE",
        "=" * 60,
        f"  Unique STRING IDs in links:    {len(all_string_ids):>10,}",
        f"  Mapped to UniProt:             {len(mapped_ids):>10,} ({100 * len(mapped_ids) / len(all_string_ids):.1f}%)",
        f"  Unmapped:                      {len(unmapped_ids):>10,}",
        f"  UniProt IDs in human proteome: {len(human_overlap):>10,}",
        f"  UniProt IDs NOT in proteome:   {len(non_human):>10,}",
        "",
        f"  Interactions with both mapped: {len(df_mapped):>10,} ({100 * len(df_mapped) / len(df):.1f}%)",
        f"  Interactions both in proteome: {len(df_human_only):>10,} ({100 * len(df_human_only) / len(df):.1f}%)",
    ]

    out.extend(lines)
    print("\n".join(lines))


def analyze_degree_distribution(
    df: pd.DataFrame, id_map: dict[str, str], out: list[str]
) -> None:
    """分析蛋白质度分布 (映射到 UniProt 后)。"""
    p1_col, p2_col = "protein1", "protein2"

    df_m = df[df[p1_col].isin(id_map) & df[p2_col].isin(id_map)].copy()
    df_m["p1u"] = df_m[p1_col].map(id_map)
    df_m["p2u"] = df_m[p2_col].map(id_map)

    all_prots = pd.concat([df_m["p1u"], df_m["p2u"]])
    degrees = all_prots.value_counts()

    lines = [
        "",
        "=" * 60,
        "4. PROTEIN DEGREE DISTRIBUTION (after UniProt mapping)",
        "=" * 60,
        f"  Unique proteins:  {len(degrees):>10,}",
        f"  Mean degree:      {degrees.mean():>10.1f}",
        f"  Median degree:    {degrees.median():>10.1f}",
        f"  Max degree:       {degrees.max():>10,}",
        f"  Min degree:       {degrees.min():>10,}",
        "",
        "  Degree quantiles:",
    ]

    for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
        lines.append(f"    {q * 100:>5.1f}%:  {degrees.quantile(q):>10.0f}")

    lines.append("")
    lines.append("  Top 10 hub proteins:")
    for prot, deg in degrees.head(10).items():
        lines.append(f"    {prot:<12s}  degree={deg:,}")

    out.extend(lines)
    print("\n".join(lines))


def analyze_dti_overlap(
    ppi_uniprot_ids: set[str],
    dti_proteins: dict[str, set[str]],
    human_ids: set[str],
    id_map: dict[str, str],
    df: pd.DataFrame,
    out: list[str],
) -> None:
    """分析 PPI 蛋白与 DTI 数据集蛋白的重叠度。"""
    p1_col, p2_col = "protein1", "protein2"

    # DTI 联合蛋白集
    all_dti_proteins: set[str] = set()
    for proteins in dti_proteins.values():
        all_dti_proteins.update(proteins)

    # PPI 中映射到 UniProt 且在 human proteome 中的蛋白
    ppi_human = ppi_uniprot_ids & human_ids
    # PPI 中映射到 UniProt 且在 DTI 中出现过的蛋白
    ppi_in_dti = ppi_uniprot_ids & all_dti_proteins
    ppi_human_in_dti = ppi_human & all_dti_proteins

    # 交互级别: 双方都在 DTI 蛋白集中
    df_m = df[df[p1_col].isin(id_map) & df[p2_col].isin(id_map)].copy()
    df_m["p1u"] = df_m[p1_col].map(id_map)
    df_m["p2u"] = df_m[p2_col].map(id_map)
    both_in_dti = df_m[
        df_m["p1u"].isin(all_dti_proteins) & df_m["p2u"].isin(all_dti_proteins)
    ]
    one_in_dti = df_m[
        df_m["p1u"].isin(all_dti_proteins) | df_m["p2u"].isin(all_dti_proteins)
    ]

    lines = [
        "",
        "=" * 60,
        "5. PPI PROTEIN OVERLAP WITH DTI DATASETS",
        "=" * 60,
        "",
        "  DTI dataset protein counts:",
    ]
    for name, proteins in dti_proteins.items():
        overlap = ppi_uniprot_ids & proteins
        lines.append(
            f"    {name:<12s}: {len(proteins):>8,} proteins, {len(overlap):>6,} overlap with PPI"
        )
    lines.append(f"    {'union':<12s}: {len(all_dti_proteins):>8,} proteins")

    lines.extend(
        [
            "",
            f"  PPI UniProt proteins (total):         {len(ppi_uniprot_ids):>8,}",
            f"  PPI proteins in human proteome:        {len(ppi_human):>8,}",
            f"  PPI proteins in any DTI dataset:       {len(ppi_in_dti):>8,}",
            f"  PPI proteins in human proteome & DTI:  {len(ppi_human_in_dti):>8,}",
            "",
            "  Interaction-level overlap (after UniProt mapping):",
            f"    Both proteins in DTI:  {len(both_in_dti):>8,} ({100 * len(both_in_dti) / len(df_m):.1f}% of mapped PPI)",
            f"    At least one in DTI:   {len(one_in_dti):>8,} ({100 * len(one_in_dti) / len(df_m):.1f}% of mapped PPI)",
        ]
    )

    out.extend(lines)
    print("\n".join(lines))


def main() -> None:
    print("=" * 60)
    print("  STRING PPI DATA CHARACTERISTICS ANALYSIS")
    print("=" * 60)

    # 加载数据
    links_df = load_links()
    aliases_df = load_aliases()
    id_map = build_id_map(aliases_df)
    human_ids = load_human_proteome()
    print("\nLoading DTI datasets...")
    dti_proteins = load_dti_proteins()

    # 收集输出
    report: list[str] = [
        "STRING PPI DATA CHARACTERISTICS ANALYSIS",
        "=" * 60,
        "",
        f"Links file: {LINKS_FILE.name}",
        f"Aliases file: {ALIASES_FILE.name}",
    ]

    # 分析
    analyze_score_distribution(links_df, report)
    analyze_threshold_curve(links_df, report)
    if id_map:
        analyze_id_mapping_coverage(links_df, id_map, human_ids, report)
        analyze_degree_distribution(links_df, id_map, report)
        # PPI 蛋白的 UniProt ID 集合
        all_string_ids = set(links_df["protein1"]) | set(links_df["protein2"])
        ppi_uniprot = {id_map[sid] for sid in all_string_ids if sid in id_map}
        analyze_dti_overlap(
            ppi_uniprot, dti_proteins, human_ids, id_map, links_df, report
        )
    else:
        report.append("\n  [SKIPPED] ID mapping analysis (empty id_map).")

    report.extend(["", "=" * 60, "ANALYSIS COMPLETE", "=" * 60])

    # 写入文件
    hx.ensure_path_exists(OUTPUT_DIR / "report.txt")
    output_path = OUTPUT_DIR / "report.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
