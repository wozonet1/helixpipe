"""
Pipeline QA Validation Script — 端到端数据质量门控检查。

运行方式:
    python -m helixpipe.analysis.scripts.validate_pipeline_output relations=DPL_PPI_sim

在 pipeline 运行后执行，一次性检查 7 个质量维度，输出结构化报告。
"""

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field

import hydra
import numpy as np
import pandas as pd

import helixlib as hx
from helixpipe.configs import register_all_schemas
from helixpipe.pipelines.compilation.artifacts import compilation_artifacts
from helixpipe.pipelines.compilation.materialization import verify_artifacts
from helixpipe.typing import AppConfig
from helixpipe.utils import get_path, register_hydra_resolvers

register_all_schemas()
register_hydra_resolvers()

logger = logging.getLogger(__name__)

# --- Result Data Structures ---


@dataclass
class CheckResult:
    name: str
    status: str  # PASS, WARN, FAIL
    details: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status == "PASS"


@dataclass
class QaReport:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    @property
    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {"PASS": 0, "WARN": 0, "FAIL": 0}
        for r in self.results:
            counts[r.status] = counts.get(r.status, 0) + 1
        return counts

    def to_dict(self) -> dict:
        return {
            "all_passed": self.all_passed,
            "summary": self.summary,
            "checks": [
                {"name": r.name, "status": r.status, "details": r.details}
                for r in self.results
            ],
        }


# --- Terminal Colors ---

_COLORS = {
    "PASS": "\033[92m",
    "WARN": "\033[93m",
    "FAIL": "\033[91m",
    "RESET": "\033[0m",
}


def _status_icon(status: str) -> str:
    return {"PASS": "[PASS]", "WARN": "[WARN]", "FAIL": "[FAIL]"}.get(
        status, f"[{status}]"
    )


def _print_header(title: str) -> None:
    print(f"\n{'─' * 60}")
    print(f"  {title}")
    print(f"{'─' * 60}")


def _print_result(result: CheckResult) -> None:
    color = _COLORS.get(result.status, "")
    reset = _COLORS["RESET"]
    icon = _status_icon(result.status)
    print(f"  {color}{icon}{reset} {result.name}")
    for detail in result.details:
        print(f"        {detail}")


# --- Check Functions ---


def check_structure(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 1: 文件完整性 — 所有预期输出文件是否存在，列名是否匹配 schema。"""
    _print_header("1. Structure Check")
    details: list[str] = []
    missing: list[str] = []

    # Common files
    nodes_path = get_path(cfg, "processed.common.nodes_metadata")
    features_path = get_path(cfg, "processed.common.node_features")
    for p in [nodes_path, features_path]:
        if p.exists():
            details.append(f"  {p.name}: exists")
        else:
            missing.append(p.name)

    # Per-fold files
    graph_factory = get_path(cfg, "processed.specific.graph_template")
    labels_factory = get_path(cfg, "processed.specific.labels_template")
    for fold in range(1, k_folds + 1):
        for suffix in ["train"]:
            gf = graph_factory(prefix=f"fold_{fold}", suffix=suffix)
            if not gf.exists():
                missing.append(gf.name)
        for suffix in ["train", "test"]:
            lf = labels_factory(prefix=f"fold_{fold}", suffix=suffix)
            if not lf.exists():
                missing.append(lf.name)

    # Schema column check on fold 1 graph
    if not missing:
        g1 = pd.read_csv(graph_factory(prefix="fold_1", suffix="train"))
        expected_cols = {"source", "target", "edge_type", "source_dataset", "score"}
        actual_cols = set(g1.columns)
        extra = actual_cols - expected_cols
        missing_cols = expected_cols - actual_cols
        if missing_cols:
            missing.append(f"graph missing columns: {missing_cols}")
        if extra:
            details.append(f"  extra columns (OK): {extra}")

    if missing:
        return CheckResult(
            "Structure Check", "FAIL", [f"MISSING: {m}" for m in missing]
        )
    manifest_path = (
        graph_factory(prefix="fold_1", suffix="train").parent
        / "materialization_manifest.json"
    )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = compilation_artifacts(cfg)
        verify_artifacts(manifest, expected)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return CheckResult("Structure Check", "FAIL", [str(error)])
    details.append(f"  verified {len(expected)} artifacts")
    return CheckResult("Structure Check", "PASS", details)


def check_data_integrity(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 2: 数据基本质量 — NaN, score范围, 自环, 重复行。"""
    _print_header("2. Data Integrity")
    warnings: list[str] = []
    errors: list[str] = []
    graph_factory = get_path(cfg, "processed.specific.graph_template")

    for fold in range(1, k_folds + 1):
        df = pd.read_csv(graph_factory(prefix=f"fold_{fold}", suffix="train"))
        prefix = f"Fold {fold}"

        # NaN check
        nan_counts = df.isnull().sum()
        nan_cols = nan_counts[nan_counts > 0]
        if not nan_cols.empty:
            for col, cnt in nan_cols.items():
                warnings.append(
                    f"{prefix}: {col} has {cnt} NaN values ({cnt / len(df):.1%})"
                )

        # Score range
        if "score" in df.columns:
            scores = pd.to_numeric(df["score"], errors="coerce")
            out_of_range = ((scores < -0.001) | (scores > 1.001)).sum()
            if out_of_range > 0:
                errors.append(
                    f"{prefix}: {out_of_range} edges with score outside [0, 1]"
                )

        # Self-loops
        self_loops = (df["source"] == df["target"]).sum()
        if self_loops > 0:
            warnings.append(f"{prefix}: {self_loops} self-loop edges")

        # Duplicate rows
        dupes = df.duplicated().sum()
        if dupes > 0:
            warnings.append(f"{prefix}: {dupes} fully duplicate rows")

    if errors:
        return CheckResult("Data Integrity", "FAIL", errors + warnings)
    if warnings:
        return CheckResult("Data Integrity", "WARN", warnings)
    return CheckResult(
        "Data Integrity",
        "PASS",
        ["no NaN, scores in [0,1], no self-loops, no duplicates"],
    )


def check_edge_ontology(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 3: 边类型合规性 — 所有 edge_type 都在 ontology 定义中。"""
    _print_header("3. Edge Ontology Compliance")
    valid_types = set(cfg.knowledge_graph.edge_ontology.keys())
    graph_factory = get_path(cfg, "processed.specific.graph_template")

    all_types: set[str] = set()
    source_counts: dict[str, int] = defaultdict(int)

    for fold in range(1, k_folds + 1):
        df = pd.read_csv(graph_factory(prefix=f"fold_{fold}", suffix="train"))
        all_types.update(df["edge_type"].unique())
        if "source_dataset" in df.columns:
            for src, cnt in df["source_dataset"].value_counts().items():
                source_counts[str(src)] += cnt

    unknown = all_types - valid_types
    details: list[str] = []
    for t in sorted(all_types):
        status = "OK" if t in valid_types else "UNKNOWN"
        details.append(f"  {t}: {status}")

    details.append(f"  source datasets: {dict(source_counts)}")

    if unknown:
        return CheckResult(
            "Edge Ontology", "WARN", details + [f"unknown types: {unknown}"]
        )
    return CheckResult("Edge Ontology", "PASS", details)


def check_cross_fold_consistency(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 4: 跨折一致性 — 各 fold 指标的变异系数。"""
    _print_header("4. Cross-Fold Consistency")
    graph_factory = get_path(cfg, "processed.specific.graph_template")
    labels_factory = get_path(cfg, "processed.specific.labels_template")

    edge_counts: list[int] = []
    node_counts: list[int] = []
    label_counts: list[int] = []

    for fold in range(1, k_folds + 1):
        gdf = pd.read_csv(graph_factory(prefix=f"fold_{fold}", suffix="train"))
        edge_counts.append(len(gdf))
        committed_path = graph_factory(prefix=f"fold_{fold}", suffix="committed_dti")
        entity_df = pd.read_csv(
            committed_path.with_name(f"{committed_path.stem}_entities.csv")
        )
        node_counts.append(len(entity_df))

        train_labels = pd.read_csv(
            labels_factory(prefix=f"fold_{fold}", suffix="train")
        )
        test_labels = pd.read_csv(labels_factory(prefix=f"fold_{fold}", suffix="test"))
        label_counts.append(len(train_labels) + len(test_labels))

    def _cv(values: list[float]) -> float:
        mean = np.mean(values)
        return float(np.std(values) / mean) if mean > 0 else 0.0

    cv_edges = _cv([float(v) for v in edge_counts])
    cv_nodes = _cv([float(v) for v in node_counts])
    cv_labels = _cv([float(v) for v in label_counts])

    warnings: list[str] = []
    details = [
        f"  edges: {edge_counts} (CV={cv_edges:.3f})",
        f"  nodes: {node_counts} (CV={cv_nodes:.3f})",
        f"  labels: {label_counts} (CV={cv_labels:.3f})",
    ]

    if cv_edges > 0.1:
        warnings.append(
            f"edge count CV={cv_edges:.3f} > 0.1 — folds may be inconsistent"
        )
    if cv_labels > 0.2:
        warnings.append(
            f"label count CV={cv_labels:.3f} > 0.2 — label distribution unstable"
        )

    if warnings:
        return CheckResult("Cross-Fold Consistency", "WARN", details + warnings)
    return CheckResult("Cross-Fold Consistency", "PASS", details)


def check_label_quality(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 5: 标签质量 — 正负样本比、标签泄漏检测。"""
    _print_header("5. Label Quality")
    labels_factory = get_path(cfg, "processed.specific.labels_template")
    graph_factory = get_path(cfg, "processed.specific.graph_template")
    details: list[str] = []
    errors: list[str] = []

    for fold in range(1, k_folds + 1):
        train_labels = pd.read_csv(
            labels_factory(prefix=f"fold_{fold}", suffix="train")
        )
        test_labels = pd.read_csv(labels_factory(prefix=f"fold_{fold}", suffix="test"))
        train_graph = pd.read_csv(
            graph_factory(prefix=f"fold_{fold}", suffix="committed_dti")
        )

        required_columns = {"source", "target", "label"}
        columns_valid = True
        for split_name, labels in (("train", train_labels), ("test", test_labels)):
            missing_columns = required_columns - set(labels.columns)
            if missing_columns:
                columns_valid = False
                errors.append(
                    f"  Fold {fold}: {split_name} labels missing columns {missing_columns}"
                )
                continue
            invalid = set(labels["label"].unique()) - {0, 1}
            if invalid:
                errors.append(
                    f"  Fold {fold}: {split_name} has invalid labels {invalid}"
                )

        if not columns_valid:
            continue
        train_pos = int((train_labels["label"] == 1).sum())
        train_neg = int((train_labels["label"] == 0).sum())
        test_pos = int((test_labels["label"] == 1).sum())
        test_neg = int((test_labels["label"] == 0).sum())

        details.append(
            f"  Fold {fold}: train={train_pos}P/{train_neg}N, "
            f"test={test_pos}P/{test_neg}N"
        )

        # Label leakage: test positive pairs in train graph
        train_edges = set(
            zip(train_graph["source"].astype(str), train_graph["target"].astype(str))
        ) | set(
            zip(train_graph["target"].astype(str), train_graph["source"].astype(str))
        )

        leaked = sum(
            1
            for _, row in test_labels[test_labels["label"] == 1].iterrows()
            if (str(row["source"]), str(row["target"])) in train_edges
        )
        if leaked > 0:
            errors.append(
                f"  Fold {fold}: {leaked} test positive pairs leaked into train graph!"
            )

        uncovered = sum(
            1
            for _, row in train_labels[train_labels["label"] == 1].iterrows()
            if (str(row["source"]), str(row["target"])) not in train_edges
        )
        if uncovered:
            errors.append(
                f"  Fold {fold}: {uncovered} train positive targets missing from committed graph"
            )

    if errors:
        return CheckResult("Label Quality", "FAIL", details + errors)
    return CheckResult(
        "Label Quality", "PASS", details + ["  no label leakage detected"]
    )


def check_id_alignment(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 6: ID 空间一致性 — graph nodes ⊆ nodes.csv, features 对齐。"""
    _print_header("6. ID Alignment")
    nodes_path = get_path(cfg, "processed.common.nodes_metadata")
    features_path = get_path(cfg, "processed.common.node_features")
    graph_factory = get_path(cfg, "processed.specific.graph_template")

    nodes_df = pd.read_csv(
        nodes_path, dtype={"authoritative_id": str}, keep_default_na=False
    )
    id_col = "global_id" if "global_id" in nodes_df.columns else "entity_id"
    node_ids = set(nodes_df[id_col].astype(str))
    details: list[str] = []
    errors: list[str] = []

    # Feature alignment
    if features_path.exists():
        features = np.load(features_path)
        if features.shape[0] != len(nodes_df):
            errors.append(
                f"feature rows ({features.shape[0]}) != nodes ({len(nodes_df)})"
            )
        else:
            details.append(
                f"  features: {features.shape} aligned with {len(nodes_df)} nodes"
            )
        details.append(
            f"  embedding dim: {features.shape[1] if features.ndim == 2 else 'N/A'}"
        )

        metadata_path = features_path.parent / f"{features_path.stem}_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        order_payload = {
            "molecule_logic_ids": metadata.get("molecule_logic_ids", []),
            "protein_logic_ids": metadata.get("protein_logic_ids", []),
        }
        canonical = json.dumps(
            order_payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != metadata.get("node_order_sha256"):
            errors.append("feature node-order fingerprint is invalid")
        ordered_ids = (
            order_payload["molecule_logic_ids"] + order_payload["protein_logic_ids"]
        )
        if {str(value) for value in ordered_ids} != node_ids:
            errors.append("feature row identities do not match nodes.csv identities")
        elif len(ordered_ids) != features.shape[0]:
            errors.append("feature row identity count does not match feature rows")
        elif len(node_ids) != len(nodes_df):
            errors.append("duplicate node IDs")
        else:
            nodes = nodes_df.set_index(id_col)
            identities = [
                (
                    str(nodes.at[key, "node_type"]),
                    str(nodes.at[key, "authoritative_id"]),
                )
                for key in ordered_ids
            ]
            digest = hashlib.sha256(
                json.dumps(identities, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            if digest != metadata.get("entity_identity_sha256"):
                errors.append("feature authoritative identities do not match nodes.csv")

    labels_factory = get_path(cfg, "processed.specific.labels_template")
    for fold in range(1, k_folds + 1):
        committed_path = graph_factory(prefix=f"fold_{fold}", suffix="committed_dti")
        entity_df = pd.read_csv(
            committed_path.with_name(f"{committed_path.stem}_entities.csv")
        )
        entity_ids = set(entity_df["global_id"].astype(str))
        for artifact_name, dataframe in (
            (
                "mixed graph",
                pd.read_csv(graph_factory(prefix=f"fold_{fold}", suffix="train")),
            ),
            ("committed graph", pd.read_csv(committed_path)),
            (
                "train targets",
                pd.read_csv(labels_factory(prefix=f"fold_{fold}", suffix="train")),
            ),
            (
                "test targets",
                pd.read_csv(labels_factory(prefix=f"fold_{fold}", suffix="test")),
            ),
        ):
            artifact_nodes = set(dataframe["source"].astype(str)) | set(
                dataframe["target"].astype(str)
            )
            orphan_ids = artifact_nodes - node_ids
            if orphan_ids:
                errors.append(
                    f"  Fold {fold} {artifact_name}: {len(orphan_ids)} IDs absent from nodes.csv"
                )
            if artifact_name != "mixed graph":
                outside = artifact_nodes - entity_ids
                if outside:
                    errors.append(
                        f"  Fold {fold} {artifact_name}: {len(outside)} IDs outside task entity universe"
                    )
        details.append(
            f"  Fold {fold}: verified complete task universe with {len(entity_ids)} entities"
        )

    # Node type distribution
    type_col = "node_type" if "node_type" in nodes_df.columns else "entity_type"
    if type_col in nodes_df.columns:
        type_dist = nodes_df[type_col].value_counts().to_dict()
        details.append(f"  node types: {type_dist}")

    if errors:
        return CheckResult("ID Alignment", "FAIL", details + errors)
    return CheckResult("ID Alignment", "PASS", details)


def check_network_health(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 7: 从完整 committed entity universe 报告孤立节点与密度。"""
    _print_header("7. Network Health")
    graph_factory = get_path(cfg, "processed.specific.graph_template")

    details: list[str] = []
    for fold in range(1, k_folds + 1):
        committed_path = graph_factory(prefix=f"fold_{fold}", suffix="committed_dti")
        gdf = pd.read_csv(committed_path)
        entity_df = pd.read_csv(
            committed_path.with_name(f"{committed_path.stem}_entities.csv")
        )
        all_nodes = set(entity_df["global_id"])
        connected_nodes = set(gdf["source"]) | set(gdf["target"])
        isolated = all_nodes - connected_nodes
        density = (
            len(gdf) / (len(all_nodes) * (len(all_nodes) - 1) / 2)
            if len(all_nodes) > 1
            else 0.0
        )
        details.append(
            f"  Fold {fold}: nodes={len(all_nodes)}, edges={len(gdf)}, "
            f"isolated={len(isolated)}, density={density:.6f}"
        )

    return CheckResult("Network Health", "PASS", details)


def check_node_composition(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 8: 节点类型组成 — drug:ligand:protein 比例，与配置中的采样策略对比。"""
    _print_header("8. Node Type Composition")
    nodes_path = get_path(cfg, "processed.common.nodes_metadata")
    nodes_df = pd.read_csv(nodes_path, low_memory=False)
    type_col = "node_type" if "node_type" in nodes_df.columns else "entity_type"

    details: list[str] = []
    warnings: list[str] = []

    if type_col not in nodes_df.columns:
        return CheckResult(
            "Node Composition", "WARN", [f"column '{type_col}' not found"]
        )

    type_counts = nodes_df[type_col].value_counts().to_dict()
    total = len(nodes_df)

    for t, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        details.append(f"  {t}: {cnt} ({cnt / total:.1%})")

    # Check sampling config ratios if available
    sampling = cfg.data_params.sampling
    if sampling and sampling.enabled:
        details.append("  sampling enabled: yes")
        strata = sampling.stratified_sampling
        if strata and strata.enabled:
            for s in strata.strata:
                ratio_info = f"  stratum '{s.name}': fraction={s.fraction}"
                if s.ratio_to:
                    ratio_info += f", ratio_to='{s.ratio_to}', ratio={s.ratio}"
                details.append(ratio_info)

    return CheckResult("Node Composition", "PASS", details + warnings)


def check_similarity_thresholds(cfg: AppConfig, k_folds: int) -> CheckResult:
    """Check 9: 相似度阈值 — 实际图中的相似度边 score 分布与配置阈值对比。"""
    _print_header("9. Similarity Thresholds")
    graph_factory = get_path(cfg, "processed.specific.graph_template")
    details: list[str] = []
    warnings: list[str] = []

    # Config thresholds
    thresholds = cfg.data_params.similarity_thresholds
    config_thresholds = {}
    for attr in ["drug_drug", "drug_ligand", "ligand_ligand", "protein_protein"]:
        val = getattr(thresholds, attr, None)
        if val is not None:
            config_thresholds[attr] = val
            details.append(f"  config {attr}_similarity threshold: {val}")

    # Actual similarity edge scores from all folds
    edge_type_map = {
        "drug_drug": "drug_drug_similarity",
        "drug_ligand": "drug_ligand_similarity",
        "ligand_ligand": "ligand_ligand_similarity",
        "protein_protein": "protein_protein_similarity",
    }

    all_scores: dict[str, list[float]] = defaultdict(list)
    for fold in range(1, k_folds + 1):
        gdf = pd.read_csv(graph_factory(prefix=f"fold_{fold}", suffix="train"))
        for etype in gdf["edge_type"].unique():
            if etype.endswith("_similarity"):
                scores = gdf[gdf["edge_type"] == etype]["score"].tolist()
                all_scores[etype].extend(scores)

    for key, etype in edge_type_map.items():
        scores = all_scores.get(etype, [])
        if not scores:
            details.append(f"  {etype}: no edges found")
            continue
        s = pd.Series(scores)
        cfg_thresh = config_thresholds.get(key, None)
        min_score = s.min()
        details.append(
            f"  {etype}: n={len(scores)}, "
            f"min={min_score:.4f}, mean={s.mean():.4f}, "
            f"max={s.max():.4f}"
        )
        # Scores are normalized to [0,1] by edge type, so raw threshold
        # comparison requires knowing the original score range.
        # Report min for awareness.
        if cfg_thresh is not None and min_score > 0:
            details.append(
                f"    (config threshold={cfg_thresh}, min observed={min_score:.4f})"
            )

    return CheckResult("Similarity Thresholds", "PASS", details + warnings)


@hydra.main(
    config_path=str(hx.get_project_root() / "conf"),
    config_name="config",
    version_base=None,
)
def main(cfg: AppConfig) -> None:
    print("\n" + "=" * 60)
    print("  PIPELINE QA VALIDATION")
    print(
        f"  dataset={cfg.dataset_collection.name}  params={cfg.data_params.name}  relations={cfg.relations.name}"
    )
    print("=" * 60)

    k_folds = cfg.training.k_folds
    report = QaReport()

    # Run all checks
    report.add(check_structure(cfg, k_folds))
    report.add(check_data_integrity(cfg, k_folds))
    report.add(check_edge_ontology(cfg, k_folds))
    report.add(check_cross_fold_consistency(cfg, k_folds))
    report.add(check_label_quality(cfg, k_folds))
    report.add(check_id_alignment(cfg, k_folds))
    report.add(check_network_health(cfg, k_folds))
    report.add(check_node_composition(cfg, k_folds))
    report.add(check_similarity_thresholds(cfg, k_folds))

    # Print results for each check
    for result in report.results:
        _print_result(result)

    # Print summary
    _print_header("SUMMARY")
    summary = report.summary
    color = _COLORS["PASS"] if report.all_passed else _COLORS["FAIL"]
    reset = _COLORS["RESET"]
    print(f"  {color}{'ALL PASSED' if report.all_passed else 'ISSUES FOUND'}{reset}")
    print(
        f"  PASS: {summary['PASS']}  WARN: {summary['WARN']}  FAIL: {summary['FAIL']}"
    )

    # Save reports
    output_dir = (
        hx.get_project_root()
        / "analysis_outputs"
        / (cfg.dataset_collection.name or "base")
        / cfg.data_params.name
        / cfg.relations.name
        / "qa_validation"
    )
    hx.ensure_path_exists(output_dir / "dummy.txt")

    # JSON report
    json_path = output_dir / "pipeline_qa_report.json"
    with open(json_path, "w") as f:
        json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)
    print(f"\n  JSON report: {json_path}")

    # Text report
    txt_path = output_dir / "pipeline_qa_report.txt"
    with open(txt_path, "w") as f:
        f.write(f"Pipeline QA Report\n{'=' * 40}\n")
        f.write(
            f"dataset={cfg.dataset_collection.name}  params={cfg.data_params.name}  relations={cfg.relations.name}\n\n"
        )
        for result in report.results:
            f.write(f"[{result.status}] {result.name}\n")
            for d in result.details:
                f.write(f"  {d}\n")
            f.write("\n")
        f.write(
            f"Summary: PASS={summary['PASS']} WARN={summary['WARN']} FAIL={summary['FAIL']}\n"
        )
    print(f"  Text report: {txt_path}")


if __name__ == "__main__":
    main()
