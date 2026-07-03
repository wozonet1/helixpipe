from dataclasses import dataclass
from typing import Optional

import pandas as pd

from helixpipe.configs.graph_ontology import node_types_by_category
from helixpipe.data_processing.services.components.entity_validation import (
    EntityValidationComponentResult,
    MoleculeEntityValidator,
    ProteinEntityValidator,
)
from helixpipe.data_processing.services.components.molecule_property_filtering import (
    MoleculePropertyFilterer,
)
from helixpipe.diagnostics import (
    AuditComponentSummary,
    AuditStepContext,
    AuditStepSummary,
    AuditWarning,
)
from helixpipe.typing import AppConfig

from .audit import validate_entities_audit_context


@dataclass(frozen=True)
class ValidateEntitiesData:
    valid_entities_df: pd.DataFrame


@dataclass(frozen=True)
class ValidateEntitiesStepResult:
    data: ValidateEntitiesData
    audit_summary: AuditStepSummary


def run_validate_entities_step(
    enriched_df: pd.DataFrame,
    config: AppConfig,
    audit_context: Optional[AuditStepContext] = None,
) -> ValidateEntitiesStepResult:
    """校验并筛选 physical graph 编译前可准入的实体。"""

    context = audit_context or validate_entities_audit_context()
    validated_indices: list = []
    component_summaries: list[AuditComponentSummary] = []

    molecule_types = node_types_by_category(config.knowledge_graph, "molecule")
    molecule_mask = enriched_df["entity_type"].isin(molecule_types)
    protein_types = node_types_by_category(config.knowledge_graph, "protein")
    protein_mask = enriched_df["entity_type"].isin(protein_types)
    _require_dti_entity_categories(molecule_mask, protein_mask)
    unrouted_mask = ~(molecule_mask | protein_mask)
    warnings: list[AuditWarning] = []
    if unrouted_mask.any():
        unrouted_df = enriched_df[unrouted_mask]
        warnings.append(
            AuditWarning.from_affected_records(
                code="unrouted_entity_type",
                affected_records=unrouted_df,
                message=(
                    "Some entities were not routed to molecule or protein validation. "
                    "This indicates an upstream ontology or entity-manifest contract gap."
                ),
                owner="validate_entities",
                metadata={
                    "expected_entity_types": {
                        "molecule": sorted(str(value) for value in molecule_types),
                        "protein": sorted(str(value) for value in protein_types),
                    },
                    "unrouted_entity_type_counts": _value_counts(
                        unrouted_df, "entity_type"
                    ),
                },
            )
        )

    molecule_result = _run_entity_validator(
        validator=MoleculeEntityValidator(
            config=config,
            audit_context=context.for_component("MoleculeEntityValidator"),
        ),
        entities_df=enriched_df[molecule_mask],
    )
    molecule_df = enriched_df[molecule_mask]
    molecule_valid_mask = molecule_result.data.valid_mask
    component_summaries.append(molecule_result.audit_summary)

    molecule_property_result = MoleculePropertyFilterer(
        config=config,
        audit_context=context.for_component("MoleculePropertyFilterer"),
    ).filter(molecule_df.loc[molecule_valid_mask].copy())
    molecule_property_mask = molecule_property_result.data.valid_mask
    validated_indices.extend(
        molecule_property_mask[molecule_property_mask].index.tolist()
    )
    component_summaries.append(molecule_property_result.audit_summary)

    protein_result = _run_entity_validator(
        validator=ProteinEntityValidator(
            config=config,
            audit_context=context.for_component("ProteinEntityValidator"),
        ),
        entities_df=enriched_df[protein_mask],
    )
    protein_valid_mask = protein_result.data.valid_mask
    validated_indices.extend(protein_valid_mask[protein_valid_mask].index.tolist())
    component_summaries.append(protein_result.audit_summary)

    valid_df = enriched_df.loc[validated_indices].copy()
    return ValidateEntitiesStepResult(
        data=ValidateEntitiesData(valid_entities_df=valid_df),
        audit_summary=build_validate_entities_audit_summary(
            component_summaries=component_summaries,
            enriched_df=enriched_df,
            valid_df=valid_df,
            audit_context=context,
            warnings=warnings,
        ),
    )


def _run_entity_validator(
    *,
    validator,
    entities_df: pd.DataFrame,
) -> EntityValidationComponentResult:
    """统一执行 entity validator；property filter 仍由分子分支显式编排。"""

    return validator.validate(entities_df)


def _require_dti_entity_categories(
    molecule_mask: pd.Series, protein_mask: pd.Series
) -> None:
    missing_categories = []
    if not molecule_mask.any():
        missing_categories.append("molecule")
    if not protein_mask.any():
        missing_categories.append("protein")
    if missing_categories:
        missing = ", ".join(missing_categories)
        raise ValueError(
            "DTI validate_entities step requires both molecule and protein "
            f"entity categories; missing: {missing}. Use a dedicated pipeline "
            "for non-DTI graph compilation."
        )


def build_validate_entities_audit_summary(
    *,
    component_summaries: list[AuditComponentSummary],
    enriched_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    audit_context: Optional[AuditStepContext] = None,
    warnings: Optional[list[AuditWarning]] = None,
) -> AuditStepSummary:
    """构造 validate_entities 的用户视角 overview projection。"""

    context = audit_context or validate_entities_audit_context()
    return context.from_components(
        component_summaries=component_summaries,
        input_count=len(enriched_df),
        output_count=len(valid_df),
        dropped_count=max(len(enriched_df) - len(valid_df), 0),
        warnings=warnings,
        metadata={
            "view_kind": "entity_validation_overview",
            "entity_type_counts": _value_counts(enriched_df, "entity_type"),
            "valid_entity_type_counts": _value_counts(valid_df, "entity_type"),
        },
    )


def _value_counts(dataframe: pd.DataFrame, column: str) -> dict[str, int]:
    if dataframe.empty or column not in dataframe.columns:
        return {}
    return {
        str(value): int(count)
        for value, count in dataframe[column].astype(object).value_counts().items()
    }
