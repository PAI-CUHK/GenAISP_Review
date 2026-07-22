#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


# =============================================================================
# Paths
# =============================================================================

FULL_RESULTS_ROOT = Path(
    "/media/disk1/huiziyu/AIPatientReview/"
    "AIPatientReview_Server/LabelResults/Full"
)

COMBINED_RUN_DIR = (
    FULL_RESULTS_ROOT
    / "combined_automatic_manual_extractions"
    / "latest"
)

SERVER_RQ4 = COMBINED_RUN_DIR / "jsonl/combined_rq4.jsonl"
LOCAL_RQ4 = Path("/mnt/data/combined_rq4(3).jsonl")
RQ4_PATH = SERVER_RQ4 if SERVER_RQ4.exists() else LOCAL_RQ4

SERVER_OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures"
    / "Figure4_Evaluation_Effectiveness"
)

LOCAL_OUTPUT_DIR = Path(
    "/mnt/data/Figure4_Separate_Panels/preview_outputs"
)

OUTPUT_DIR = (
    SERVER_OUTPUT_DIR
    if COMBINED_RUN_DIR.exists()
    else LOCAL_OUTPUT_DIR
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DPI = 600
INCLUDED_DECISIONS = {"include"}


# =============================================================================
# Categories
# =============================================================================

# Full framework retained. Only overlapping meta-analysis categories are
# collapsed. The four meta-analysis-aligned labels match the forest plot.
DOMAIN_ORDER = [
    "History Taking & Information Gathering",
    "Communication & Empathy",
    "Clinical Reasoning & Diagnostic Performance",
    "Management Planning",
    "Counseling & Patient Education",
    "OSCE Global Assessment & Overall Competence",
    "Confidence & Self-Efficacy",
    "Knowledge",
    "Perceived Learning",
    "Satisfaction & Acceptability",
    "Engagement & Adoption",
]

# Mapping from detailed RQ4 outcome domains to displayed rows.
DOMAIN_MAPPING = {
    "knowledge": "Knowledge",

    "history_taking": (
        "History Taking & Information Gathering"
    ),
    "information_gathering": (
        "History Taking & Information Gathering"
    ),
    "history_taking_or_information_gathering": (
        "History Taking & Information Gathering"
    ),

    "communication": "Communication & Empathy",
    "empathy_or_rapport": "Communication & Empathy",
    "empathy": "Communication & Empathy",
    "rapport": "Communication & Empathy",
    "professionalism": "Communication & Empathy",
    "empathy_or_professionalism": "Communication & Empathy",

    "clinical_reasoning": (
        "Clinical Reasoning & Diagnostic Performance"
    ),
    "diagnostic_accuracy": (
        "Clinical Reasoning & Diagnostic Performance"
    ),
    "diagnostic_performance": (
        "Clinical Reasoning & Diagnostic Performance"
    ),
    "diagnostic_reasoning": (
        "Clinical Reasoning & Diagnostic Performance"
    ),
    "clinical_decision_making": (
        "Clinical Reasoning & Diagnostic Performance"
    ),

    "management_planning": "Management Planning",

    "counseling_or_patient_education": (
        "Counseling & Patient Education"
    ),

    "osce_or_assessment_performance": (
        "OSCE Global Assessment & Overall Competence"
    ),
    "osce_performance": (
        "OSCE Global Assessment & Overall Competence"
    ),
    "assessment_performance": (
        "OSCE Global Assessment & Overall Competence"
    ),
    "overall_competence": (
        "OSCE Global Assessment & Overall Competence"
    ),
    "clinical_competence": (
        "OSCE Global Assessment & Overall Competence"
    ),
    "global_assessment": (
        "OSCE Global Assessment & Overall Competence"
    ),

    "self_efficacy_or_confidence": (
        "Confidence & Self-Efficacy"
    ),
    "confidence": "Confidence & Self-Efficacy",
    "self_efficacy": "Confidence & Self-Efficacy",

    "perceived_learning": "Perceived Learning",

    "satisfaction": (
        "Satisfaction & Acceptability"
    ),
    "acceptability": (
        "Satisfaction & Acceptability"
    ),

    "engagement": "Engagement & Adoption",
    "adoption_or_completion": (
        "Engagement & Adoption"
    ),
    "adoption": "Engagement & Adoption",
}

DIRECTION_ORDER = [
    "Favors generative simulated patient",
    "Neutral or mixed",
    "Favors comparator",
    "Descriptive / no comparison",
]

DIRECTION_X = {
    category: float(index)
    for index, category in enumerate(DIRECTION_ORDER)
}

DESIGN_MARKERS = {
    "Randomized comparison": "o",
    "Nonrandomized comparison": "s",
    "Single-group / descriptive": "^",
}

DESIGN_PRIORITY = {
    "Single-group / descriptive": 0,
    "Nonrandomized comparison": 1,
    "Randomized comparison": 2,
}

EVIDENCE_COLORS = {
    "Objective evidence": "#4F89A5",
    "Self-reported / qualitative evidence": "#FFFFFF",
    "Mixed evidence": "#AFCBD8",
}

SAMPLE_SIZE_AREAS = {
    "Not reported": 28.0,
    "<30": 48.0,
    "30–99": 74.0,
    "100–299": 104.0,
    "≥300": 142.0,
}


# =============================================================================
# Figure geometry
# =============================================================================

FIGURE_WIDTH = 15.8
FIGURE_HEIGHT = 9.6

# Main plot geometry.
PLOT_LEFT = 0.285
PLOT_BOTTOM = 0.245
PLOT_WIDTH = 0.700
PLOT_HEIGHT = 0.675

# Legend-row geometry.
#
# The first legend block begins exactly at PLOT_LEFT. The last legend block
# ends exactly at PLOT_LEFT + PLOT_WIDTH.
LEGEND_BOTTOM = 0.055
LEGEND_HEIGHT = 0.112
LEGEND_GAP = 0.004

# Allocate more horizontal space to the sample-size legend because it contains
# five entries arranged on one row.
LEGEND_DESIGN_WIDTH = 0.145
LEGEND_EVIDENCE_WIDTH = 0.150
LEGEND_SIGNIFICANCE_WIDTH = 0.175

LEGEND_SAMPLE_WIDTH = (
    PLOT_WIDTH
    - LEGEND_DESIGN_WIDTH
    - LEGEND_EVIDENCE_WIDTH
    - LEGEND_SIGNIFICANCE_WIDTH
    - 3 * LEGEND_GAP
)

if LEGEND_SAMPLE_WIDTH <= 0:
    raise ValueError(
        "Legend widths and gaps exceed the main plot width."
    )


# =============================================================================
# Visual style
# =============================================================================

TEXT_COLOR = "#263238"
SECONDARY_TEXT_COLOR = "#5C6870"
GRID_COLOR = "#D9E0E5"
NON_SIGNIFICANT_EDGE = "#A7B1B7"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 10.2,
        "axes.titlesize": 14.2,
        "axes.labelsize": 11.4,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#AEB8BE",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# =============================================================================
# Loading and normalization
# =============================================================================

def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"RQ4 JSONL was not found: {path}"
        )

    records: list[dict[str, Any]] = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        for line_number, line in enumerate(
            handle,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            value = json.loads(line)

            if (
                isinstance(value, dict)
                and isinstance(value.get("payload"), dict)
            ):
                value = value["payload"]

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected an object at "
                    f"{path}:{line_number}."
                )

            decision = str(
                (
                    value.get("eligibility", {})
                    or {}
                ).get(
                    "decision",
                    "",
                )
            ).strip().lower()

            if decision in INCLUDED_DECISIONS:
                records.append(value)

    if not records:
        raise RuntimeError(
            "No included RQ4 records were available."
        )

    return records


def evaluation_unit_key(
    record: dict[str, Any],
    unit: dict[str, Any],
) -> str:
    return "|".join(
        [
            str(
                record.get(
                    "paper_id",
                    "",
                )
            ).strip(),
            str(
                unit.get(
                    "study_id",
                    "",
                )
            ).strip(),
            str(
                unit.get(
                    "system_id",
                    "",
                )
            ).strip(),
            str(
                unit.get(
                    "evaluation_id",
                    "",
                )
            ).strip(),
        ]
    )



def study_level_key(
    record: dict[str, Any],
    unit: dict[str, Any],
) -> str:
    """
    Identify a study independently of its evaluation units.

    paper_id + study_id is preferred. When study_id is missing, all evaluation
    units within the paper are treated as belonging to one study, which is more
    faithful to the requested study-level aggregation than retaining separate
    evaluation-unit markers.
    """
    paper_id = str(
        record.get(
            "paper_id",
            "",
        )
    ).strip()

    study_id = str(
        unit.get(
            "study_id",
            "",
        )
    ).strip()

    if not study_id:
        study_id = "study_not_separately_identified"

    return "|".join(
        [
            paper_id,
            study_id,
        ]
    )


def strongest_design_family(
    values: list[str],
) -> str:
    """Return the strongest design represented within a study-domain group."""
    available = [
        str(value)
        for value in values
        if str(value) in DESIGN_PRIORITY
    ]

    if not available:
        return "Single-group / descriptive"

    return max(
        available,
        key=lambda value: DESIGN_PRIORITY[
            value
        ],
    )

def participant_count(
    unit: dict[str, Any],
) -> tuple[int | None, str]:
    flow = unit.get(
        "participant_flow",
        {},
    ) or {}

    for field in (
        "participants_analyzed_unique",
        "participants_completed_unique",
        "participants_enrolled_unique",
    ):
        value = flow.get(field)

        if isinstance(value, int) and value >= 0:
            return value, field

    return None, "not_reported"


def sample_size_category(
    value: int | None,
) -> str:
    if value is None:
        return "Not reported"

    if value < 30:
        return "<30"

    if value < 100:
        return "30–99"

    if value < 300:
        return "100–299"

    return "≥300"


def design_family(
    unit: dict[str, Any],
) -> str:
    design = unit.get(
        "evaluation_design",
        {},
    ) or {}

    overall = str(
        design.get("overall_design_broad")
        or ""
    )

    primary = str(
        design.get("primary_quantitative_design")
        or ""
    )

    randomized = str(
        design.get("allocation_randomized")
        or ""
    )

    randomized_designs = {
        "cluster_randomized",
        "randomized_parallel_controlled",
        "randomized_crossover",
    }

    if (
        overall in randomized_designs
        or primary in randomized_designs
        or randomized == "yes"
    ):
        return "Randomized comparison"

    if (
        overall == "nonrandomized_comparative"
        or primary == "nonrandomized_comparative"
    ):
        return "Nonrandomized comparison"

    return "Single-group / descriptive"


def normalize_domain_key(
    value: Any,
) -> str:
    """Normalize an extracted categorical value for robust mapping."""
    normalized = str(
        value
        or ""
    ).strip().lower()

    for character in (
        "-",
        "/",
        "&",
        "(",
        ")",
        ",",
        ":",
    ):
        normalized = normalized.replace(
            character,
            "_",
        )

    normalized = "_".join(
        token
        for token in normalized.split()
        if token
    )

    while "__" in normalized:
        normalized = normalized.replace(
            "__",
            "_",
        )

    return normalized.strip(
        "_"
    )


def normalize_domain(
    outcome: dict[str, Any],
) -> tuple[str | None, str]:
    """
    Map an outcome to the full displayed framework.

    The mapping collapses only the overlapping pairs required to align the
    harvest plot with the meta-analysis. All other original categories remain.
    """
    candidates = [
        (
            "outcome_domain_detailed",
            outcome.get(
                "outcome_domain_detailed"
            ),
        ),
        (
            "outcome_domain_broad",
            outcome.get(
                "outcome_domain_broad"
            ),
        ),
    ]

    for field_name, raw_value in candidates:
        key = normalize_domain_key(
            raw_value
        )

        if not key:
            continue

        exact = DOMAIN_MAPPING.get(
            key
        )

        if exact is not None:
            return (
                exact,
                f"exact:{field_name}={key}",
            )

        # Conservative fallbacks for schema and spelling variation.
        if (
            "history_taking" in key
            or "information_gathering" in key
        ):
            return (
                "History Taking & Information Gathering",
                f"fallback:{field_name}={key}",
            )

        if any(
            term in key
            for term in (
                "communication",
                "empathy",
                "rapport",
                "professionalism",
            )
        ):
            return (
                "Communication & Empathy",
                f"fallback:{field_name}={key}",
            )

        if any(
            term in key
            for term in (
                "clinical_reasoning",
                "diagnostic_accuracy",
                "diagnostic_performance",
                "diagnostic_reasoning",
                "clinical_decision",
            )
        ):
            return (
                "Clinical Reasoning & Diagnostic Performance",
                f"fallback:{field_name}={key}",
            )

        if any(
            term in key
            for term in (
                "osce",
                "overall_competence",
                "clinical_competence",
                "global_assessment",
                "assessment_performance",
            )
        ):
            return (
                "OSCE Global Assessment & Overall Competence",
                f"fallback:{field_name}={key}",
            )

        if "knowledge" in key:
            return (
                "Knowledge",
                f"fallback:{field_name}={key}",
            )

        if "management" in key:
            return (
                "Management Planning",
                f"fallback:{field_name}={key}",
            )

        if (
            "counsel" in key
            or "patient_education" in key
        ):
            return (
                "Counseling & Patient Education",
                f"fallback:{field_name}={key}",
            )

        if (
            "confidence" in key
            or "self_efficacy" in key
        ):
            return (
                "Confidence & Self-Efficacy",
                f"fallback:{field_name}={key}",
            )

        if "perceived_learning" in key:
            return (
                "Perceived Learning",
                f"fallback:{field_name}={key}",
            )

        if (
            "satisfaction" in key
            or "acceptability" in key
        ):
            return (
                "Satisfaction & Acceptability",
                f"fallback:{field_name}={key}",
            )

        if (
            "engagement" in key
            or "adoption" in key
            or "completion" in key
        ):
            return (
                "Engagement & Adoption",
                f"fallback:{field_name}={key}",
            )

    detailed = normalize_domain_key(
        outcome.get(
            "outcome_domain_detailed"
        )
    )
    broad = normalize_domain_key(
        outcome.get(
            "outcome_domain_broad"
        )
    )

    return (
        None,
        (
            "unmapped:"
            f"detailed={detailed or 'missing'};"
            f"broad={broad or 'missing'}"
        ),
    )


def normalize_method_class(
    outcome: dict[str, Any],
) -> str:
    method = str(
        outcome.get("measurement_method")
        or ""
    )

    evaluator_types = {
        str(value)
        for value in (
            outcome.get("evaluator_types", [])
            or []
        )
    }

    if method in {
        "objective_knowledge_test",
        "faculty_or_expert_rating",
        "peer_rating",
        "standardized_patient_rating",
        "automated_model_or_algorithmic_score",
        "interaction_log_or_usage_metric",
        "technical_system_metric",
        "time_or_cost_measurement",
        "objective_performance_assessment",
    }:
        return "objective"

    if method in {
        "validated_questionnaire",
        "study_specific_questionnaire",
        "learner_self_report",
        "interview_or_focus_group",
        "content_analysis",
    }:
        return "self_report_or_qualitative"

    if method == "other":
        objective_evaluators = {
            "automated_system",
            "language_model_evaluator",
            "faculty_or_educator",
            "clinician_expert",
            "independent_blinded_rater",
            "independent_unblinded_rater",
            "human_standardized_patient",
            "peer_learner",
        }

        if evaluator_types & objective_evaluators:
            return "objective"

        return "self_report_or_qualitative"

    return "self_report_or_qualitative"


def aggregate_direction(
    values: list[str],
) -> str:
    value_set = {
        str(value)
        for value in values
    }

    favors_intervention = (
        "favors_generative_simulated_patient"
        in value_set
    )

    favors_comparator = (
        "favors_comparator"
        in value_set
    )

    if favors_intervention and favors_comparator:
        return "Neutral or mixed"

    if favors_intervention:
        return (
            "Favors generative simulated patient"
        )

    if favors_comparator:
        return "Favors comparator"

    if value_set & {
        "mixed_or_domain_specific",
        "no_meaningful_difference",
    }:
        return "Neutral or mixed"

    return "Descriptive / no comparison"


def deterministic_jitter(
    key: str,
    scale: float,
) -> float:
    digest = hashlib.sha256(
        key.encode("utf-8")
    ).hexdigest()

    integer = int(
        digest[:8],
        16,
    )

    unit_value = (
        integer
        / float(0xFFFFFFFF)
    )

    return (
        unit_value - 0.5
    ) * 2.0 * scale


def build_tables(
    records: list[dict[str, Any]],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Build outcome-level and STUDY-domain-level tables.

    All outcome records from the same study that map to the same displayed
    domain are appended before direction, evidence source, significance, design,
    and sample size are summarized. This explicitly merges communication and
    empathy outcomes from the same study, and merges clinical-reasoning and
    diagnostic-performance outcomes from the same study.
    """
    mapping_rows: list[
        dict[str, Any]
    ] = []

    for record in records:
        for unit in (
            record.get(
                "study_units",
                [],
            )
            or []
        ):
            if not isinstance(
                unit,
                dict,
            ):
                continue

            unit_key = evaluation_unit_key(
                record,
                unit,
            )

            study_key = study_level_key(
                record,
                unit,
            )

            learner_count, learner_source = (
                participant_count(
                    unit
                )
            )

            unit_design = design_family(
                unit
            )

            for outcome in (
                unit.get(
                    "outcome_records",
                    [],
                )
                or []
            ):
                if not isinstance(
                    outcome,
                    dict,
                ):
                    continue

                mapped_domain, mapping_basis = (
                    normalize_domain(
                        outcome
                    )
                )

                mapping_rows.append(
                    {
                        "paper_id": str(
                            record.get(
                                "paper_id",
                                "",
                            )
                        ),
                        "study_id": str(
                            unit.get(
                                "study_id",
                                "",
                            )
                        ),
                        "system_id": str(
                            unit.get(
                                "system_id",
                                "",
                            )
                        ),
                        "evaluation_id": str(
                            unit.get(
                                "evaluation_id",
                                "",
                            )
                        ),
                        "study_key": (
                            study_key
                        ),
                        "unit_key": (
                            unit_key
                        ),
                        "unit_design_family": (
                            unit_design
                        ),
                        "learner_count": (
                            learner_count
                        ),
                        "learner_count_source": (
                            learner_source
                        ),
                        "outcome_id": (
                            outcome.get(
                                "outcome_id"
                            )
                        ),
                        "outcome_name": (
                            outcome.get(
                                "outcome_name"
                            )
                        ),
                        "raw_outcome_domain_broad": (
                            outcome.get(
                                "outcome_domain_broad"
                            )
                        ),
                        "raw_outcome_domain_detailed": (
                            outcome.get(
                                "outcome_domain_detailed"
                            )
                        ),
                        "normalized_domain": (
                            mapped_domain
                        ),
                        "domain_mapping_basis": (
                            mapping_basis
                        ),
                        "direction_of_effect": (
                            outcome.get(
                                "direction_of_effect"
                            )
                        ),
                        "statistical_significance": (
                            outcome.get(
                                "statistical_significance"
                            )
                        ),
                        "measurement_method_raw": (
                            outcome.get(
                                "measurement_method"
                            )
                        ),
                        "method_class": (
                            normalize_method_class(
                                outcome
                            )
                        ),
                        "outcome_role": (
                            outcome.get(
                                "outcome_role"
                            )
                        ),
                    }
                )

    mapping_df = pd.DataFrame(
        mapping_rows
    )

    if mapping_df.empty:
        raise RuntimeError(
            "No RQ4 outcome records were available."
        )

    mapped_df = mapping_df.loc[
        mapping_df[
            "normalized_domain"
        ].isin(
            DOMAIN_ORDER
        )
    ].copy()

    unmapped_df = mapping_df.loc[
        ~mapping_df[
            "normalized_domain"
        ].isin(
            DOMAIN_ORDER
        )
    ].copy()

    if mapped_df.empty:
        raise RuntimeError(
            "No educational outcomes mapped to "
            "the displayed framework."
        )

    aggregate_rows: list[
        dict[str, Any]
    ] = []

    # CRITICAL: group at STUDY x DISPLAYED DOMAIN, not evaluation unit x domain.
    grouped = mapped_df.groupby(
        [
            "study_key",
            "normalized_domain",
        ],
        sort=True,
        dropna=False,
    )

    for (
        study_key,
        domain,
    ), subset in grouped:
        method_classes = set(
            subset[
                "method_class"
            ]
        )

        if method_classes == {
            "objective"
        }:
            evidence_class = (
                "Objective evidence"
            )

        elif method_classes == {
            "self_report_or_qualitative"
        }:
            evidence_class = (
                "Self-reported / qualitative evidence"
            )

        else:
            evidence_class = (
                "Mixed evidence"
            )

        significance_values = set(
            subset[
                "statistical_significance"
            ]
            .fillna("")
            .astype(str)
        )

        valid_learner_counts = [
            int(
                value
            )
            for value in subset[
                "learner_count"
            ]
            if pd.notna(
                value
            )
            and int(
                value
            )
            >= 0
        ]

        # Do not sum potentially overlapping evaluation-unit samples.
        learner_count = (
            max(
                valid_learner_counts
            )
            if valid_learner_counts
            else None
        )

        raw_detailed_domains = sorted(
            {
                str(
                    value
                )
                for value in subset[
                    "raw_outcome_domain_detailed"
                ]
                .fillna("")
                .astype(str)
                if str(
                    value
                ).strip()
            }
        )

        raw_broad_domains = sorted(
            {
                str(
                    value
                )
                for value in subset[
                    "raw_outcome_domain_broad"
                ]
                .fillna("")
                .astype(str)
                if str(
                    value
                ).strip()
            }
        )

        unit_keys = sorted(
            {
                str(
                    value
                )
                for value in subset[
                    "unit_key"
                ]
                .fillna("")
                .astype(str)
                if str(
                    value
                ).strip()
            }
        )

        aggregate_rows.append(
            {
                "paper_id": " | ".join(
                    sorted(
                        {
                            str(
                                value
                            )
                            for value in subset[
                                "paper_id"
                            ]
                            .fillna("")
                            .astype(str)
                            if str(
                                value
                            ).strip()
                        }
                    )
                ),
                "study_id": " | ".join(
                    sorted(
                        {
                            str(
                                value
                            )
                            for value in subset[
                                "study_id"
                            ]
                            .fillna("")
                            .astype(str)
                            if str(
                                value
                            ).strip()
                        }
                    )
                ),
                "study_key": (
                    study_key
                ),
                "normalized_domain": (
                    domain
                ),
                "design_family": (
                    strongest_design_family(
                        subset[
                            "unit_design_family"
                        ]
                        .fillna("")
                        .astype(str)
                        .tolist()
                    )
                ),
                "learner_count": (
                    learner_count
                ),
                "learner_count_source": (
                    "maximum_unique_count_across_"
                    "merged_evaluation_units"
                    if learner_count is not None
                    else "not_reported"
                ),
                "sample_size_category": (
                    sample_size_category(
                        learner_count
                    )
                ),
                "effect_direction": (
                    aggregate_direction(
                        subset[
                            "direction_of_effect"
                        ]
                        .fillna("")
                        .astype(str)
                        .tolist()
                    )
                ),
                "evidence_class": (
                    evidence_class
                ),
                "contains_statistically_significant_result": int(
                    "statistically_significant"
                    in significance_values
                ),
                "n_outcome_records": int(
                    len(
                        subset
                    )
                ),
                "n_evaluation_units_merged": int(
                    len(
                        unit_keys
                    )
                ),
                "n_source_detailed_domains": int(
                    len(
                        raw_detailed_domains
                    )
                ),
                "source_detailed_domains": (
                    " | ".join(
                        raw_detailed_domains
                    )
                ),
                "source_broad_domains": (
                    " | ".join(
                        raw_broad_domains
                    )
                ),
                "evaluation_unit_keys": (
                    " | ".join(
                        unit_keys
                    )
                ),
                "outcome_ids": " | ".join(
                    sorted(
                        {
                            str(
                                value
                            )
                            for value in subset[
                                "outcome_id"
                            ]
                            if pd.notna(
                                value
                            )
                        }
                    )
                ),
                "raw_direction_values": " | ".join(
                    sorted(
                        {
                            str(
                                value
                            )
                            for value in subset[
                                "direction_of_effect"
                            ]
                            .fillna("")
                            .astype(str)
                        }
                    )
                ),
                "raw_significance_values": " | ".join(
                    sorted(
                        significance_values
                    )
                ),
            }
        )

    aggregate_df = pd.DataFrame(
        aggregate_rows
    )

    if aggregate_df.empty:
        raise RuntimeError(
            "No study-domain markers were produced."
        )

    raw_counts = (
        mapped_df.groupby(
            "normalized_domain",
            observed=False,
        )
        .size()
        .rename(
            "n_outcome_records"
        )
    )

    marker_counts = (
        aggregate_df.groupby(
            "normalized_domain",
            observed=False,
        )
        .size()
        .rename(
            "n_study_domain_markers"
        )
    )

    unique_study_counts = (
        mapped_df.groupby(
            "normalized_domain",
            observed=False,
        )[
            "study_key"
        ]
        .nunique()
        .rename(
            "n_unique_studies"
        )
    )

    domain_summary_df = pd.DataFrame(
        {
            "displayed_domain": (
                DOMAIN_ORDER
            )
        }
    )

    for output_column, source_series in (
        (
            "n_outcome_records",
            raw_counts,
        ),
        (
            "n_unique_studies",
            unique_study_counts,
        ),
        (
            "n_study_domain_markers",
            marker_counts,
        ),
    ):
        domain_summary_df[
            output_column
        ] = (
            domain_summary_df[
                "displayed_domain"
            ]
            .map(
                source_series
            )
            .fillna(
                0
            )
            .astype(
                int
            )
        )

    return (
        mapping_df,
        aggregate_df,
        unmapped_df,
        domain_summary_df,
    )


# =============================================================================
# Legend helpers
# =============================================================================

def set_legend_title_style(
    legend: mpl.legend.Legend,
) -> None:
    legend.get_title().set_fontweight(
        "bold"
    )
    legend.get_title().set_color(
        TEXT_COLOR
    )

    try:
        legend._legend_box.align = "left"
    except AttributeError:
        pass


# =============================================================================
# Plot
# =============================================================================

def plot_figure(
    aggregate_df: pd.DataFrame,
) -> None:
    plot_df = aggregate_df.copy()

    domain_y = {
        domain: float(index)
        for index, domain in enumerate(
            DOMAIN_ORDER
        )
    }

    plot_df["base_x"] = plot_df[
        "effect_direction"
    ].map(DIRECTION_X)

    plot_df["base_y"] = plot_df[
        "normalized_domain"
    ].map(domain_y)

    if plot_df["base_x"].isna().any():
        unknown_directions = sorted(
            plot_df.loc[
                plot_df["base_x"].isna(),
                "effect_direction",
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            "Unknown effect-direction categories: "
            f"{unknown_directions}"
        )

    if plot_df["base_y"].isna().any():
        unknown_domains = sorted(
            plot_df.loc[
                plot_df["base_y"].isna(),
                "normalized_domain",
            ]
            .astype(str)
            .unique()
            .tolist()
        )

        raise ValueError(
            "Unknown educational outcome domains: "
            f"{unknown_domains}"
        )

    plot_df["x"] = [
        base_x
        + deterministic_jitter(
            f"x|{study_key}|{domain}",
            0.27,
        )
        for base_x, study_key, domain in zip(
            plot_df["base_x"],
            plot_df["study_key"],
            plot_df["normalized_domain"],
        )
    ]

    plot_df["y"] = [
        base_y
        + deterministic_jitter(
            f"y|{study_key}|{domain}",
            0.28,
        )
        for base_y, study_key, domain in zip(
            plot_df["base_y"],
            plot_df["study_key"],
            plot_df["normalized_domain"],
        )
    ]

    figure = plt.figure(
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        ),
        facecolor="white",
    )

    axis = figure.add_axes(
        [
            PLOT_LEFT,
            PLOT_BOTTOM,
            PLOT_WIDTH,
            PLOT_HEIGHT,
        ]
    )

    # Alternating horizontal row bands.
    for row_index in range(
        len(DOMAIN_ORDER)
    ):
        if row_index % 2 == 0:
            axis.axhspan(
                row_index - 0.5,
                row_index + 0.5,
                color="#F7F9FA",
                zorder=0,
            )

    # Vertical reference lines for the four direction categories.
    for direction_index in range(
        len(DIRECTION_ORDER)
    ):
        axis.axvline(
            direction_index,
            color=GRID_COLOR,
            linewidth=0.8,
            zorder=0,
        )

    # Plot each design and evidence combination separately so marker shape and
    # fill can be controlled independently.
    for (
        design_category,
        marker,
    ) in DESIGN_MARKERS.items():
        for (
            evidence_category,
            fill_color,
        ) in EVIDENCE_COLORS.items():
            subset = plot_df.loc[
                (
                    plot_df["design_family"]
                    == design_category
                )
                & (
                    plot_df["evidence_class"]
                    == evidence_category
                )
            ]

            if subset.empty:
                continue

            for (
                significant_value,
                edge_color,
                edge_width,
            ) in (
                (
                    0,
                    NON_SIGNIFICANT_EDGE,
                    0.75,
                ),
                (
                    1,
                    "#1D252A",
                    1.55,
                ),
            ):
                current = subset.loc[
                    subset[
                        "contains_statistically_significant_result"
                    ]
                    == significant_value
                ]

                if current.empty:
                    continue

                sizes = [
                    SAMPLE_SIZE_AREAS[
                        value
                    ]
                    for value in current[
                        "sample_size_category"
                    ]
                ]

                axis.scatter(
                    current["x"],
                    current["y"],
                    s=sizes,
                    marker=marker,
                    facecolor=fill_color,
                    edgecolor=edge_color,
                    linewidth=edge_width,
                    alpha=0.88,
                    zorder=3,
                )

    axis.set_xticks(
        np.arange(
            len(DIRECTION_ORDER)
        )
    )

    axis.set_xticklabels(
        [
            "Favors generative\nsimulated patient",
            "Neutral\nor mixed",
            "Favors\ncomparator",
            "Descriptive /\nno comparison",
        ],
        fontsize=10.5,
        color=TEXT_COLOR,
    )

    axis.set_yticks(
        np.arange(
            len(DOMAIN_ORDER)
        )
    )

    axis.set_yticklabels(
        DOMAIN_ORDER,
        fontsize=10.2,
        color=TEXT_COLOR,
    )

    axis.set_xlim(
        -0.55,
        len(DIRECTION_ORDER) - 0.45,
    )

    axis.set_ylim(
        len(DOMAIN_ORDER) - 0.5,
        -0.5,
    )

    axis.set_xlabel(
        "Direction of evidence",
        labelpad=10,
    )

    axis.set_ylabel("")

    axis.tick_params(
        axis="both",
        length=0,
    )

    axis.spines["top"].set_visible(
        False
    )
    axis.spines["right"].set_visible(
        False
    )
    axis.spines["left"].set_visible(
        False
    )
    axis.spines["bottom"].set_color(
        "#AEB8BE"
    )

    # =========================================================================
    # Legend handles
    # =========================================================================

    design_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="none",
            markerfacecolor="#FFFFFF",
            markeredgecolor=TEXT_COLOR,
            markeredgewidth=0.9,
            markersize=7.5,
            label=label,
        )
        for label, marker in (
            DESIGN_MARKERS.items()
        )
    ]

    evidence_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=color,
            markeredgecolor=TEXT_COLOR,
            markeredgewidth=0.9,
            markersize=7.5,
            label=label,
        )
        for label, color in (
            EVIDENCE_COLORS.items()
        )
    ]

    significance_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#FFFFFF",
            markeredgecolor="#1D252A",
            markeredgewidth=1.55,
            markersize=7.5,
            label="Contains significant result",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#FFFFFF",
            markeredgecolor=NON_SIGNIFICANT_EDGE,
            markeredgewidth=0.75,
            markersize=7.5,
            label="No significant result reported",
        ),
    ]

    sample_handles = [
        axis.scatter(
            [],
            [],
            s=area,
            facecolor="#FFFFFF",
            edgecolor=TEXT_COLOR,
            linewidth=0.8,
            label=label,
        )
        for label, area in (
            SAMPLE_SIZE_AREAS.items()
        )
    ]

    # =========================================================================
    # Aligned four-block legend row
    # =========================================================================

    design_left = PLOT_LEFT

    evidence_left = (
        design_left
        + LEGEND_DESIGN_WIDTH
        + LEGEND_GAP
    )

    significance_left = (
        evidence_left
        + LEGEND_EVIDENCE_WIDTH
        + LEGEND_GAP
    )

    sample_left = (
        significance_left
        + LEGEND_SIGNIFICANCE_WIDTH
        + LEGEND_GAP
    )

    legend_positions = {
        "design": [
            design_left,
            LEGEND_BOTTOM,
            LEGEND_DESIGN_WIDTH,
            LEGEND_HEIGHT,
        ],
        "evidence": [
            evidence_left,
            LEGEND_BOTTOM,
            LEGEND_EVIDENCE_WIDTH,
            LEGEND_HEIGHT,
        ],
        "significance": [
            significance_left,
            LEGEND_BOTTOM,
            LEGEND_SIGNIFICANCE_WIDTH,
            LEGEND_HEIGHT,
        ],
        "sample": [
            sample_left,
            LEGEND_BOTTOM,
            LEGEND_SAMPLE_WIDTH,
            LEGEND_HEIGHT,
        ],
    }

    # Confirm that the legend row ends at the same horizontal coordinate as the
    # main plotting axis.
    legend_right = (
        sample_left
        + LEGEND_SAMPLE_WIDTH
    )

    plot_right = (
        PLOT_LEFT
        + PLOT_WIDTH
    )

    if not np.isclose(
        legend_right,
        plot_right,
    ):
        raise RuntimeError(
            "Legend row is not aligned with the "
            "right edge of the main plot."
        )

    legend_axes = {
        name: figure.add_axes(
            position
        )
        for name, position in (
            legend_positions.items()
        )
    }

    for legend_axis in (
        legend_axes.values()
    ):
        legend_axis.set_axis_off()

    legend_design = (
        legend_axes["design"].legend(
            handles=design_handles,
            title="Evaluation design",
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
            frameon=False,
            ncol=1,
            fontsize=8.7,
            title_fontsize=9.5,
            borderaxespad=0.0,
            labelspacing=0.38,
            handletextpad=0.45,
            columnspacing=0.45,
        )
    )

    legend_evidence = (
        legend_axes["evidence"].legend(
            handles=evidence_handles,
            title="Evidence source",
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
            frameon=False,
            ncol=1,
            fontsize=8.7,
            title_fontsize=9.5,
            borderaxespad=0.0,
            labelspacing=0.38,
            handletextpad=0.45,
            columnspacing=0.45,
        )
    )

    legend_significance = (
        legend_axes[
            "significance"
        ].legend(
            handles=significance_handles,
            title="Statistical testing",
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
            frameon=False,
            ncol=1,
            fontsize=8.7,
            title_fontsize=9.5,
            borderaxespad=0.0,
            labelspacing=0.38,
            handletextpad=0.45,
            columnspacing=0.45,
        )
    )

    legend_sample = (
        legend_axes["sample"].legend(
            handles=sample_handles,
            title="Reported learner sample size",
            loc="upper left",
            bbox_to_anchor=(0.0, 1.0),
            frameon=False,
            ncol=1,  # Arrange sample-size markers vertically
            fontsize=8.5,
            title_fontsize=9.5,
            borderaxespad=0.0,
            labelspacing=0.38,
            handletextpad=0.45,
            columnspacing=0.0,
            scatterpoints=1,
        )
    )

    for legend in (
        legend_design,
        legend_evidence,
        legend_significance,
        legend_sample,
    ):
        set_legend_title_style(
            legend
        )

    # =========================================================================
    # Save figure
    # =========================================================================

    png_path = (
        OUTPUT_DIR
        / "fig4_panel_c_harvest_educational_effects.png"
    )

    pdf_path = (
        OUTPUT_DIR
        / "fig4_panel_c_harvest_educational_effects.pdf"
    )

    figure.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )

    plt.close(figure)

    print(
        f"Saved PNG: {png_path}"
    )
    print(
        f"Saved PDF: {pdf_path}"
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    records = load_jsonl(
        RQ4_PATH
    )

    (
        mapping_df,
        aggregate_df,
        unmapped_df,
        domain_summary_df,
    ) = build_tables(
        records
    )

    mapping_audit_path = (
        OUTPUT_DIR
        / "fig4_panel_c_harvest_outcome_mapping_audit.csv"
    )

    study_domain_audit_path = (
        OUTPUT_DIR
        / "fig4_panel_c_harvest_study_domain_audit.csv"
    )

    merged_studies_audit_path = (
        OUTPUT_DIR
        / "fig4_panel_c_harvest_merged_studies_audit.csv"
    )

    domain_summary_path = (
        OUTPUT_DIR
        / "fig4_panel_c_harvest_domain_summary.csv"
    )

    unmapped_audit_path = (
        OUTPUT_DIR
        / "fig4_panel_c_harvest_unmapped_outcomes_audit.csv"
    )

    mapping_df.to_csv(
        mapping_audit_path,
        index=False,
        encoding="utf-8-sig",
    )

    aggregate_df.to_csv(
        study_domain_audit_path,
        index=False,
        encoding="utf-8-sig",
    )

    # This audit makes the requested merging visible. It includes any
    # study-domain marker formed from more than one raw detailed domain or more
    # than one evaluation unit.
    merged_df = aggregate_df.loc[
        (
            aggregate_df[
                "n_source_detailed_domains"
            ]
            > 1
        )
        | (
            aggregate_df[
                "n_evaluation_units_merged"
            ]
            > 1
        )
        | (
            aggregate_df[
                "n_outcome_records"
            ]
            > 1
        )
    ].copy()

    merged_df.to_csv(
        merged_studies_audit_path,
        index=False,
        encoding="utf-8-sig",
    )

    domain_summary_df.to_csv(
        domain_summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    unmapped_df.to_csv(
        unmapped_audit_path,
        index=False,
        encoding="utf-8-sig",
    )

    plot_figure(
        aggregate_df
    )

    print("=" * 96)
    print(
        "FIGURE 4C: FULL-CATEGORY, "
        "STUDY-AGGREGATED HARVEST PLOT"
    )
    print("=" * 96)
    print(
        f"Input: {RQ4_PATH}"
    )
    print(
        "All extracted outcome records: "
        f"{len(mapping_df)}"
    )
    print(
        "Mapped educational outcome records: "
        f"{int(mapping_df['normalized_domain'].isin(DOMAIN_ORDER).sum())}"
    )
    print(
        "Unmapped outcome records retained in audit: "
        f"{len(unmapped_df)}"
    )
    print(
        "Study-domain markers plotted: "
        f"{len(aggregate_df)}"
    )
    print(
        "Study-domain markers formed by merging "
        "multiple records, units, or source domains: "
        f"{len(merged_df)}"
    )
    print("-" * 96)

    for row in domain_summary_df.itertuples(
        index=False
    ):
        print(
            f"{row.displayed_domain}: "
            f"{row.n_outcome_records} outcome records; "
            f"{row.n_unique_studies} unique studies; "
            f"{row.n_study_domain_markers} plotted markers"
        )

    print("-" * 96)
    print(
        f"Outcome mapping audit: {mapping_audit_path}"
    )
    print(
        f"Study-domain audit: {study_domain_audit_path}"
    )
    print(
        f"Merged-studies audit: {merged_studies_audit_path}"
    )
    print(
        f"Domain summary: {domain_summary_path}"
    )
    print(
        f"Unmapped outcomes audit: {unmapped_audit_path}"
    )
    print(
        f"Output: {OUTPUT_DIR}"
    )
    print("=" * 96)


if __name__ == "__main__":
    main()