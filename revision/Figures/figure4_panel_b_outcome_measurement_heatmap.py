from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize



FULL_RESULTS_ROOT = Path(os.environ.get(
    "AIPATIENT_FULL_ROOT",
    "/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/AIPatientReview_Server/LabelResults/Full",
))

COMBINED_RUN_DIR = (
    FULL_RESULTS_ROOT
    / "combined_automatic_manual_extractions"
    / "latest"
)

SERVER_RQ4 = COMBINED_RUN_DIR / "jsonl/figure_filtered/combined_rq4.jsonl"
RQ4_PATH = SERVER_RQ4

SERVER_OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures_Revised_7Excluded"
    / "Figure4_Evaluation_Effectiveness"
)
OUTPUT_DIR = SERVER_OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600
INCLUDED_DECISIONS = {"include"}



DOMAIN_ORDER = [
    "Knowledge",
    "History taking / information gathering",
    "Communication",
    "Empathy / professionalism",
    "Clinical reasoning",
    "Diagnostic performance",
    "Management planning",
    "Counseling / patient education",
    "OSCE / assessment performance",
    "Confidence / self-efficacy",
    "Perceived learning",
    "Satisfaction / acceptability",
    "Engagement / adoption",
    "Usability",
    "System fidelity / response quality",
    "Safety / quality assurance",
    "Faculty workload",
    "Cost / scalability",
    "Retention / transfer",
    "Validity / reliability",
    "Other reported outcomes",
]

METHOD_ORDER = [
    "Objective test",
    "Human-rated performance",
    "AI-rated performance",
    "Self-report",
    "Behavioral trace / log",
    "Qualitative interview / analysis",
    "System / resource metric",
]

METHOD_DISPLAY = {
    "Objective test": "Objective\ntest",
    "Human-rated performance": "Human-rated\nperformance",
    "AI-rated performance": "AI-rated\nperformance",
    "Self-report": "Self-report",
    "Behavioral trace / log": "Behavioral\ntrace / log",
    "Qualitative interview / analysis": "Qualitative interview\n/ analysis",
    "System / resource metric": "System / resource\nmetric",
}



TEXT_COLOR = "#263238"
SECONDARY_TEXT_COLOR = "#5C6870"
CELL_BORDER_COLOR = "#FFFFFF"
OUTER_BORDER_COLOR = "#C8D1D6"

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "rq4_measurement_heatmap",
    [
        "#F7F9FA",
        "#E5EFF4",
        "#C9DFE8",
        "#96BDCF",
        "#5F98B3",
        "#2F6F8E",
        "#174C67",
    ],
)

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
        "axes.labelsize": 11.5,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    }
)



def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"RQ4 JSONL was not found: {path}")

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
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
                    f"Expected an object at {path}:{line_number}."
                )

            decision = str(
                (value.get("eligibility", {}) or {}).get("decision", "")
            ).strip().lower()

            if decision in INCLUDED_DECISIONS:
                records.append(value)

    if not records:
        raise RuntimeError("No included RQ4 records were available.")

    return records


def evaluation_unit_key(
    record: dict[str, Any],
    unit: dict[str, Any],
) -> str:
    return "|".join(
        [
            str(record.get("paper_id", "")).strip(),
            str(unit.get("study_id", "")).strip(),
            str(unit.get("system_id", "")).strip(),
            str(unit.get("evaluation_id", "")).strip(),
        ]
    )


def normalize_domain(outcome: dict[str, Any]) -> str:
    detailed = str(
        outcome.get("outcome_domain_detailed") or ""
    )
    broad = str(
        outcome.get("outcome_domain_broad") or ""
    )

    direct_mapping = {
        "knowledge": "Knowledge",
        "history_taking": "History taking / information gathering",
        "information_gathering": "History taking / information gathering",
        "communication": "Communication",
        "empathy_or_rapport": "Empathy / professionalism",
        "clinical_reasoning": "Clinical reasoning",
        "diagnostic_accuracy": "Diagnostic performance",
        "management_planning": "Management planning",
        "counseling_or_patient_education": (
            "Counseling / patient education"
        ),
        "osce_or_assessment_performance": (
            "OSCE / assessment performance"
        ),
        "self_efficacy_or_confidence": (
            "Confidence / self-efficacy"
        ),
        "perceived_learning": "Perceived learning",
        "satisfaction": "Satisfaction / acceptability",
        "acceptability": "Satisfaction / acceptability",
        "engagement": "Engagement / adoption",
        "adoption_or_completion": "Engagement / adoption",
        "usability": "Usability",
        "faculty_workload": "Faculty workload",
        "cost_efficiency": "Cost / scalability",
        "learner_access_or_scalability": "Cost / scalability",
        "time_efficiency": "Cost / scalability",
        "adverse_or_unsafe_outputs": "Safety / quality assurance",
        "psychological_safety_or_anxiety": (
            "Safety / quality assurance"
        ),
        "retention": "Retention / transfer",
        "transfer_to_new_cases": "Retention / transfer",
        "transfer_to_clinical_practice": "Retention / transfer",
        "inter_rater_agreement": "Validity / reliability",
        "validity_evidence": "Validity / reliability",
        "reliability": "Validity / reliability",
    }

    if detailed in direct_mapping:
        return direct_mapping[detailed]

    if detailed in {
        "conversation_quality",
        "response_accuracy",
        "response_completeness",
        "clinical_consistency",
        "response_relevance",
        "realism",
        "fidelity",
        "human_likeness",
        "system_uptime_or_technical_failures",
    }:
        return "System fidelity / response quality"

    if broad in {
        "system_response_quality",
        "fidelity_or_realism",
    }:
        return "System fidelity / response quality"

    if broad == "safety_or_quality_assurance":
        return "Safety / quality assurance"

    if broad == "efficiency_or_resources":
        return "Cost / scalability"

    if broad == "validity_or_reliability":
        return "Validity / reliability"

    return "Other reported outcomes"


def normalize_method(outcome: dict[str, Any]) -> str:
    method = str(outcome.get("measurement_method") or "")
    evaluator_types = {
        str(value)
        for value in outcome.get("evaluator_types", []) or []
    }

    if method == "objective_knowledge_test":
        return "Objective test"

    if method in {
        "faculty_or_expert_rating",
        "peer_rating",
        "standardized_patient_rating",
    }:
        return "Human-rated performance"

    if method == "automated_model_or_algorithmic_score":
        return "AI-rated performance"

    if method == "objective_performance_assessment":
        automated_evaluators = {
            "automated_system",
            "language_model_evaluator",
        }

        if (
            evaluator_types
            and evaluator_types.issubset(automated_evaluators)
        ):
            return "AI-rated performance"

        return "Human-rated performance"

    if method in {
        "validated_questionnaire",
        "study_specific_questionnaire",
        "learner_self_report",
    }:
        return "Self-report"

    if method == "interaction_log_or_usage_metric":
        return "Behavioral trace / log"

    if method in {
        "interview_or_focus_group",
        "content_analysis",
    }:
        return "Qualitative interview / analysis"

    if method in {
        "technical_system_metric",
        "time_or_cost_measurement",
    }:
        return "System / resource metric"

    if method == "other":
        if evaluator_types & {
            "automated_system",
            "language_model_evaluator",
        }:
            return "AI-rated performance"

        if evaluator_types & {
            "faculty_or_educator",
            "clinician_expert",
            "independent_blinded_rater",
            "independent_unblinded_rater",
            "human_standardized_patient",
            "peer_learner",
        }:
            return "Human-rated performance"

        if "learner_self" in evaluator_types:
            return "Self-report"

        return "System / resource metric"

    return "System / resource metric"


def build_tables(
    records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mapping_rows: list[dict[str, Any]] = []

    for record in records:
        for unit in record.get("study_units", []) or []:
            if not isinstance(unit, dict):
                continue

            unit_key = evaluation_unit_key(record, unit)

            for outcome in unit.get("outcome_records", []) or []:
                if not isinstance(outcome, dict):
                    continue

                mapping_rows.append(
                    {
                        "paper_id": str(record.get("paper_id", "")),
                        "study_id": str(unit.get("study_id", "")),
                        "system_id": str(unit.get("system_id", "")),
                        "evaluation_id": str(
                            unit.get("evaluation_id", "")
                        ),
                        "unit_key": unit_key,
                        "outcome_id": outcome.get("outcome_id"),
                        "outcome_name": outcome.get("outcome_name"),
                        "outcome_domain_broad_raw": outcome.get(
                            "outcome_domain_broad"
                        ),
                        "outcome_domain_detailed_raw": outcome.get(
                            "outcome_domain_detailed"
                        ),
                        "measurement_method_raw": outcome.get(
                            "measurement_method"
                        ),
                        "evaluator_types_raw": " | ".join(
                            str(value)
                            for value in (
                                outcome.get("evaluator_types", [])
                                or []
                            )
                        ),
                        "normalized_domain": normalize_domain(outcome),
                        "normalized_method": normalize_method(outcome),
                    }
                )

    mapping_df = pd.DataFrame(mapping_rows)

    if mapping_df.empty:
        raise RuntimeError("No RQ4 outcome records were available.")

    unit_cell_df = (
        mapping_df[
            [
                "paper_id",
                "study_id",
                "system_id",
                "evaluation_id",
                "unit_key",
                "normalized_domain",
                "normalized_method",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "normalized_domain",
                "normalized_method",
                "unit_key",
            ]
        )
    )

    count_df = (
        unit_cell_df.groupby(
            [
                "normalized_domain",
                "normalized_method",
            ],
            as_index=False,
        )
        .agg(
            evaluation_units=(
                "unit_key",
                "nunique",
            )
        )
    )

    complete_grid = pd.MultiIndex.from_product(
        [
            DOMAIN_ORDER,
            METHOD_ORDER,
        ],
        names=[
            "normalized_domain",
            "normalized_method",
        ],
    ).to_frame(index=False)

    count_df = (
        complete_grid.merge(
            count_df,
            on=[
                "normalized_domain",
                "normalized_method",
            ],
            how="left",
        )
    )

    count_df["evaluation_units"] = (
        count_df["evaluation_units"]
        .fillna(0)
        .astype(int)
    )

    return mapping_df, unit_cell_df, count_df



def text_color_for_value(
    value: float,
    norm: Normalize,
) -> str:
    red, green, blue, _ = HEATMAP_CMAP(norm(value))
    luminance = (
        0.2126 * red
        + 0.7152 * green
        + 0.0722 * blue
    )
    return "#FFFFFF" if luminance < 0.52 else TEXT_COLOR


def plot_figure(count_df: pd.DataFrame) -> None:
    matrix = (
        count_df.pivot(
            index="normalized_domain",
            columns="normalized_method",
            values="evaluation_units",
        )
        .reindex(
            index=DOMAIN_ORDER,
            columns=METHOD_ORDER,
            fill_value=0,
        )
    )

    values = matrix.to_numpy(dtype=float)
    vmax = max(1, int(values.max()))
    norm = Normalize(vmin=0, vmax=vmax)

    figure = plt.figure(
        figsize=(15.8, 11.2),
        facecolor="white",
    )

    grid = figure.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.0, 0.035],
        left=0.285,
        right=0.965,
        top=0.885,
        bottom=0.075,
        wspace=0.04,
    )

    axis = figure.add_subplot(grid[0, 0])
    colorbar_axis = figure.add_subplot(grid[0, 1])

    image = axis.imshow(
        values,
        cmap=HEATMAP_CMAP,
        norm=norm,
        aspect="auto",
        interpolation="none",
    )

    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = int(values[row_index, column_index])

            if value == 0:
                continue

            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                fontsize=9.2,
                fontweight="semibold",
                color=text_color_for_value(value, norm),
            )

    axis.set_xticks(
        np.arange(len(METHOD_ORDER))
    )
    axis.set_xticklabels(
        [
            METHOD_DISPLAY[value]
            for value in METHOD_ORDER
        ],
        fontsize=10.0,
        color=TEXT_COLOR,
        linespacing=1.1,
    )
    axis.xaxis.tick_top()
    axis.tick_params(
        axis="x",
        length=0,
        pad=11,
    )

    axis.set_yticks(
        np.arange(len(DOMAIN_ORDER))
    )
    axis.set_yticklabels(
        DOMAIN_ORDER,
        fontsize=10.0,
        color=TEXT_COLOR,
    )
    axis.tick_params(
        axis="y",
        length=0,
        pad=9,
    )

    axis.set_xticks(
        np.arange(-0.5, len(METHOD_ORDER), 1.0),
        minor=True,
    )
    axis.set_yticks(
        np.arange(-0.5, len(DOMAIN_ORDER), 1.0),
        minor=True,
    )
    axis.grid(
        which="minor",
        color=CELL_BORDER_COLOR,
        linewidth=1.5,
    )
    axis.tick_params(
        which="minor",
        bottom=False,
        left=False,
        top=False,
        right=False,
    )

    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color(OUTER_BORDER_COLOR)
        spine.set_linewidth(0.7)

    axis.set_title(
        "Outcome domains and measurement methods",
        loc="left",
        pad=46,
        fontsize=14.5,
        color=TEXT_COLOR,
    )

    colorbar = figure.colorbar(
        image,
        cax=colorbar_axis,
        orientation="vertical",
    )
    colorbar.set_label(
        "Evaluation units",
        fontsize=10.2,
        color=SECONDARY_TEXT_COLOR,
        labelpad=8,
    )
    colorbar.ax.tick_params(
        labelsize=9.0,
        colors=SECONDARY_TEXT_COLOR,
        length=2.5,
    )
    colorbar.outline.set_visible(False)

    figure.savefig(
        OUTPUT_DIR
        / "fig4_panel_b_outcome_measurement_heatmap.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    figure.savefig(
        OUTPUT_DIR
        / "fig4_panel_b_outcome_measurement_heatmap.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
    )

    plt.close(figure)



def main() -> None:
    records = load_jsonl(RQ4_PATH)
    mapping_df, unit_cell_df, count_df = build_tables(records)

    mapping_df.to_csv(
        OUTPUT_DIR / "fig4_panel_b_outcome_mapping_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    unit_cell_df.to_csv(
        OUTPUT_DIR / "fig4_panel_b_unit_cell_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    count_df.to_csv(
        OUTPUT_DIR / "fig4_panel_b_outcome_measurement_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_figure(count_df)

    print("=" * 88)
    print("FIGURE 4B: OUTCOME DOMAIN BY MEASUREMENT METHOD")
    print("=" * 88)
    print(f"Input: {RQ4_PATH}")
    print(f"Outcome records mapped: {len(mapping_df)}")
    print(
        "Unique evaluation-unit/domain/method cells: "
        f"{len(unit_cell_df)}"
    )
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    from prepare_figure_inputs import ensure_prepared
    ensure_prepared()
    main()
