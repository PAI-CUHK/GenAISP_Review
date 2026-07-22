#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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
LOCAL_OUTPUT_DIR = Path("/mnt/data/Figure4_Separate_Panels/preview_outputs")
OUTPUT_DIR = (
    SERVER_OUTPUT_DIR
    if COMBINED_RUN_DIR.exists()
    else LOCAL_OUTPUT_DIR
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 600
INCLUDED_DECISIONS = {"include"}


# =============================================================================
# Categories
# =============================================================================

DESIGN_ORDER = [
    "Development / technical testing",
    "Feasibility / usability",
    "Post-session descriptive",
    "Qualitative evaluation",
    "Single-group pre/post or repeated",
    "Nonrandomized comparison",
    "Randomized comparison",
    "Validation / reliability",
]

ADVANCED_ORDER = [
    "Delayed retention",
    "Transfer to new cases",
    "Transfer to clinical practice",
    "External / multisite validation",
]

ALL_ROWS = DESIGN_ORDER + [""] + ADVANCED_ORDER

DESIGN_RANK = {
    category: index
    for index, category in enumerate(DESIGN_ORDER)
}


# =============================================================================
# Visual style
# =============================================================================

TEXT_COLOR = "#263238"
SECONDARY_TEXT_COLOR = "#5C6870"
GRID_COLOR = "#D9E0E5"
DESIGN_COLOR = "#4E829A"
ADVANCED_COLOR = "#A6C5D3"
MISSING_COLOR = "#9AA5AC"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 10.5,
        "axes.titlesize": 14.0,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.2,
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
# Data helpers
# =============================================================================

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


def study_key(
    record: dict[str, Any],
    unit: dict[str, Any],
) -> str:
    return "|".join(
        [
            str(record.get("paper_id", "")).strip(),
            str(unit.get("study_id", "")).strip(),
        ]
    )


def participant_count(unit: dict[str, Any]) -> tuple[int | None, str]:
    flow = unit.get("participant_flow", {}) or {}

    for field in (
        "participants_analyzed_unique",
        "participants_completed_unique",
        "participants_enrolled_unique",
    ):
        value = flow.get(field)

        if isinstance(value, int) and value >= 0:
            return value, field

    return None, "not_reported"


def classify_design(unit: dict[str, Any]) -> str:
    design = unit.get("evaluation_design", {}) or {}
    summary = unit.get("educational_effectiveness_summary", {}) or {}

    overall = str(design.get("overall_design_broad") or "")
    primary = str(design.get("primary_quantitative_design") or "")
    maturity = str(summary.get("evidence_maturity") or "")
    randomized = str(design.get("allocation_randomized") or "")

    if (
        overall
        in {
            "cluster_randomized",
            "randomized_parallel_controlled",
            "randomized_crossover",
        }
        or primary
        in {
            "cluster_randomized",
            "randomized_parallel_controlled",
            "randomized_crossover",
        }
        or randomized == "yes"
    ):
        return "Randomized comparison"

    if (
        overall == "nonrandomized_comparative"
        or primary == "nonrandomized_comparative"
    ):
        return "Nonrandomized comparison"

    if (
        overall == "diagnostic_or_assessment_validation"
        or primary == "diagnostic_or_assessment_validation"
        or maturity == "external_or_multisite_validation"
    ):
        return "Validation / reliability"

    if (
        overall
        in {
            "single_group_pre_post",
            "single_group_repeated_measures",
        }
        or primary
        in {
            "single_group_pre_post",
            "single_group_repeated_measures",
        }
    ):
        return "Single-group pre/post or repeated"

    if (
        overall == "feasibility_or_usability"
        or maturity == "feasibility_usability_or_acceptability"
    ):
        return "Feasibility / usability"

    if (
        overall == "qualitative_evaluation"
        or (
            primary == "none"
            and str(design.get("qualitative_component_present") or "") == "yes"
        )
    ):
        return "Qualitative evaluation"

    if (
        overall == "post_intervention_descriptive"
        or primary
        in {
            "single_group_post_only",
            "cross_sectional_descriptive",
        }
    ):
        return "Post-session descriptive"

    return "Development / technical testing"


def has_delayed_retention(unit: dict[str, Any]) -> bool:
    summary = unit.get("educational_effectiveness_summary", {}) or {}
    outcomes = unit.get("outcome_records", []) or []

    return (
        summary.get("retention_evaluated") == "yes"
        or any(
            outcome.get("outcome_timing")
            in {
                "delayed_follow_up",
                "multiple_follow_ups",
            }
            or outcome.get("outcome_domain_detailed") == "retention"
            for outcome in outcomes
            if isinstance(outcome, dict)
        )
    )


def has_new_case_transfer(unit: dict[str, Any]) -> bool:
    summary = unit.get("educational_effectiveness_summary", {}) or {}
    outcomes = unit.get("outcome_records", []) or []

    return (
        summary.get("transfer_to_new_cases_evaluated") == "yes"
        or any(
            outcome.get("outcome_domain_detailed")
            == "transfer_to_new_cases"
            for outcome in outcomes
            if isinstance(outcome, dict)
        )
    )


def has_clinical_transfer(unit: dict[str, Any]) -> bool:
    summary = unit.get("educational_effectiveness_summary", {}) or {}
    outcomes = unit.get("outcome_records", []) or []

    return (
        summary.get("transfer_to_clinical_practice_evaluated") == "yes"
        or any(
            outcome.get("outcome_domain_detailed")
            == "transfer_to_clinical_practice"
            for outcome in outcomes
            if isinstance(outcome, dict)
        )
    )


def has_external_validation(unit: dict[str, Any]) -> bool:
    summary = unit.get("educational_effectiveness_summary", {}) or {}
    return (
        summary.get("evidence_maturity")
        == "external_or_multisite_validation"
    )


ADVANCED_FUNCTIONS: dict[str, Callable[[dict[str, Any]], bool]] = {
    "Delayed retention": has_delayed_retention,
    "Transfer to new cases": has_new_case_transfer,
    "Transfer to clinical practice": has_clinical_transfer,
    "External / multisite validation": has_external_validation,
}


def build_study_table(
    records: list[dict[str, Any]],
) -> pd.DataFrame:
    grouped_units: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = (
        defaultdict(list)
    )

    for record in records:
        for unit in record.get("study_units", []) or []:
            if isinstance(unit, dict):
                grouped_units[study_key(record, unit)].append(
                    (record, unit)
                )

    rows: list[dict[str, Any]] = []

    for current_study_key, group in sorted(grouped_units.items()):
        record = group[0][0]
        group_units = [unit for _, unit in group]

        design_categories = [
            classify_design(unit)
            for unit in group_units
        ]

        design_category = max(
            design_categories,
            key=lambda value: DESIGN_RANK[value],
        )

        participant_candidates = [
            participant_count(unit)
            for unit in group_units
        ]

        reported_candidates = [
            (value, source)
            for value, source in participant_candidates
            if value is not None
        ]

        if reported_candidates:
            learner_count, count_source = max(
                reported_candidates,
                key=lambda item: item[0],
            )
        else:
            learner_count = None
            count_source = "not_reported"

        row: dict[str, Any] = {
            "study_key": current_study_key,
            "paper_id": str(record.get("paper_id", "")),
            "study_id": str(group_units[0].get("study_id", "")),
            "n_evaluation_units": len(group_units),
            "design_category": design_category,
            "learner_count": learner_count,
            "learner_count_source": count_source,
            "rq4_overall_design_values": " | ".join(
                sorted(
                    {
                        str(
                            (
                                unit.get("evaluation_design", {})
                                or {}
                            ).get("overall_design_broad", "")
                        )
                        for unit in group_units
                    }
                )
            ),
            "rq4_primary_design_values": " | ".join(
                sorted(
                    {
                        str(
                            (
                                unit.get("evaluation_design", {})
                                or {}
                            ).get("primary_quantitative_design", "")
                        )
                        for unit in group_units
                    }
                )
            ),
            "rq4_evidence_maturity_values": " | ".join(
                sorted(
                    {
                        str(
                            (
                                unit.get(
                                    "educational_effectiveness_summary",
                                    {},
                                )
                                or {}
                            ).get("evidence_maturity", "")
                        )
                        for unit in group_units
                    }
                )
            ),
        }

        for attribute, function in ADVANCED_FUNCTIONS.items():
            row[attribute] = int(
                any(function(unit) for unit in group_units)
            )

        rows.append(row)

    study_df = pd.DataFrame(rows)

    if study_df.empty:
        raise RuntimeError("No included RQ4 studies were available.")

    return study_df


def build_summary(study_df: pd.DataFrame) -> pd.DataFrame:
    summary_rows: list[dict[str, Any]] = []

    for category in DESIGN_ORDER:
        subset = study_df.loc[
            study_df["design_category"] == category
        ]

        reported = subset.loc[
            subset["learner_count"].notna()
        ].copy()

        learner_values = (
            reported["learner_count"]
            .astype(float)
            .to_numpy()
        )

        summary_rows.append(
            {
                "section": "mutually_exclusive_design",
                "category": category,
                "study_count": int(len(subset)),
                "learner_mean_reported": float(
                    np.mean(learner_values)
                ) if len(learner_values) else np.nan,
                "learner_median_reported": float(
                    np.median(learner_values)
                ) if len(learner_values) else np.nan,
                "studies_with_learner_count": int(len(reported)),
                "studies_without_learner_count": int(
                    len(subset) - len(reported)
                ),
            }
        )

    for category in ADVANCED_ORDER:
        subset = study_df.loc[
            study_df[category] == 1
        ]

        reported = subset.loc[
            subset["learner_count"].notna()
        ].copy()

        learner_values = (
            reported["learner_count"]
            .astype(float)
            .to_numpy()
        )

        summary_rows.append(
            {
                "section": "nonexclusive_evidence_depth",
                "category": category,
                "study_count": int(len(subset)),
                "learner_mean_reported": float(
                    np.mean(learner_values)
                ) if len(learner_values) else np.nan,
                "learner_median_reported": float(
                    np.median(learner_values)
                ) if len(learner_values) else np.nan,
                "studies_with_learner_count": int(len(reported)),
                "studies_without_learner_count": int(
                    len(subset) - len(reported)
                ),
            }
        )

    return pd.DataFrame(summary_rows)

# =============================================================================
# Plot
# =============================================================================

def clean_axis(axis: plt.Axes) -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_visible(False)
    axis.spines["bottom"].set_color("#AEB8BE")
    axis.tick_params(axis="y", length=0)
    axis.tick_params(axis="x", colors=SECONDARY_TEXT_COLOR)
    axis.grid(
        axis="x",
        color=GRID_COLOR,
        linewidth=0.7,
        alpha=0.85,
        zorder=0,
    )
    axis.set_axisbelow(True)


def plot_figure(
    summary: pd.DataFrame,
    study_df: pd.DataFrame,
) -> None:
    """Plot study counts and study-level learner-count distributions."""

    indexed = summary.set_index("category")

    study_values: list[float] = []
    colors: list[str] = []
    learner_distributions: dict[str, np.ndarray] = {}

    # Build one learner-count distribution for every mutually exclusive design.
    for row_name in DESIGN_ORDER:
        values = (
            study_df.loc[
                study_df["design_category"] == row_name,
                "learner_count",
            ]
            .dropna()
            .astype(float)
            .to_numpy()
        )
        learner_distributions[row_name] = values

    # Advanced evidence attributes are non-exclusive. A study may therefore
    # contribute to more than one advanced-evidence row.
    for row_name in ADVANCED_ORDER:
        values = (
            study_df.loc[
                study_df[row_name] == 1,
                "learner_count",
            ]
            .dropna()
            .astype(float)
            .to_numpy()
        )
        learner_distributions[row_name] = values

    for row_name in ALL_ROWS:
        if row_name == "":
            study_values.append(np.nan)
            colors.append("white")
            continue

        study_values.append(
            float(indexed.loc[row_name, "study_count"])
        )
        colors.append(
            DESIGN_COLOR
            if row_name in DESIGN_ORDER
            else ADVANCED_COLOR
        )

    y = np.arange(len(ALL_ROWS), dtype=float)

    figure = plt.figure(
        figsize=(16.4, 8.3),
        facecolor="white",
    )

    grid = figure.add_gridspec(
        nrows=1,
        ncols=2,
        width_ratios=[1.00, 1.55],
        left=0.295,
        right=0.985,
        top=0.855,
        bottom=0.115,
        wspace=0.13,
    )

    ax_studies = figure.add_subplot(grid[0, 0])
    ax_learners = figure.add_subplot(
        grid[0, 1],
        sharey=ax_studies,
    )

    valid_mask = np.array(
        [row_name != "" for row_name in ALL_ROWS],
        dtype=bool,
    )

    # ------------------------------------------------------------------
    # Left panel: number of studies
    # ------------------------------------------------------------------
    ax_studies.barh(
        y[valid_mask],
        np.asarray(study_values, dtype=float)[valid_mask],
        height=0.58,
        color=np.asarray(colors, dtype=object)[valid_mask],
        edgecolor="none",
        zorder=3,
    )

    study_max = max(
        1.0,
        np.nanmax(np.asarray(study_values, dtype=float)),
    )

    for position, row_name, value in zip(
        y,
        ALL_ROWS,
        study_values,
    ):
        if row_name == "":
            continue

        ax_studies.text(
            value + study_max * 0.025,
            position,
            f"{int(value)}",
            ha="left",
            va="center",
            fontsize=9.8,
            fontweight="semibold",
            color=TEXT_COLOR,
            zorder=5,
        )

    # ------------------------------------------------------------------
    # Right panel: study-level dots and boxplots with median labels
    # ------------------------------------------------------------------
    all_reported_values = np.concatenate(
        [
            values
            for values in learner_distributions.values()
            if len(values) > 0
        ]
    ) if any(
        len(values) > 0
        for values in learner_distributions.values()
    ) else np.array([1.0])

    learner_max = max(
        1.0,
        float(np.max(all_reported_values)),
    )

    rng = np.random.default_rng(42)

    for position, row_name in zip(y, ALL_ROWS):
        if row_name == "":
            continue

        values = learner_distributions.get(
            row_name,
            np.array([], dtype=float),
        )

        if len(values) == 0:
            ax_learners.text(
                learner_max * 0.015,
                position,
                "NR",
                ha="left",
                va="center",
                fontsize=9.6,
                fontweight="semibold",
                color=MISSING_COLOR,
                zorder=6,
            )
            continue

        row_color = (
            DESIGN_COLOR
            if row_name in DESIGN_ORDER
            else ADVANCED_COLOR
        )

        # Draw the boxplot first and keep it visually subordinate to the dots.
        boxplot = ax_learners.boxplot(
            [values],
            positions=[position],
            vert=False,
            widths=0.34,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            boxprops={
                "facecolor": (1.0, 1.0, 1.0, 0.08),
                "edgecolor": (0.15, 0.20, 0.22, 0.62),
                "linewidth": 0.9,
            },
            whiskerprops={
                "color": (0.15, 0.20, 0.22, 0.55),
                "linewidth": 0.8,
            },
            capprops={
                "color": (0.15, 0.20, 0.22, 0.55),
                "linewidth": 0.8,
            },
            medianprops={
                "color": (0.15, 0.20, 0.22, 0.82),
                "linewidth": 1.25,
            },
        )

        for artist_name in (
            "boxes",
            "whiskers",
            "caps",
            "medians",
        ):
            for artist in boxplot[artist_name]:
                artist.set_zorder(2)

        # One low-opacity point per study. Jitter prevents complete overlap.
        jitter = rng.uniform(
            low=-0.12,
            high=0.12,
            size=len(values),
        )

        ax_learners.scatter(
            values,
            np.full(len(values), position) + jitter,
            s=38,
            color=row_color,
            alpha=0.32,
            edgecolors="none",
            zorder=4,
        )

        # Label the median to the right of the upper whisker rather than on
        # the box itself.
        median_value = float(np.median(values))
        right_whisker_end = max(
            float(np.max(whisker.get_xdata()))
            for whisker in boxplot["whiskers"]
        )

        ax_learners.text(
            right_whisker_end + learner_max * 0.014,
            position,
            f"",
            ha="left",
            va="center",
            fontsize=9.2,
            fontweight="semibold",
            color=TEXT_COLOR,
            zorder=6,
        )

    display_labels = list(ALL_ROWS)

    ax_studies.set_yticks(y)
    ax_studies.set_yticklabels(
        display_labels,
        fontsize=10.4,
        color=TEXT_COLOR,
    )

    ax_studies.set_ylim(
        len(ALL_ROWS) - 0.5,
        -0.5,
    )

    ax_studies.set_xlim(
        0,
        study_max * 1.18,
    )

    ax_learners.set_xlim(
        0,
        learner_max * 1.16,
    )

    ax_studies.set_xlabel(
        "Number of evaluation units",
        labelpad=9,
    )

    ax_learners.set_xlabel(
        "Reported learners per evaluation unit",
        labelpad=9,
    )

    ax_studies.set_title(
        "Evaluation Units",
        loc="left",
        pad=12,
    )

    ax_learners.set_title(
        "Learner sample size",
        loc="left",
        pad=12,
    )

    separator_y = len(DESIGN_ORDER) - 0.5

    for axis in (ax_studies, ax_learners):
        axis.axhline(
            separator_y,
            color="#AEB8BE",
            linewidth=1.0,
            linestyle=(0, (3, 3)),
            zorder=1,
        )
        clean_axis(axis)

    ax_learners.tick_params(
        axis="y",
        left=False,
        labelleft=False,
    )

    figure.text(
        0.295,
        0.972,
        "",
        ha="left",
        va="top",
        fontsize=15.0,
        fontweight="bold",
        color=TEXT_COLOR,
    )

    figure.text(
        0.295,
        0.354,
        "Non-exclusive advanced evidence attributes",
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="semibold",
        color=SECONDARY_TEXT_COLOR,
    )


    figure.savefig(
        OUTPUT_DIR
        / "fig4_panel_a_evaluation_design_evidence_profile.png",
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.05,
    )

    figure.savefig(
        OUTPUT_DIR
        / "fig4_panel_a_evaluation_design_evidence_profile.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
    )

    plt.close(figure)

# =============================================================================
# Main
# =============================================================================

def main() -> None:
    records = load_jsonl(RQ4_PATH)
    study_df = build_study_table(records)
    summary = build_summary(study_df)

    study_df.to_csv(
        OUTPUT_DIR / "fig4_panel_a_study_level_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        OUTPUT_DIR / "fig4_panel_a_design_evidence_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_figure(
        summary,
        study_df,
    )

    print("=" * 88)
    print("FIGURE 4A: EVALUATION DESIGN AND EVIDENCE DEPTH")
    print("=" * 88)
    print(f"Input: {RQ4_PATH}")
    print(f"Included papers: {len(records)}")
    print(f"Unique studies: {study_df['study_key'].nunique()}")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    main()
