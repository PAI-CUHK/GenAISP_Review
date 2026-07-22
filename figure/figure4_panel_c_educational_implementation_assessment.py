#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize


# =============================================================================
# Paths
# =============================================================================

FULL_RESULTS_ROOT = Path(
    "/media/disk1/huiziyu/AIPatientReview/AIPatientReview_Server/"
    "LabelResults/Full"
)

COMBINED_RUN_DIR = (
    FULL_RESULTS_ROOT
    / "combined_automatic_manual_extractions"
    / "latest"
)

SERVER_RQ1_RQ3 = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "combined_rq1_rq3.jsonl"
)

SERVER_RQ2 = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "combined_rq2.jsonl"
)

LOCAL_RQ1_RQ3 = Path(
    "/mnt/data/combined_rq1_rq3.jsonl"
)

LOCAL_RQ2 = Path(
    "/mnt/data/combined_rq2(1).jsonl"
)

RQ1_RQ3_PATH = (
    SERVER_RQ1_RQ3
    if SERVER_RQ1_RQ3.exists()
    else LOCAL_RQ1_RQ3
)

RQ2_PATH = (
    SERVER_RQ2
    if SERVER_RQ2.exists()
    else LOCAL_RQ2
)

SERVER_OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures"
    / "Figure3_Educational_Applications"
)

LOCAL_OUTPUT_DIR = Path(
    "/mnt/data/Figure3_Separate_Panels/preview_outputs"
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


# =============================================================================
# Figure settings
# =============================================================================

DPI = 600

CATEGORY_ORDER = [
    "Training only",
    "Training plus formative assessment",
    "Summative assessment",
    "Research-outcome assessment only",
]

CATEGORY_DISPLAY_LABELS = {
    "Training only": "Training only",
    "Training plus formative assessment": (
        "Training with formative\nassessment"
    ),
    "Summative assessment": "Summative assessment",
    "Research-outcome assessment only": (
        "Research-outcome\nassessment only"
    ),
}

INDICATOR_ORDER = [
    "Automated feedback",
    "Faculty feedback",
    "Peer feedback",
    "Debriefing",
    "Repeated practice",
    "Curriculum integration",
]

INDICATOR_DISPLAY_LABELS = {
    "Automated feedback": "Automated\nfeedback",
    "Faculty feedback": "Faculty\nfeedback",
    "Peer feedback": "Peer\nfeedback",
    "Debriefing": "Structured\ndebriefing",
    "Repeated practice": "Repeated\npractice",
    "Curriculum integration": "Curriculum\nintegration",
}


# =============================================================================
# Explicit panel positions
# =============================================================================
#
# Each position follows:
#
#     [left, bottom, width, height]
#
# Increase BAR_PANEL_LEFT to move the bar panel farther right.
# For example:
#
#     BAR_PANEL_LEFT = 0.115
#
# Keep BAR_PANEL_LEFT + BAR_PANEL_WIDTH smaller than LABEL_PANEL_LEFT.
# =============================================================================

BAR_PANEL_LEFT = 0.150
BAR_PANEL_BOTTOM = 0.165
BAR_PANEL_WIDTH = 0.205
BAR_PANEL_HEIGHT = 0.695

LABEL_PANEL_LEFT = 0.325
LABEL_PANEL_BOTTOM = BAR_PANEL_BOTTOM
LABEL_PANEL_WIDTH = 0.145
LABEL_PANEL_HEIGHT = BAR_PANEL_HEIGHT

HEATMAP_PANEL_LEFT = 0.490
HEATMAP_PANEL_BOTTOM = BAR_PANEL_BOTTOM
HEATMAP_PANEL_WIDTH = 0.415
HEATMAP_PANEL_HEIGHT = BAR_PANEL_HEIGHT

COLORBAR_PANEL_LEFT = 0.920
COLORBAR_PANEL_BOTTOM = BAR_PANEL_BOTTOM
COLORBAR_PANEL_WIDTH = 0.013
COLORBAR_PANEL_HEIGHT = BAR_PANEL_HEIGHT


# =============================================================================
# Classification rules
# =============================================================================

FORMATIVE_FUNCTIONS = {
    "training_and_formative_assessment",
    "formative_assessment",
}

SUMMATIVE_FUNCTIONS = {
    "training_and_summative_assessment",
    "summative_assessment",
    "formative_and_summative_assessment",
}

NO_EDUCATIONAL_ASSESSMENT_FUNCTIONS = {
    "training_only",
    "not_reported",
    "unclear",
    "none",
    "",
}

AUTOMATED_FEEDBACK_MECHANISMS = {
    "same_llm_as_patient",
    "separate_llm",
    "rule_or_rubric_based",
    "hybrid",
}

CURRICULUM_LINKED_VALUES = {
    "simulation_or_skills_session",
    "formative_assessment",
    "assessment_preparation",
    "optional_supplementary_practice",
    "required_course_activity",
    "clinical_placement_support",
    "summative_assessment",
    "routine_curriculum_unspecified",
    "continuing_professional_development",
    "faculty_development",
    "other",
}

REPEATED_POSITIVE_PATTERNS = [
    r"\brepeat",
    r"\brepeated",
    r"\bmultiple sessions",
    r"\bmultiple times",
    r"\bseveral sessions",
    r"\bweekly",
    r"\bdaily",
    r"\bongoing",
    r"\blongitudinal",
    r"\bunlimited",
    r"\bas often as",
    r"\bmultiple cases",
    r"\bseries of sessions",
    r"\bself[- ]directed practice",
    r"\biterative practice",
    r"\bpractice opportunities",
]

REPEATED_NEGATIVE_PATTERNS = [
    r"\bnot reported",
    r"\bnumber of repetitions.*not",
    r"\bsingle session",
    r"\bone[- ]time",
    r"\bonce only",
    r"\bone session only",
]

DEBRIEF_POSITIVE_PATTERNS = [
    r"\bdebrief",
    r"\bdebriefing",
    r"\bpost[- ]session discussion",
    r"\bfacilitated reflection",
    r"\breflection session",
    r"\breflective discussion",
]

DEBRIEF_NEGATIVE_PATTERNS = [
    r"\bno structured debrief",
    r"\bno debrief",
    r"\bdebriefing.*not reported",
    r"\bnot report.*debrief",
    r"\bdebrief.*absent",
]


# =============================================================================
# Colors
# =============================================================================

TEXT_COLOR = "#263238"
SECONDARY_TEXT_COLOR = "#5C6870"

BAR_COLOR = "#416F87"
BAR_INSIDE_TEXT_COLOR = "#FFFFFF"

AXIS_COLOR = "#AEB8BE"
GRID_COLOR = "#D9E0E4"

CELL_BORDER_COLOR = "#FFFFFF"
OUTER_BORDER_COLOR = "#C8D1D6"
BACKGROUND_COLOR = "#FFFFFF"

HEATMAP_COLORS = [
    "#F7F9FA",
    "#E7F0F4",
    "#C9DFE8",
    "#9AC1D2",
    "#639DB8",
    "#347590",
    "#174F68",
]

HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "implementation_prevalence",
    HEATMAP_COLORS,
)


# =============================================================================
# Matplotlib configuration
# =============================================================================

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9.5,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": BACKGROUND_COLOR,
        "figure.facecolor": BACKGROUND_COLOR,
        "axes.facecolor": BACKGROUND_COLOR,
    }
)


# =============================================================================
# Data loading helpers
# =============================================================================

def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    """Load dictionary records from a JSONL file."""

    if not path.exists():
        raise FileNotFoundError(
            f"JSONL file was not found: {path}"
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

            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc

            if (
                isinstance(value, dict)
                and isinstance(value.get("payload"), dict)
            ):
                value = value["payload"]

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object at "
                    f"{path}:{line_number}, found "
                    f"{type(value).__name__}."
                )

            records.append(value)

    if not records:
        raise RuntimeError(
            f"No records were loaded from: {path}"
        )

    return records


def ensure_list(
    value: Any,
) -> list[Any]:
    """Convert a scalar or missing value to a list."""

    if value is None:
        return []

    if isinstance(value, list):
        return value

    return [value]


def normalize_string(
    value: Any,
) -> str:
    """Normalize a categorical value."""

    return str(
        value or ""
    ).strip().lower()


def normalize_string_set(
    value: Any,
) -> set[str]:
    """Normalize a scalar or list value to a set."""

    return {
        normalize_string(item)
        for item in ensure_list(value)
        if normalize_string(item)
    }


def unit_key(
    record: dict[str, Any],
    unit: dict[str, Any],
) -> tuple[str, str, str, str]:
    """Return the composite identifier for an evaluation unit."""

    return (
        str(record.get("paper_id", "")).strip(),
        str(unit.get("study_id", "")).strip(),
        str(unit.get("system_id", "")).strip(),
        str(unit.get("evaluation_id", "")).strip(),
    )


def unit_lookup(
    records: list[dict[str, Any]],
) -> dict[
    tuple[str, str, str, str],
    dict[str, Any],
]:
    """Build a lookup for evaluation units."""

    output: dict[
        tuple[str, str, str, str],
        dict[str, Any],
    ] = {}

    for record in records:
        study_units = (
            record.get(
                "study_units",
                [],
            )
            or []
        )

        for unit in study_units:
            if not isinstance(unit, dict):
                continue

            output[
                unit_key(
                    record,
                    unit,
                )
            ] = unit

    return output


# =============================================================================
# Classification functions
# =============================================================================

def assessment_category(
    rq3: dict[str, Any],
) -> str:
    """Assign a mutually exclusive educational-function category."""

    function = normalize_string(
        rq3.get(
            "educational_assessment_function"
        )
    )

    research = (
        normalize_string(
            rq3.get(
                "research_outcome_assessment_present"
            )
        )
        == "yes"
    )

    if function in SUMMATIVE_FUNCTIONS:
        return "Summative assessment"

    if function in FORMATIVE_FUNCTIONS:
        return "Training plus formative assessment"

    if function in NO_EDUCATIONAL_ASSESSMENT_FUNCTIONS:
        if research:
            return "Research-outcome assessment only"

        return "Training only"

    if research:
        return "Research-outcome assessment only"

    return "Training only"


def positive_text_signal(
    text: Any,
    positive_patterns: list[str],
    negative_patterns: list[str],
) -> bool:
    """Identify a positive free-text signal."""

    value = normalize_string(text)

    if not value:
        return False

    if any(
        re.search(
            pattern,
            value,
        )
        for pattern in negative_patterns
    ):
        return False

    return any(
        re.search(
            pattern,
            value,
        )
        for pattern in positive_patterns
    )


def implementation_indicators(
    rq2_unit: dict[str, Any],
) -> dict[str, bool]:
    """Derive implementation indicators from an RQ2 unit."""

    feedback = (
        rq2_unit.get(
            "feedback_and_assessment_subsystem",
            {},
        )
        or {}
    )

    implementation = (
        rq2_unit.get(
            "educational_implementation",
            {},
        )
        or {}
    )

    mechanism = normalize_string(
        feedback.get(
            "feedback_generation_mechanism"
        )
    )

    feedback_present = (
        normalize_string(
            feedback.get(
                "feedback_present"
            )
        )
        == "yes"
    )

    faculty_involvement = normalize_string_set(
        implementation.get(
            "faculty_involvement"
        )
    )

    curriculum_values = normalize_string_set(
        implementation.get(
            "curriculum_integration"
        )
    )

    automated_feedback = (
        feedback_present
        and mechanism in AUTOMATED_FEEDBACK_MECHANISMS
    )

    faculty_feedback = (
        mechanism == "faculty_generated"
        or any(
            "feedback" in value
            for value in faculty_involvement
        )
    )

    peer_feedback = (
        mechanism == "peer_generated"
        or any(
            "peer feedback" in value.replace("_", " ")
            for value in faculty_involvement
        )
    )

    debriefing = (
        any(
            "debrief" in value
            or "reflection" in value
            for value in faculty_involvement
        )
        or positive_text_signal(
            feedback.get(
                "learner_reflection_or_debriefing"
            ),
            DEBRIEF_POSITIVE_PATTERNS,
            DEBRIEF_NEGATIVE_PATTERNS,
        )
    )

    repeated_practice = positive_text_signal(
        implementation.get(
            "dose_frequency_duration"
        ),
        REPEATED_POSITIVE_PATTERNS,
        REPEATED_NEGATIVE_PATTERNS,
    )

    curriculum_integration = bool(
        curriculum_values
        & CURRICULUM_LINKED_VALUES
    )

    return {
        "Automated feedback": automated_feedback,
        "Faculty feedback": faculty_feedback,
        "Peer feedback": peer_feedback,
        "Debriefing": debriefing,
        "Repeated practice": repeated_practice,
        "Curriculum integration": curriculum_integration,
    }


# =============================================================================
# Data construction
# =============================================================================

def build_data(
    rq1_records: list[dict[str, Any]],
    rq2_records: list[dict[str, Any]],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Construct audit and summary tables."""

    rq1_lookup = unit_lookup(
        rq1_records
    )

    rq2_lookup = unit_lookup(
        rq2_records
    )

    matched_keys = sorted(
        set(rq1_lookup)
        & set(rq2_lookup)
    )

    rows: list[dict[str, Any]] = []

    for current_key in matched_keys:
        rq1_unit = rq1_lookup[
            current_key
        ]

        rq2_unit = rq2_lookup[
            current_key
        ]

        rq3 = (
            rq1_unit.get(
                "rq3_educational_targets",
                {},
            )
            or {}
        )

        category = assessment_category(
            rq3
        )

        indicators = implementation_indicators(
            rq2_unit
        )

        rows.append(
            {
                "paper_id": current_key[0],
                "study_id": current_key[1],
                "system_id": current_key[2],
                "evaluation_id": current_key[3],
                "unit_id": "|".join(current_key),
                "assessment_category": category,
                "educational_assessment_function_raw": (
                    rq3.get(
                        "educational_assessment_function"
                    )
                ),
                "research_outcome_assessment_present_raw": (
                    rq3.get(
                        "research_outcome_assessment_present"
                    )
                ),
                **{
                    indicator: int(value)
                    for indicator, value in indicators.items()
                },
            }
        )

    audit = pd.DataFrame(
        rows
    )

    if audit.empty:
        raise RuntimeError(
            "No matched RQ1/RQ3 and RQ2 evaluation units were found."
        )

    category_counts = (
        audit.groupby(
            "assessment_category",
            as_index=False,
        )
        .agg(
            evaluation_units=(
                "unit_id",
                "nunique",
            )
        )
    )

    category_counts = (
        pd.DataFrame(
            {
                "assessment_category": CATEGORY_ORDER
            }
        )
        .merge(
            category_counts,
            on="assessment_category",
            how="left",
        )
    )

    category_counts["evaluation_units"] = (
        category_counts["evaluation_units"]
        .fillna(0)
        .astype(int)
    )

    total_matched_units = int(
        audit["unit_id"].nunique()
    )

    category_counts["percent_of_matched_units"] = (
        100.0
        * category_counts["evaluation_units"]
        / total_matched_units
    )

    prevalence_rows: list[dict[str, Any]] = []

    for category in CATEGORY_ORDER:
        subset = audit[
            audit["assessment_category"]
            == category
        ]

        denominator = int(
            subset["unit_id"].nunique()
        )

        for indicator in INDICATOR_ORDER:
            numerator = int(
                subset.loc[
                    subset[indicator] == 1,
                    "unit_id",
                ].nunique()
            )

            percentage = (
                100.0
                * numerator
                / denominator
                if denominator
                else 0.0
            )

            prevalence_rows.append(
                {
                    "assessment_category": category,
                    "indicator": indicator,
                    "numerator_units": numerator,
                    "denominator_units": denominator,
                    "percent": percentage,
                }
            )

    prevalence = pd.DataFrame(
        prevalence_rows
    )

    return (
        audit,
        category_counts,
        prevalence,
    )


# =============================================================================
# Plot helpers
# =============================================================================

def format_percentage(
    value: float,
) -> str:
    """Format percentages compactly."""

    if not np.isfinite(value):
        return "—"

    if value == 0:
        return "0%"

    if 0 < value < 1:
        return "<1%"

    if value < 10:
        return f"{value:.1f}%"

    return f"{value:.0f}%"


def contrasting_text_color(
    value: float,
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
) -> str:
    """Return dark or white text according to cell luminance."""

    red, green, blue, _ = cmap(
        norm(value)
    )

    luminance = (
        0.2126 * red
        + 0.7152 * green
        + 0.0722 * blue
    )

    if luminance < 0.53:
        return "#FFFFFF"

    return TEXT_COLOR


def prepare_plot_matrices(
    prevalence: pd.DataFrame,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Convert long-form prevalence data to aligned matrices."""

    number_of_rows = len(
        CATEGORY_ORDER
    )

    number_of_columns = len(
        INDICATOR_ORDER
    )

    percent_matrix = np.zeros(
        (
            number_of_rows,
            number_of_columns,
        ),
        dtype=float,
    )

    numerator_matrix = np.zeros(
        (
            number_of_rows,
            number_of_columns,
        ),
        dtype=int,
    )

    denominator_matrix = np.zeros(
        (
            number_of_rows,
            number_of_columns,
        ),
        dtype=int,
    )

    category_lookup = {
        category: index
        for index, category in enumerate(
            CATEGORY_ORDER
        )
    }

    indicator_lookup = {
        indicator: index
        for index, indicator in enumerate(
            INDICATOR_ORDER
        )
    }

    for row in prevalence.itertuples(
        index=False
    ):
        row_index = category_lookup[
            row.assessment_category
        ]

        column_index = indicator_lookup[
            row.indicator
        ]

        percent_matrix[
            row_index,
            column_index,
        ] = float(row.percent)

        numerator_matrix[
            row_index,
            column_index,
        ] = int(row.numerator_units)

        denominator_matrix[
            row_index,
            column_index,
        ] = int(row.denominator_units)

    return (
        percent_matrix,
        numerator_matrix,
        denominator_matrix,
    )


# =============================================================================
# Figure
# =============================================================================
def plot_figure(
    category_counts: pd.DataFrame,
    prevalence: pd.DataFrame,
) -> None:
    """Create right-aligned count bars and an annotated prevalence heatmap."""

    counts = (
        category_counts
        .set_index("assessment_category")
        .reindex(CATEGORY_ORDER)["evaluation_units"]
        .fillna(0)
        .astype(int)
    )

    (
        percent_matrix,
        numerator_matrix,
        denominator_matrix,
    ) = prepare_plot_matrices(prevalence)

    number_of_rows = len(CATEGORY_ORDER)
    number_of_columns = len(INDICATOR_ORDER)
    y_positions = np.arange(number_of_rows)

    figure = plt.figure(
        figsize=(15.8, 5.25),
        facecolor=BACKGROUND_COLOR,
    )

    # ------------------------------------------------------------------
    # Explicit panel positions
    # ------------------------------------------------------------------
    # The large gap between BAR_PANEL_RIGHT and HEATMAP_PANEL_LEFT contains
    # the category labels. No separate label axis is required.
    BAR_PANEL_LEFT = 0.075
    BAR_PANEL_BOTTOM = 0.160
    BAR_PANEL_WIDTH = 0.220
    BAR_PANEL_HEIGHT = 0.700

    HEATMAP_PANEL_LEFT = 0.435
    HEATMAP_PANEL_BOTTOM = BAR_PANEL_BOTTOM
    HEATMAP_PANEL_WIDTH = 0.470
    HEATMAP_PANEL_HEIGHT = BAR_PANEL_HEIGHT

    COLORBAR_PANEL_LEFT = 0.925
    COLORBAR_PANEL_BOTTOM = BAR_PANEL_BOTTOM
    COLORBAR_PANEL_WIDTH = 0.013
    COLORBAR_PANEL_HEIGHT = BAR_PANEL_HEIGHT

    ax_bar = figure.add_axes(
        [
            BAR_PANEL_LEFT,
            BAR_PANEL_BOTTOM,
            BAR_PANEL_WIDTH,
            BAR_PANEL_HEIGHT,
        ]
    )

    ax_heatmap = figure.add_axes(
        [
            HEATMAP_PANEL_LEFT,
            HEATMAP_PANEL_BOTTOM,
            HEATMAP_PANEL_WIDTH,
            HEATMAP_PANEL_HEIGHT,
        ]
    )

    ax_colorbar = figure.add_axes(
        [
            COLORBAR_PANEL_LEFT,
            COLORBAR_PANEL_BOTTOM,
            COLORBAR_PANEL_WIDTH,
            COLORBAR_PANEL_HEIGHT,
        ]
    )

    # ==================================================================
    # Left panel: right-aligned horizontal bars
    # ==================================================================

    maximum_count = max(int(counts.max()), 1)

    # Plot positive values, then reverse the x-axis. This makes all bars
    # terminate at zero on the right and extend toward the left.
    bars = ax_bar.barh(
        y_positions,
        counts.to_numpy(dtype=float),
        height=0.52,
        color=BAR_COLOR,
        edgecolor="none",
        zorder=3,
    )

    count_label_padding = maximum_count * 0.035

    # Display only the full count, immediately to the left of each bar.
    for bar, count_value in zip(
        bars,
        counts.to_numpy(),
    ):
        count_value = int(count_value)

        ax_bar.text(
            count_value + count_label_padding,
            bar.get_y() + bar.get_height() / 2,
            str(count_value),
            ha="right",
            va="center",
            fontsize=15,
            fontweight="semibold",
            color=TEXT_COLOR,
            clip_on=False,
            zorder=4,
        )

    ax_bar.set_yticks(y_positions)
    ax_bar.set_yticklabels([])

    ax_bar.tick_params(
        axis="y",
        left=False,
        right=False,
        labelleft=False,
        labelright=False,
        length=0,
    )

    ax_bar.set_ylim(
        number_of_rows - 0.5,
        -0.5,
    )

    # Reversed limits create right-aligned bars.
    # The extra 22% provides room for the count labels.
    ax_bar.set_xlim(
        maximum_count * 1.22,
        0,
    )

    ax_bar.set_xlabel(
        "Matched evaluation units",
        fontsize=15,
        color=SECONDARY_TEXT_COLOR,
        labelpad=8,
    )

    tick_values = np.unique(
        np.round(
            np.linspace(
                0,
                maximum_count,
                5,
            )
        ).astype(int)
    )

    ax_bar.set_xticks(tick_values)
    ax_bar.set_xticklabels(
        [
            str(value)
            for value in tick_values
        ]
    )

    ax_bar.tick_params(
        axis="x",
        colors=SECONDARY_TEXT_COLOR,
        length=3,
        width=0.7,
        pad=4,
    )

    ax_bar.grid(
        axis="x",
        color=GRID_COLOR,
        linestyle="-",
        linewidth=0.7,
        alpha=0.75,
        zorder=0,
    )

    ax_bar.set_axisbelow(True)

    # The right spine marks the common endpoint of the bars.
    ax_bar.spines["right"].set_visible(True)
    ax_bar.spines["right"].set_color(AXIS_COLOR)
    ax_bar.spines["right"].set_linewidth(0.8)

    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["left"].set_visible(False)

    ax_bar.spines["bottom"].set_color(AXIS_COLOR)
    ax_bar.spines["bottom"].set_linewidth(0.7)

    # ==================================================================
    # Right panel: annotated heatmap
    # ==================================================================

    norm = Normalize(
        vmin=0,
        vmax=100,
    )

    image = ax_heatmap.imshow(
        percent_matrix,
        cmap=HEATMAP_CMAP,
        norm=norm,
        aspect="auto",
        interpolation="none",
        origin="upper",
        zorder=1,
    )

    for row_index in range(number_of_rows):
        for column_index in range(number_of_columns):
            percentage = float(
                percent_matrix[
                    row_index,
                    column_index,
                ]
            )

            numerator = int(
                numerator_matrix[
                    row_index,
                    column_index,
                ]
            )

            denominator = int(
                denominator_matrix[
                    row_index,
                    column_index,
                ]
            )

            text_color = contrasting_text_color(
                percentage,
                HEATMAP_CMAP,
                norm,
            )

            if denominator == 0:
                ax_heatmap.text(
                    column_index,
                    row_index,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=15,
                    color=SECONDARY_TEXT_COLOR,
                )
                continue

            ax_heatmap.text(
                column_index,
                row_index - 0.105,
                f"{numerator}",
                ha="center",
                va="center",
                fontsize=15,
                fontweight="bold",
                color=text_color,
            )

            ax_heatmap.text(
                column_index,
                row_index + 0.160,
                format_percentage(percentage),
                ha="center",
                va="center",
                fontsize=15,
                fontweight="normal",
                color=text_color,
                alpha=0.95,
            )

    # ------------------------------------------------------------------
    # Heatmap column labels
    # ------------------------------------------------------------------

    indicator_tick_labels = [
        INDICATOR_DISPLAY_LABELS[indicator]
        for indicator in INDICATOR_ORDER
    ]

    ax_heatmap.set_xticks(
        np.arange(number_of_columns)
    )

    ax_heatmap.set_xticklabels(
        indicator_tick_labels,
        fontsize=12,
        color=TEXT_COLOR,
        linespacing=1.12,
    )

    ax_heatmap.xaxis.tick_top()

    ax_heatmap.tick_params(
        axis="x",
        which="major",
        length=0,
        pad=12,
    )

    # ------------------------------------------------------------------
    # Shared category labels
    # ------------------------------------------------------------------
    # These labels sit between the bars and heatmap. They are right-aligned
    # and directly aligned with the heatmap rows.

    category_tick_labels = [
        CATEGORY_DISPLAY_LABELS[category]
        for category in CATEGORY_ORDER
    ]

    ax_heatmap.set_yticks(y_positions)

    ax_heatmap.set_yticklabels(
        category_tick_labels,
        fontsize=12,
        color=TEXT_COLOR,
        linespacing=1.16,
        ha="right",
    )

    ax_heatmap.yaxis.tick_left()

    ax_heatmap.tick_params(
        axis="y",
        which="major",
        left=False,
        right=False,
        labelleft=True,
        labelright=False,
        length=0,
        pad=18,
    )

    for tick_label in ax_heatmap.get_yticklabels():
        tick_label.set_horizontalalignment("right")

    ax_heatmap.set_ylim(
        number_of_rows - 0.5,
        -0.5,
    )

    ax_heatmap.set_xlim(
        -0.5,
        number_of_columns - 0.5,
    )

    # ------------------------------------------------------------------
    # Heatmap cell borders
    # ------------------------------------------------------------------

    ax_heatmap.set_xticks(
        np.arange(
            -0.5,
            number_of_columns,
            1.0,
        ),
        minor=True,
    )

    ax_heatmap.set_yticks(
        np.arange(
            -0.5,
            number_of_rows,
            1.0,
        ),
        minor=True,
    )

    ax_heatmap.grid(
        which="minor",
        color=CELL_BORDER_COLOR,
        linestyle="-",
        linewidth=2.0,
        zorder=3,
    )

    ax_heatmap.tick_params(
        which="minor",
        bottom=False,
        left=False,
        right=False,
        top=False,
    )

    for spine in ax_heatmap.spines.values():
        spine.set_visible(True)
        spine.set_color(OUTER_BORDER_COLOR)
        spine.set_linewidth(0.7)

    # ==================================================================
    # Colorbar
    # ==================================================================

    colorbar = figure.colorbar(
        image,
        cax=ax_colorbar,
        orientation="vertical",
    )

    colorbar.set_ticks(
        [
            0,
            25,
            50,
            75,
            100,
        ]
    )

    colorbar.set_ticklabels(
        [
            "0",
            "25",
            "50",
            "75",
            "100",
        ]
    )

    colorbar.ax.tick_params(
        labelsize=8,
        colors=SECONDARY_TEXT_COLOR,
        length=2.5,
        width=0.6,
        pad=3,
    )

    colorbar.outline.set_visible(False)

    colorbar.ax.set_title(
        "%",
        fontsize=10,
        color=SECONDARY_TEXT_COLOR,
        pad=7,
    )

    colorbar.set_label(
        "Within-category prevalence",
        fontsize=10,
        color=SECONDARY_TEXT_COLOR,
        labelpad=8,
    )

    # ==================================================================
    # Save
    # ==================================================================

    png_path = (
        OUTPUT_DIR
        / "fig3_panel_d_educational_implementation_assessment.png"
    )

    pdf_path = (
        OUTPUT_DIR
        / "fig3_panel_d_educational_implementation_assessment.pdf"
    )

    figure.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor=BACKGROUND_COLOR,
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor=BACKGROUND_COLOR,
    )

    plt.close(figure)

# =============================================================================
# Main
# =============================================================================

def main() -> None:
    """Load data, write summaries, and create the figure."""

    rq1_records = load_jsonl(
        RQ1_RQ3_PATH
    )

    rq2_records = load_jsonl(
        RQ2_PATH
    )

    (
        audit,
        category_counts,
        prevalence,
    ) = build_data(
        rq1_records,
        rq2_records,
    )

    audit.to_csv(
        OUTPUT_DIR
        / "fig3_panel_d_matched_unit_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    category_counts.to_csv(
        OUTPUT_DIR
        / "fig3_panel_d_assessment_category_counts.csv",
        index=False,
        encoding="utf-8-sig",
    )

    prevalence.to_csv(
        OUTPUT_DIR
        / "fig3_panel_d_implementation_indicator_prevalence.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_figure(
        category_counts,
        prevalence,
    )

    total_matched_units = int(
        audit["unit_id"].nunique()
    )

    print("=" * 88)
    print(
        "Figure 3D: Educational implementation and assessment"
    )
    print("=" * 88)
    print(
        f"RQ1/RQ3 input: {RQ1_RQ3_PATH}"
    )
    print(
        f"RQ2 input:     {RQ2_PATH}"
    )
    print(
        f"Matched evaluation units: {total_matched_units}"
    )
    print(
        f"Outputs written to: {OUTPUT_DIR}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()