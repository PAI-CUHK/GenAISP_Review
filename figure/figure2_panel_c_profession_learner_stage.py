#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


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

SERVER_RQ1 = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "combined_rq1_rq3.jsonl"
)

PILOT_RQ1 = Path(
    "/mnt/data/rq1_rq3_extractions(3).jsonl"
)

RQ1_PATH = (
    SERVER_RQ1
    if SERVER_RQ1.exists()
    else PILOT_RQ1
)

SERVER_OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures"
    / "Figure1_Landscape"
)

PILOT_OUTPUT_DIR = Path(
    "/mnt/data/Figure1_Separate_Panels/preview_outputs"
)

OUTPUT_DIR = (
    SERVER_OUTPUT_DIR
    if COMBINED_RUN_DIR.exists()
    else PILOT_OUTPUT_DIR
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

DPI = 300


# =============================================================================
# Categories
# =============================================================================

PROFESSION_ORDER = [
    "Medicine",
    "Nursing",
    "Dentistry/oral health",
    "Pharmacy",
    "Allied health",
    "Psychology/behavioral health",
    "Interprofessional",
    "Other/unclear",
]

# Wrapped display labels reduce horizontal pressure in the composite.
PROFESSION_DISPLAY = [
    "Medicine",
    "Nursing",
    "Dentistry/\noral health",
    "Pharmacy",
    "Allied health",
    "Psychology/\nbehavioral health",
    "Interprofessional",
    "Other/\nunclear",
]

STAGE_ORDER = [
    "Prelicensure",
    "Postgraduate training",
    "Qualified professionals",
    "Faculty/educators",
    "Unclear",
]

STAGE_DISPLAY = [
    "Prelicensure",
    "Postgraduate\ntraining",
    "Qualified\nprofessionals",
    "Faculty/\neducators",
    "Unclear",
]


# =============================================================================
# Visual configuration
# =============================================================================

# Match the intended physical size of Panel D.
FIGURE_SIZE = (8.0, 10.0)

BUBBLE_FILL = "#78B7D4"
BUBBLE_EDGE = "#326F96"
EMPTY_EDGE = "#CCD7DF"
GRID_COLOR = "#D9E0E5"
TEXT_COLOR = "#172533"
BORDER_COLOR = "#25313A"

MIN_BUBBLE_AREA = 130.0
MAX_BUBBLE_AREA = 1750.0
SIZE_POWER = 0.52

EMPTY_MARKER_AREA = 18.0

AXIS_LABEL_SIZE = 15.5
TICK_LABEL_SIZE = 13.5
SMALL_COUNT_SIZE = 12.2
LARGE_COUNT_SIZE = 13.2

X_CENTERS = (
    np.arange(
        len(STAGE_ORDER),
        dtype=float,
    )
    + 0.5
)

Y_CENTERS = (
    np.arange(
        len(PROFESSION_ORDER),
        dtype=float,
    )
    + 0.5
)


# =============================================================================
# Data loading
# =============================================================================

def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:
    """Load ordinary or combined-wrapper JSONL records."""

    if not path.exists():
        raise FileNotFoundError(
            f"Extraction JSONL was not found: {path}"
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
                and isinstance(
                    value.get("payload"),
                    dict,
                )
            ):
                value = value["payload"]

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object at "
                    f"{path}:{line_number}, found "
                    f"{type(value).__name__}."
                )

            records.append(value)

    return records


# =============================================================================
# Category normalization
# =============================================================================

def profession_label(
    values: list[str],
) -> str:
    """Convert extracted profession values to one display category."""

    values = values or []

    if (
        "interprofessional" in values
        or len(set(values)) > 1
    ):
        return "Interprofessional"

    mapping = {
        "medicine": "Medicine",
        "nursing": "Nursing",
        "dentistry_or_oral_health": "Dentistry/oral health",
        "pharmacy": "Pharmacy",
        "allied_health": "Allied health",
        "psychology_or_behavioral_health": (
            "Psychology/behavioral health"
        ),
        "psychology_behavioral_or_mental_health": (
            "Psychology/behavioral health"
        ),
    }

    for value in values:
        if value in mapping:
            return mapping[value]

    return "Other/unclear"


def stage_label(
    values: list[str],
) -> str:
    """Convert extracted learner-stage values to one display category."""

    values = values or []

    mapping = {
        "prelicensure": "Prelicensure",
        "postgraduate_training": "Postgraduate training",
        "qualified_professional": "Qualified professionals",
        "faculty_or_educator": "Faculty/educators",
        "unclear": "Unclear",
    }

    labels = [
        mapping[value]
        for value in values
        if value in mapping
    ]

    if len(set(labels)) == 1:
        return labels[0]

    return "Unclear"


# =============================================================================
# Data construction
# =============================================================================

def build_paper_table(
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build unique paper-cell assignments and a complete plotting grid."""

    rq1_records = load_jsonl(
        RQ1_PATH
    )

    rows: list[dict[str, Any]] = []

    for record in rq1_records:

        paper_id = str(
            record.get(
                "paper_id",
                "",
            )
        ).strip()

        if not paper_id:
            continue

        seen_pairs: set[
            tuple[str, str, str]
        ] = set()

        for unit in (
            record.get(
                "study_units",
                [],
            )
            or []
        ):
            landscape = (
                unit.get(
                    "rq1_landscape",
                    {},
                )
                or {}
            )

            profession = profession_label(
                landscape.get(
                    "profession_broad",
                    [],
                )
                or []
            )

            learner_stage = stage_label(
                landscape.get(
                    "learner_stage_broad",
                    [],
                )
                or []
            )

            key = (
                paper_id,
                profession,
                learner_stage,
            )

            if key in seen_pairs:
                continue

            seen_pairs.add(key)

            rows.append(
                {
                    "paper_id": paper_id,
                    "profession": profession,
                    "learner_stage": learner_stage,
                }
            )

    paper_cell_df = pd.DataFrame(
        rows
    )

    if paper_cell_df.empty:
        raise RuntimeError(
            "No profession × learner-stage paper data "
            "were available."
        )

    counts = (
        paper_cell_df
        .groupby(
            [
                "profession",
                "learner_stage",
            ],
            as_index=False,
        )
        .agg(
            paper_count=(
                "paper_id",
                "nunique",
            )
        )
    )

    full_grid = (
        pd.MultiIndex
        .from_product(
            [
                PROFESSION_ORDER,
                STAGE_ORDER,
            ],
            names=[
                "profession",
                "learner_stage",
            ],
        )
        .to_frame(
            index=False
        )
    )

    cells = full_grid.merge(
        counts,
        on=[
            "profession",
            "learner_stage",
        ],
        how="left",
    )

    cells["paper_count"] = (
        cells["paper_count"]
        .fillna(0)
        .astype(int)
    )

    x_lookup = {
        stage: center
        for stage, center in zip(
            STAGE_ORDER,
            X_CENTERS,
        )
    }

    y_lookup = {
        profession: center
        for profession, center in zip(
            PROFESSION_ORDER,
            Y_CENTERS,
        )
    }

    cells["x"] = (
        cells["learner_stage"]
        .map(x_lookup)
        .astype(float)
    )

    cells["y"] = (
        cells["profession"]
        .map(y_lookup)
        .astype(float)
    )

    return paper_cell_df, cells


def add_bubble_sizes(
    cells: pd.DataFrame,
) -> pd.DataFrame:
    """Add bounded power-scaled bubble areas."""

    output = cells.copy()

    positive_mask = (
        output["paper_count"] > 0
    )

    positive_counts = (
        output.loc[
            positive_mask,
            "paper_count",
        ]
        .to_numpy(
            dtype=float
        )
    )

    output["bubble_area"] = 0.0

    if positive_counts.size == 0:
        return output

    transformed = np.power(
        positive_counts,
        SIZE_POWER,
    )

    transformed_min = float(
        transformed.min()
    )

    transformed_max = float(
        transformed.max()
    )

    if np.isclose(
        transformed_min,
        transformed_max,
    ):
        normalized = np.full_like(
            transformed,
            0.5,
        )

    else:
        normalized = (
            (
                transformed
                - transformed_min
            )
            /
            (
                transformed_max
                - transformed_min
            )
        )

    areas = (
        MIN_BUBBLE_AREA
        + normalized
        * (
            MAX_BUBBLE_AREA
            - MIN_BUBBLE_AREA
        )
    )

    output.loc[
        positive_mask,
        "bubble_area",
    ] = areas

    return output


# =============================================================================
# Plotting
# =============================================================================

def draw_complete_cell_grid(
    ax: plt.Axes,
) -> None:
    """Draw complete rectangular cell borders."""

    n_x = len(
        STAGE_ORDER
    )

    n_y = len(
        PROFESSION_ORDER
    )

    for boundary in np.arange(
        0,
        n_x + 1,
        dtype=float,
    ):
        ax.axvline(
            boundary,
            color=GRID_COLOR,
            linewidth=1.0,
            zorder=0,
        )

    for boundary in np.arange(
        0,
        n_y + 1,
        dtype=float,
    ):
        ax.axhline(
            boundary,
            color=GRID_COLOR,
            linewidth=1.0,
            zorder=0,
        )

    ax.set_xlim(
        0,
        n_x,
    )

    ax.set_ylim(
        n_y,
        0,
    )

    # Make the matrix tall and portrait-like.
    if hasattr(
        ax,
        "set_box_aspect",
    ):
        ax.set_box_aspect(
            1.52
        )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)
        spine.set_color(
            BORDER_COLOR
        )


def plot_bubble(
    cells: pd.DataFrame,
) -> None:
    """Create the tall bubble matrix."""

    sns.set_theme(
        context="paper",
        style="white",
        font_scale=1.0,
        rc={
            "font.family": "sans-serif",
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_LABEL_SIZE,
            "ytick.labelsize": TICK_LABEL_SIZE,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        },
    )

    cells = add_bubble_sizes(
        cells
    )

    populated = cells.loc[
        cells["paper_count"] > 0
    ].copy()

    empty = cells.loc[
        cells["paper_count"] == 0
    ].copy()

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        facecolor="white",
    )

    draw_complete_cell_grid(
        ax
    )

    if not empty.empty:
        ax.scatter(
            empty["x"],
            empty["y"],
            s=EMPTY_MARKER_AREA,
            marker="o",
            facecolor="white",
            edgecolor=EMPTY_EDGE,
            linewidth=0.8,
            zorder=1,
        )

    if not populated.empty:
        ax.scatter(
            populated["x"],
            populated["y"],
            s=populated["bubble_area"],
            marker="o",
            facecolor=BUBBLE_FILL,
            edgecolor=BUBBLE_EDGE,
            linewidth=1.2,
            alpha=0.96,
            zorder=2,
        )

        for row in populated.itertuples(
            index=False
        ):
            ax.text(
                row.x,
                row.y,
                str(
                    int(
                        row.paper_count
                    )
                ),
                ha="center",
                va="center",
                fontsize=(
                    SMALL_COUNT_SIZE
                    if row.paper_count <= 2
                    else LARGE_COUNT_SIZE
                ),
                fontweight="bold",
                color=TEXT_COLOR,
                zorder=3,
            )

    ax.set_xticks(
        X_CENTERS
    )

    ax.set_xticklabels(
        STAGE_DISPLAY,
        rotation=17,
        ha="right",
        va="top",
        rotation_mode="anchor",
        fontsize=TICK_LABEL_SIZE,
        fontweight="bold",
        linespacing=1.02,
    )

    ax.set_yticks(
        Y_CENTERS
    )

    ax.set_yticklabels(
        PROFESSION_DISPLAY,
        rotation=0,
        ha="right",
        va="center",
        fontsize=TICK_LABEL_SIZE,
        fontweight="bold",
        linespacing=1.05,
    )

    ax.tick_params(
        axis="x",
        length=0,
        pad=10,
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=8,
    )

    ax.set_xlabel(
        "Learner stage",
        fontsize=AXIS_LABEL_SIZE,
        fontweight="bold",
        color=TEXT_COLOR,
        labelpad=13,
    )

    ax.set_ylabel(
        "Profession",
        fontsize=AXIS_LABEL_SIZE,
        fontweight="bold",
        color=TEXT_COLOR,
        labelpad=13,
    )

    ax.grid(
        False
    )

    # Wrapped y labels require less left margin than the unwrapped labels.
    fig.subplots_adjust(
        left=0.285,
        right=0.985,
        top=0.985,
        bottom=0.145,
    )

    png_path = (
        OUTPUT_DIR
        / "fig1_panel_d_profession_learner_stage_paper_bubble_seaborn.png"
    )

    pdf_path = (
        OUTPUT_DIR
        / "fig1_panel_d_profession_learner_stage_paper_bubble_seaborn.pdf"
    )

    fig.savefig(
        png_path,
        dpi=DPI,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
    )

    plt.close(
        fig
    )


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    paper_cell_df, cells = (
        build_paper_table()
    )

    data_path = (
        OUTPUT_DIR
        / "fig1_panel_d_profession_learner_stage_paper_bubble_seaborn_data.csv"
    )

    cells.to_csv(
        data_path,
        index=False,
        encoding="utf-8-sig",
    )

    plot_bubble(
        cells
    )

    print(
        f"RQ1 input: {RQ1_PATH}"
    )

    print(
        "Unique papers represented: "
        f"{paper_cell_df['paper_id'].nunique()}"
    )

    print(
        "Unique paper-cell assignments plotted: "
        f"{len(paper_cell_df)}"
    )

    print(
        f"Outputs: {OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()