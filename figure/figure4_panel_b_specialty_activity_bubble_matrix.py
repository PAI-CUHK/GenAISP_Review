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


FULL_RESULTS_ROOT = Path(
    "/media/disk1/huiziyu/AIPatientReview/AIPatientReview_Server/"
    "LabelResults/Full"
)
COMBINED_RUN_DIR = (
    FULL_RESULTS_ROOT
    / "combined_automatic_manual_extractions"
    / "latest"
)
SERVER_INPUT = COMBINED_RUN_DIR / "jsonl/combined_rq1_rq3.jsonl"
LOCAL_INPUT = Path("/mnt/data/combined_rq1_rq3.jsonl")
INPUT_PATH = SERVER_INPUT if SERVER_INPUT.exists() else LOCAL_INPUT

SERVER_OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures/Figure3_Educational_Applications"
)
LOCAL_OUTPUT_DIR = Path(
    "/mnt/data/Figure3_Separate_Panels/preview_outputs"
)
OUTPUT_DIR = (
    SERVER_OUTPUT_DIR
    if COMBINED_RUN_DIR.exists()
    else LOCAL_OUTPUT_DIR
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300


# =============================================================================
# Figure geometry
# =============================================================================

# Wider and shorter overall canvas -> flatter figure.
FIGURE_SIZE = (13.8, 8.5)

# Height divided by width of the matrix itself.
# Larger value = cells become less wide and a bit taller.
MATRIX_BOX_ASPECT = 0.88


# =============================================================================
# Typography
# =============================================================================

CELL_COUNT_FONT_SIZE = 12.2
X_TICK_FONT_SIZE = 12.8
Y_TICK_FONT_SIZE = 13.2
AXIS_LABEL_FONT_SIZE = 15.2


SPECIALTY_ORDER = [
    "General/unspecified",
    "Internal medicine",
    "Family medicine",
    "Cardiology",
    "Neurology",
    "Psychiatry",
    "Emergency medicine",
    "Pediatrics",
    "Surgery/perioperative",
    "Dentistry/oral health",
    "Other specialties",
]

ACTIVITY_ORDER = [
    "Interview/data gathering",
    "Communication",
    "Counseling",
    "Clinical reasoning",
    "Diagnosis",
    "Management",
    "Triage",
    "Documentation",
    "Assessment",
]

# Wrapped labels allow larger text despite the narrower matrix columns.
# Wrapped labels allow a flatter figure while keeping the matrix itself compact.
ACTIVITY_DISPLAY_LABELS = {
    "Interview/data gathering": "Interview/\ndata gathering",
    "Communication": "Communication",
    "Counseling": "Counseling",
    "Clinical reasoning": "Clinical\nreasoning",
    "Diagnosis": "Diagnosis",
    "Management": "Management",
    "Triage": "Triage",
    "Documentation": "Documentation",
    "Assessment": "Assessment",
}

SIZE_POWER = 0.52
MIN_BUBBLE_AREA = 85.0
MAX_BUBBLE_AREA = 1080.0
EMPTY_MARKER_AREA = 11.0


SPECIALTY_DETAILED_MAP = {
    "general_medicine": "General/unspecified",
    "unclear": "General/unspecified",
    "internal_medicine": "Internal medicine",
    "family_medicine": "Family medicine",
    "cardiology": "Cardiology",
    "neurology": "Neurology",
    "psychiatry": "Psychiatry",
    "emergency_medicine": "Emergency medicine",
    "intensive_care": "Emergency medicine",
    "pediatrics": "Pediatrics",
    "surgery": "Surgery/perioperative",
    "anesthesia": "Surgery/perioperative",
}

ACTIVITY_DETAILED_MAP = {
    "history_taking": "Interview/data gathering",
    "symptom_elicitation": "Interview/data gathering",
    "psychiatric_interview": "Interview/data gathering",
    "review_of_systems": "Interview/data gathering",
    "communication_practice": "Communication",
    "rapport_building": "Communication",
    "empathy_practice": "Communication",
    "breaking_bad_news": "Communication",
    "patient_education": "Counseling",
    "medication_counseling": "Counseling",
    "lifestyle_counseling": "Counseling",
    "motivational_interviewing": "Counseling",
    "shared_decision_making": "Counseling",
    "problem_representation": "Clinical reasoning",
    "investigation_selection": "Clinical reasoning",
    "differential_diagnosis": "Diagnosis",
    "diagnostic_decision": "Diagnosis",
    "management_planning": "Management",
    "triage": "Triage",
    "emergency_response": "Triage",
    "clinical_documentation": "Documentation",
    "handover": "Documentation",
    "feedback": "Assessment",
    "formative_assessment": "Assessment",
    "summative_assessment": "Assessment",
    "osce_practice": "Assessment",
    "reflective_practice": "Assessment",
}

ACTIVITY_BROAD_MAP = {
    "clinical_interview_and_data_gathering": (
        "Interview/data gathering"
    ),
    "communication_and_relationship_building": "Communication",
    "counseling_and_patient_education": "Counseling",
    "clinical_reasoning_and_decision_making": "Clinical reasoning",
    "acute_care_and_triage": "Triage",
    "documentation_and_handover": "Documentation",
    "assessment_and_feedback": "Assessment",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(
            f"RQ1/RQ3 JSONL was not found: {path}"
        )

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
                    f"Expected a JSON object at "
                    f"{path}:{line_number}, found "
                    f"{type(value).__name__}."
                )

            records.append(value)

    return records


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []

    return value if isinstance(value, list) else [value]


def unit_key(
    record: dict[str, Any],
    unit: dict[str, Any],
) -> str:
    return "|".join(
        [
            str(record.get("paper_id", "")),
            str(unit.get("study_id", "")),
            str(unit.get("system_id", "")),
            str(unit.get("evaluation_id", "")),
        ]
    )


def specialty_categories(
    landscape: dict[str, Any],
) -> set[str]:
    professions = {
        str(value)
        for value in ensure_list(
            landscape.get("profession_broad")
        )
    }

    if "dentistry_or_oral_health" in professions:
        return {"Dentistry/oral health"}

    detailed = {
        str(value)
        for value in ensure_list(
            landscape.get("specialty_detailed")
        )
    }

    broad = {
        str(value)
        for value in ensure_list(
            landscape.get("specialty_broad")
        )
    }

    output = {
        SPECIALTY_DETAILED_MAP[value]
        for value in detailed
        if value in SPECIALTY_DETAILED_MAP
    }

    # General/unspecified is retained only when no specific
    # specialty category is available.
    specific = output - {"General/unspecified"}

    if specific:
        output = specific

    if not output:
        if "mental_health" in broad:
            output.add("Psychiatry")

        elif "acute_or_critical_care" in broad:
            output.add("Emergency medicine")

        elif "surgical_or_perioperative" in broad:
            output.add("Surgery/perioperative")

        elif (
            "general_or_unspecified" in broad
            or "unclear" in broad
        ):
            output.add("General/unspecified")

        else:
            output.add("Other specialties")

    known_detailed = set(SPECIALTY_DETAILED_MAP)

    substantive_unknown = {
        value
        for value in detailed
        if value not in known_detailed
        and value not in {"", "unclear", "other"}
    }

    if substantive_unknown and not output:
        output.add("Other specialties")

    return output or {"Other specialties"}


def activity_categories(
    rq3: dict[str, Any],
) -> set[str]:
    detailed = {
        str(value)
        for value in ensure_list(
            rq3.get("educational_activity_detailed")
        )
    }

    output = {
        ACTIVITY_DETAILED_MAP[value]
        for value in detailed
        if value in ACTIVITY_DETAILED_MAP
    }

    if not output:
        broad = {
            str(value)
            for value in ensure_list(
                rq3.get("educational_activity_broad")
            )
        }

        output = {
            ACTIVITY_BROAD_MAP[value]
            for value in broad
            if value in ACTIVITY_BROAD_MAP
        }

    return output


def build_assignments(
    records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []

    for record in records:
        for unit in record.get("study_units", []) or []:
            landscape = (
                unit.get("rq1_landscape", {}) or {}
            )
            rq3 = (
                unit.get("rq3_educational_targets", {}) or {}
            )

            specialties = specialty_categories(landscape)
            activities = activity_categories(rq3)

            if not activities:
                continue

            uid = unit_key(record, unit)

            for specialty in specialties:
                for activity in activities:
                    rows.append(
                        {
                            "unit_id": uid,
                            "paper_id": str(
                                record.get("paper_id", "")
                            ),
                            "specialty": specialty,
                            "activity": activity,
                        }
                    )

    assignments = pd.DataFrame(rows).drop_duplicates(
        ["unit_id", "specialty", "activity"]
    )

    if assignments.empty:
        raise RuntimeError(
            "No specialty-activity assignments could "
            "be derived."
        )

    counts = (
        assignments.groupby(
            ["specialty", "activity"],
            as_index=False,
        )
        .agg(
            evaluation_units=(
                "unit_id",
                "nunique",
            )
        )
    )

    full_grid = pd.MultiIndex.from_product(
        [SPECIALTY_ORDER, ACTIVITY_ORDER],
        names=["specialty", "activity"],
    ).to_frame(index=False)

    cells = full_grid.merge(
        counts,
        on=["specialty", "activity"],
        how="left",
    )

    cells["evaluation_units"] = (
        cells["evaluation_units"]
        .fillna(0)
        .astype(int)
    )

    x_lookup = {
        label: index + 0.5
        for index, label in enumerate(ACTIVITY_ORDER)
    }

    y_lookup = {
        label: index + 0.5
        for index, label in enumerate(SPECIALTY_ORDER)
    }

    cells["x"] = (
        cells["activity"]
        .map(x_lookup)
        .astype(float)
    )

    cells["y"] = (
        cells["specialty"]
        .map(y_lookup)
        .astype(float)
    )

    return assignments, cells


def add_sizes(cells: pd.DataFrame) -> pd.DataFrame:
    output = cells.copy()
    output["bubble_area"] = 0.0

    mask = output["evaluation_units"] > 0

    values = output.loc[
        mask,
        "evaluation_units",
    ].to_numpy(dtype=float)

    if values.size == 0:
        return output

    transformed = np.power(values, SIZE_POWER)

    low = float(transformed.min())
    high = float(transformed.max())

    if np.isclose(low, high):
        areas = np.full_like(
            transformed,
            (
                MIN_BUBBLE_AREA
                + MAX_BUBBLE_AREA
            )
            / 2,
        )

    else:
        areas = (
            MIN_BUBBLE_AREA
            + (
                (transformed - low)
                / (high - low)
            )
            * (
                MAX_BUBBLE_AREA
                - MIN_BUBBLE_AREA
            )
        )

    output.loc[mask, "bubble_area"] = areas

    return output


def draw_grid(ax: plt.Axes) -> None:
    """Draw a restrained journal-style matrix frame."""

    grid_color = "#E7ECEF"
    border_color = "#C7D0D6"

    for boundary in range(
        len(ACTIVITY_ORDER) + 1
    ):
        ax.axvline(
            boundary,
            color=grid_color,
            linewidth=0.80,
            zorder=0,
        )

    for boundary in range(
        len(SPECIALTY_ORDER) + 1
    ):
        ax.axhline(
            boundary,
            color=grid_color,
            linewidth=0.80,
            zorder=0,
        )

    ax.set_xlim(0, len(ACTIVITY_ORDER))
    ax.set_ylim(len(SPECIALTY_ORDER), 0)
    ax.set_facecolor("white")

    # Fix the matrix box ratio so each cell is less wide.
    #
    # set_box_aspect controls the height-to-width ratio of
    # the complete axes independently of the overall canvas.
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect(MATRIX_BOX_ASPECT)

    else:
        # Compatibility fallback for older Matplotlib versions.
        data_aspect = (
            MATRIX_BOX_ASPECT
            * len(ACTIVITY_ORDER)
            / len(SPECIALTY_ORDER)
        )
        ax.set_aspect(
            data_aspect,
            adjustable="box",
        )

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(border_color)
        spine.set_linewidth(0.95)


def plot_matrix(cells: pd.DataFrame) -> None:
    """Plot a compact, publication-style bubble matrix."""

    sns.set_theme(
        context="paper",
        style="white",
        font_scale=1.0,
        rc={
            "font.family": "sans-serif",
            "axes.titlesize": 16,
            "axes.labelsize": AXIS_LABEL_FONT_SIZE,
            "xtick.labelsize": X_TICK_FONT_SIZE,
            "ytick.labelsize": Y_TICK_FONT_SIZE,
        },
    )

    cells = add_sizes(cells)

    populated = cells[
        cells["evaluation_units"] > 0
    ].copy()

    empty = cells[
        cells["evaluation_units"] == 0
    ].copy()

    bubble_face = "#DCEAF3"
    bubble_edge = "#739DB8"
    bubble_text = "#294A5E"

    empty_face = "#F7F9FA"
    empty_edge = "#D7DEE3"

    tick_color = "#30383D"
    label_color = "#263238"

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        facecolor="white",
    )

    draw_grid(ax)

    if not empty.empty:
        ax.scatter(
            empty["x"],
            empty["y"],
            s=EMPTY_MARKER_AREA,
            marker="o",
            facecolors=empty_face,
            edgecolors=empty_edge,
            linewidths=0.60,
            zorder=1,
        )

    if not populated.empty:
        ax.scatter(
            populated["x"],
            populated["y"],
            s=populated["bubble_area"],
            marker="o",
            facecolors=bubble_face,
            edgecolors=bubble_edge,
            linewidths=1.15,
            alpha=0.96,
            zorder=2,
        )

        for row in populated.itertuples(index=False):
            ax.text(
                row.x,
                row.y,
                str(int(row.evaluation_units)),
                ha="center",
                va="center",
                fontsize=CELL_COUNT_FONT_SIZE,
                fontweight="bold",
                color=bubble_text,
                zorder=3,
            )

    ax.set_xticks(
        np.arange(len(ACTIVITY_ORDER)) + 0.5
    )

    ax.set_xticklabels(
        [
            ACTIVITY_DISPLAY_LABELS[label]
            for label in ACTIVITY_ORDER
        ],
        rotation=45,
        ha="right",
        va="top",
        rotation_mode="anchor",
        color=tick_color,
        fontsize=X_TICK_FONT_SIZE,
        fontweight="semibold",
        linespacing=1.05,
    )

    ax.set_yticks(
        np.arange(len(SPECIALTY_ORDER)) + 0.5
    )

    ax.set_yticklabels(
        SPECIALTY_ORDER,
        color=tick_color,
        fontsize=Y_TICK_FONT_SIZE,
        fontweight="semibold",
    )

    ax.tick_params(
        axis="x",
        which="both",
        length=0,
        pad=10,
    )

    ax.tick_params(
        axis="y",
        which="both",
        length=0,
        pad=9,
    )

    ax.set_xlabel(
        "Educational activity",
        color=label_color,
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight="bold",
        labelpad=15,
    )

    ax.set_ylabel(
        "Clinical specialty",
        color=label_color,
        fontsize=AXIS_LABEL_FONT_SIZE,
        fontweight="bold",
        labelpad=16,
    )

    # Larger left margin accommodates enlarged specialty labels.
    # The axes box aspect controls the cell width independently.
    fig.subplots_adjust(
        left=0.225,
        right=0.988,
        top=0.982,
        bottom=0.215,
    )

    png_path = (
        OUTPUT_DIR
        / "fig3_panel_c_specialty_activity_bubble_matrix.png"
    )

    pdf_path = (
        OUTPUT_DIR
        / "fig3_panel_c_specialty_activity_bubble_matrix.pdf"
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

    plt.close(fig)


def main() -> None:
    records = load_jsonl(INPUT_PATH)

    assignments, cells = build_assignments(records)

    assignments.to_csv(
        OUTPUT_DIR
        / "fig3_panel_c_specialty_activity_unit_assignments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    cells.to_csv(
        OUTPUT_DIR
        / "fig3_panel_c_specialty_activity_bubble_matrix_data.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_matrix(cells)

    print(f"Input: {INPUT_PATH}")
    print(
        "Evaluation units represented: "
        f"{assignments['unit_id'].nunique()}"
    )
    print(
        "Specialty-activity assignments: "
        f"{len(assignments)}"
    )
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()