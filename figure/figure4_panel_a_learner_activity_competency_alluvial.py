#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch, Rectangle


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

SERVER_OUTPUT_DIR = COMBINED_RUN_DIR / "Figures/Figure3_Educational_Applications"
LOCAL_OUTPUT_DIR = Path("/mnt/data/Figure3_Separate_Panels/preview_outputs")
OUTPUT_DIR = SERVER_OUTPUT_DIR if COMBINED_RUN_DIR.exists() else LOCAL_OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300

# Choose "profession" or "learner_stage" for the leftmost alluvial level.
FIRST_LEVEL = "profession"

MAIN_SOURCE_LIMIT = 6
MAIN_ACTIVITY_LIMIT = 8
MAIN_COMPETENCY_LIMIT = 8

NODE_GAP = 0.018
NODE_WIDTH = 0.022
LAYER_X = [0.08, 0.49, 0.90]

# Node colors:
# - profession/learner-stage nodes: neutral gray
# - educational-activity nodes: activity-specific colors
# - targeted-competency nodes: neutral gray
#
# This prevents competency labels that exactly match activity labels, such as
# "Clinical reasoning", from inheriting the activity color.
SOURCE_NODE_COLOR = "#C7CDD4"
COMPETENCY_NODE_COLOR = "#C7CDD4"

PROFESSION_LABELS = {
    "medicine": "Medicine",
    "nursing": "Nursing",
    "dentistry_or_oral_health": "Dentistry/oral health",
    "pharmacy": "Pharmacy",
    "allied_health": "Allied health",
    "psychology_or_behavioral_health": "Psychology/behavioral health",
    "psychology_behavioral_or_mental_health": "Psychology/behavioral health",
    "emergency_medical_services": "Emergency medical services",
    "interprofessional": "Interprofessional",
    "other": "Other/unclear",
    "unclear": "Other/unclear",
}

LEARNER_STAGE_LABELS = {
    "prelicensure": "Prelicensure",
    "postgraduate_training": "Postgraduate training",
    "qualified_professional": "Qualified professionals",
    "faculty_or_educator": "Faculty/educators",
    "mixed": "Mixed/unclear",
    "unclear": "Mixed/unclear",
}

ACTIVITY_MAP = {
    "history_taking": "History taking",
    "symptom_elicitation": "History taking",
    "review_of_systems": "History taking",
    "psychiatric_interview": "Psychiatric interview",
    "communication_practice": "Communication practice",
    "breaking_bad_news": "Communication practice",
    "rapport_building": "Rapport and empathy",
    "empathy_practice": "Rapport and empathy",
    "patient_education": "Counseling and patient education",
    "medication_counseling": "Counseling and patient education",
    "lifestyle_counseling": "Counseling and patient education",
    "motivational_interviewing": "Counseling and patient education",
    "shared_decision_making": "Counseling and patient education",
    "problem_representation": "Clinical reasoning",
    "investigation_selection": "Clinical reasoning",
    "differential_diagnosis": "Differential diagnosis",
    "diagnostic_decision": "Differential diagnosis",
    "management_planning": "Management planning",
    "triage": "Triage/emergency response",
    "emergency_response": "Triage/emergency response",
    "clinical_documentation": "Documentation/handover",
    "handover": "Documentation/handover",
    "osce_practice": "OSCE practice",
    "feedback": "Assessment and feedback",
    "formative_assessment": "Assessment and feedback",
    "summative_assessment": "Assessment and feedback",
    "reflective_practice": "Reflection practice",
    "interprofessional_teamwork": "Interprofessional teamwork",
    "other": "Other activity",
}

ACTIVITY_BROAD_FALLBACK = {
    "clinical_interview_and_data_gathering": "History taking",
    "communication_and_relationship_building": "Communication practice",
    "counseling_and_patient_education": "Counseling and patient education",
    "clinical_reasoning_and_decision_making": "Clinical reasoning",
    "acute_care_and_triage": "Triage/emergency response",
    "documentation_and_handover": "Documentation/handover",
    "assessment_and_feedback": "Assessment and feedback",
    "interprofessional_teamwork": "Interprofessional teamwork",
    "other": "Other activity",
}

COMPETENCY_LABELS = {
    "information_gathering": "Information gathering",
    "communication": "Communication",
    "empathy_and_professionalism": "Empathy/professionalism",
    "counseling_and_education": "Counseling/education",
    "clinical_reasoning": "Clinical reasoning",
    "diagnosis": "Diagnosis",
    "management_planning": "Management planning",
    "emergency_or_triage": "Triage",
    "documentation_or_handover": "Documentation",
    "reflection_or_self_regulated_learning": "Reflection/self-regulated learning",
    "digital_or_ai_literacy": "AI literacy",
    "assessment_performance": "Assessment performance",
    "interprofessional_teamwork": "Interprofessional teamwork",
    "cultural_or_linguistic_competence": "Cultural/linguistic competence",
    "other": "Other competency",
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"RQ1/RQ3 JSONL was not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            value = json.loads(line)
            if isinstance(value, dict) and isinstance(value.get("payload"), dict):
                value = value["payload"]
            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object at {path}:{line_number}, "
                    f"found {type(value).__name__}."
                )
            records.append(value)
    return records


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def evaluation_unit_key(record: dict[str, Any], unit: dict[str, Any]) -> str:
    return "|".join(
        [
            str(record.get("paper_id", "")),
            str(unit.get("study_id", "")),
            str(unit.get("system_id", "")),
            str(unit.get("evaluation_id", "")),
        ]
    )


def source_categories(landscape: dict[str, Any]) -> list[str]:
    if FIRST_LEVEL == "learner_stage":
        raw = [str(v) for v in ensure_list(landscape.get("learner_stage_broad"))]
        labels = {LEARNER_STAGE_LABELS.get(v, "Mixed/unclear") for v in raw}
        return sorted(labels or {"Mixed/unclear"})

    raw = [str(v) for v in ensure_list(landscape.get("profession_broad"))]
    substantive = [v for v in raw if v not in {"", "unclear", "other"}]
    if "interprofessional" in raw or len(set(substantive)) > 1:
        return ["Interprofessional"]
    labels = {PROFESSION_LABELS.get(v, "Other/unclear") for v in raw}
    return sorted(labels or {"Other/unclear"})


def map_activity(value: Any) -> str | None:
    text = str(value or "").strip()
    return ACTIVITY_MAP.get(text)


def map_competency(value: Any) -> str | None:
    text = str(value or "").strip()
    return COMPETENCY_LABELS.get(text)


def activity_competency_pairs(rq3: dict[str, Any]) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()

    for link in rq3.get("activity_competency_links", []) or []:
        activity = map_activity(link.get("activity"))
        if not activity:
            continue
        for competency_raw in ensure_list(link.get("targeted_competencies")):
            competency = map_competency(competency_raw)
            if competency:
                pairs.add((activity, competency))

    if pairs:
        return sorted(pairs)

    activities = {
        mapped
        for value in ensure_list(rq3.get("educational_activity_detailed"))
        if (mapped := map_activity(value))
    }
    if not activities:
        activities = {
            ACTIVITY_BROAD_FALLBACK.get(str(value))
            for value in ensure_list(rq3.get("educational_activity_broad"))
        }
        activities.discard(None)

    competencies = {
        mapped
        for value in ensure_list(rq3.get("targeted_competency_broad"))
        if (mapped := map_competency(value))
    }

    return sorted((activity, competency) for activity in activities for competency in competencies)


def build_paths(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for record in records:
        for unit in record.get("study_units", []) or []:
            landscape = unit.get("rq1_landscape", {}) or {}
            rq3 = unit.get("rq3_educational_targets", {}) or {}
            sources = source_categories(landscape)
            pairs = activity_competency_pairs(rq3)
            if not sources or not pairs:
                continue

            triples = sorted({(source, activity, competency) for source in sources for activity, competency in pairs})
            weight = 1.0 / len(triples)
            unit_id = evaluation_unit_key(record, unit)

            for source, activity, competency in triples:
                rows.append(
                    {
                        "unit_id": unit_id,
                        "paper_id": str(record.get("paper_id", "")),
                        "source": source,
                        "activity": activity,
                        "competency": competency,
                        "weight": weight,
                    }
                )

    paths = pd.DataFrame(rows)
    if paths.empty:
        raise RuntimeError("No learner-activity-competency paths could be derived.")
    return paths


def top_categories(paths: pd.DataFrame, column: str, limit: int) -> list[str]:
    totals = paths.groupby(column)["weight"].sum().sort_values(ascending=False)
    return list(totals.head(limit).index)


def collapse_for_main(paths: pd.DataFrame) -> pd.DataFrame:
    output = paths.copy()
    top_source = set(top_categories(output, "source", MAIN_SOURCE_LIMIT))
    top_activity = set(top_categories(output, "activity", MAIN_ACTIVITY_LIMIT))
    top_competency = set(top_categories(output, "competency", MAIN_COMPETENCY_LIMIT))

    output["source"] = output["source"].where(output["source"].isin(top_source), "Other profession/stage")
    output["activity"] = output["activity"].where(output["activity"].isin(top_activity), "Other activity")
    output["competency"] = output["competency"].where(output["competency"].isin(top_competency), "Other competency")

    output = (
        output.groupby(["unit_id", "paper_id", "source", "activity", "competency"], as_index=False)["weight"]
        .sum()
    )
    return output


def node_order(paths: pd.DataFrame, column: str) -> list[str]:
    totals = paths.groupby(column)["weight"].sum().sort_values(ascending=False)
    return list(totals.index)


def compute_nodes(paths: pd.DataFrame) -> tuple[dict[tuple[int, str], dict[str, float]], pd.DataFrame]:
    layer_columns = ["source", "activity", "competency"]
    nodes: dict[tuple[int, str], dict[str, float]] = {}
    audit_rows: list[dict[str, Any]] = []

    total_flow = float(paths["weight"].sum())

    for layer, column in enumerate(layer_columns):
        order = node_order(paths, column)
        totals = paths.groupby(column)["weight"].sum().to_dict()
        n = len(order)
        available = 1.0 - NODE_GAP * max(0, n - 1)
        scale = available / total_flow if total_flow > 0 else 1.0
        cursor = 0.0

        for label in order:
            height = float(totals[label]) * scale
            unique_units = int(paths.loc[paths[column] == label, "unit_id"].nunique())
            nodes[(layer, label)] = {
                "x": LAYER_X[layer],
                "y0": cursor,
                "y1": cursor + height,
                "height": height,
                "flow": float(totals[label]),
                "unique_units": unique_units,
                "scale": scale,
            }
            audit_rows.append(
                {
                    "layer": layer,
                    "layer_name": column,
                    "label": label,
                    "weighted_flow": float(totals[label]),
                    "unique_evaluation_units": unique_units,
                    "y0": cursor,
                    "y1": cursor + height,
                }
            )
            cursor += height + NODE_GAP

    return nodes, pd.DataFrame(audit_rows)


def ribbon_path(x0: float, x1: float, y0a: float, y0b: float, y1a: float, y1b: float) -> MplPath:
    curve = (x1 - x0) * 0.42
    vertices = [
        (x0, y0a),
        (x0 + curve, y0a),
        (x1 - curve, y1a),
        (x1, y1a),
        (x1, y1b),
        (x1 - curve, y1b),
        (x0 + curve, y0b),
        (x0, y0b),
        (x0, y0a),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    return MplPath(vertices, codes)


def draw_link_layer(
    ax: plt.Axes,
    paths: pd.DataFrame,
    nodes: dict[tuple[int, str], dict[str, float]],
    left_layer: int,
    left_column: str,
    right_layer: int,
    right_column: str,
    color_lookup: dict[str, Any],
) -> None:
    flows = (
        paths.groupby([left_column, right_column], as_index=False)["weight"]
        .sum()
    )

    left_order = {label: i for i, label in enumerate(node_order(paths, left_column))}
    right_order = {label: i for i, label in enumerate(node_order(paths, right_column))}
    flows = flows.sort_values(
        by=[left_column, right_column],
        key=lambda series: series.map(left_order if series.name == left_column else right_order),
    )

    left_cursor = {label: nodes[(left_layer, label)]["y0"] for label in left_order}
    right_cursor = {label: nodes[(right_layer, label)]["y0"] for label in right_order}

    for row in flows.itertuples(index=False):
        left_label = getattr(row, left_column)
        right_label = getattr(row, right_column)
        weight = float(row.weight)
        left_node = nodes[(left_layer, left_label)]
        right_node = nodes[(right_layer, right_label)]
        left_height = weight * left_node["scale"]
        right_height = weight * right_node["scale"]

        y0a = left_cursor[left_label]
        y0b = y0a + left_height
        y1a = right_cursor[right_label]
        y1b = y1a + right_height
        left_cursor[left_label] = y0b
        right_cursor[right_label] = y1b

        path = ribbon_path(
            left_node["x"] + NODE_WIDTH,
            right_node["x"],
            y0a,
            y0b,
            y1a,
            y1b,
        )
        color_key = right_label if right_column == "activity" else left_label
        patch = PathPatch(
            path,
            facecolor=color_lookup[color_key],
            edgecolor="none",
            alpha=0.34,
            zorder=1,
        )
        ax.add_patch(patch)


def draw_alluvial(paths: pd.DataFrame, output_stem: str, title_suffix: str) -> None:
    nodes, node_audit = compute_nodes(paths)

    activity_order = node_order(paths, "activity")
    cmap = plt.get_cmap("tab20")
    activity_colors = {
        label: cmap(i % cmap.N)
        for i, label in enumerate(activity_order)
    }

    fig, ax = plt.subplots(figsize=(16.2, 10.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(1.03, -0.03)
    ax.axis("off")

    draw_link_layer(
        ax,
        paths,
        nodes,
        0,
        "source",
        1,
        "activity",
        activity_colors,
    )
    draw_link_layer(
        ax,
        paths,
        nodes,
        1,
        "activity",
        2,
        "competency",
        activity_colors,
    )

    layer_names = [
        "Profession" if FIRST_LEVEL == "profession" else "Learner stage",
        "Educational activity",
        "Targeted competency",
    ]

    for layer, layer_name in enumerate(layer_names):
        ax.text(
            LAYER_X[layer] + NODE_WIDTH / 2,
            -0.018,
            layer_name,
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold",
        )

    for (layer, label), node in nodes.items():
        # Only the middle educational-activity layer uses activity-specific
        # colors. The left and right layers remain neutral.
        if layer == 0:
            color = SOURCE_NODE_COLOR
        elif layer == 1:
            color = activity_colors.get(label, "#AEB6BF")
        else:
            color = COMPETENCY_NODE_COLOR

        ax.add_patch(
            Rectangle(
                (node["x"], node["y0"]),
                NODE_WIDTH,
                node["height"],
                facecolor=color,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
        )

        if layer == 0:
            x_text, ha = node["x"] - 0.010, "right"
        elif layer == 1:
            x_text, ha = node["x"] + NODE_WIDTH / 2, "center"
        else:
            x_text, ha = node["x"] + NODE_WIDTH + 0.010, "left"

        ax.text(
            x_text,
            (node["y0"] + node["y1"]) / 2,
            f"{label}(n={int(node['unique_units'])})",
            ha=ha,
            va="center",
            fontsize=15,
            zorder=4,
        )

    # fig.suptitle(
    #     f"Learner-to-activity-to-competency alignment{title_suffix}",
    #     fontsize=18,
    #     fontweight="bold",
    #     y=0.985,
    # )
    # fig.text(
    #     0.5,
    #     0.018,
    #     (
    #         "Ribbon widths use fractional evaluation-unit weighting so each evaluation unit contributes total weight 1. "
    #         "Node labels show unique evaluation-unit counts. Categories are non-mutually exclusive."
    #     ),
    #     ha="center",
    #     va="bottom",
    #     fontsize=9,
    # )

    fig.tight_layout(rect=(0.01, 0.045, 0.99, 0.955))
    fig.savefig(OUTPUT_DIR / f"{output_stem}.png", dpi=DPI, bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{output_stem}.pdf", bbox_inches="tight")
    plt.close(fig)

    paths.to_csv(OUTPUT_DIR / f"{output_stem.replace('learner_activity_competency_alluvial', 'alluvial_paths')}.csv", index=False, encoding="utf-8-sig")
    node_audit.to_csv(OUTPUT_DIR / f"{output_stem.replace('learner_activity_competency_alluvial', 'alluvial_nodes')}.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    records = load_jsonl(INPUT_PATH)
    full_paths = build_paths(records)
    main_paths = collapse_for_main(full_paths)

    draw_alluvial(
        main_paths,
        "fig3_panel_a_learner_activity_competency_alluvial_main",
        " — most frequent categories",
    )
    draw_alluvial(
        full_paths,
        "fig3_panel_a_learner_activity_competency_alluvial_supplement",
        " — full category set",
    )

    print(f"Input: {INPUT_PATH}")
    print(f"Evaluation units represented: {full_paths['unit_id'].nunique()}")
    print(f"Main paths: {len(main_paths)}")
    print(f"Supplement paths: {len(full_paths)}")
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
