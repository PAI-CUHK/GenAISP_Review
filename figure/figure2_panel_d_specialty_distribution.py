#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


FULL_RESULTS_ROOT = Path(
    "/media/disk1/huiziyu/AIPatientReview/AIPatientReview_Server/"
    "LabelResults/Full"
)

COMBINED_RUN_DIR = (
    FULL_RESULTS_ROOT
    / "combined_automatic_manual_extractions"
    / "latest"
)

SERVER_RQ1 = COMBINED_RUN_DIR / "jsonl/combined_rq1_rq3.jsonl"
PILOT_RQ1 = Path("/mnt/data/rq1_rq3_extractions(3).jsonl")
RQ1_PATH = SERVER_RQ1 if SERVER_RQ1.exists() else PILOT_RQ1

SERVER_OUTPUT_DIR = COMBINED_RUN_DIR / "Figures/Figure1_Landscape"
PILOT_OUTPUT_DIR = Path("/mnt/data/Figure1_Separate_Panels/preview_outputs")

OUTPUT_DIR = SERVER_OUTPUT_DIR if COMBINED_RUN_DIR.exists() else PILOT_OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 300

# Same physical size as panel C
FIGURE_SIZE = (8.0, 10.0)

TEXT_COLOR = "#1F2933"
LINE_COLOR = "#9BB7C8"
DOT_COLOR = "#4F88A8"
GRID_COLOR = "#D9E3EA"


SPECIALTY_GROUP_RULES = [
    ("General medicine / unspecified",
     r"general|unspecified|primary care|family medicine|internal medicine"),
    ("Psychiatry and mental health",
     r"psychi|mental health|behavioral"),
    ("Emergency and acute care",
     r"emergency|intensive care|critical care|acute"),
    ("Surgery and perioperative care",
     r"surgery|surgical|anesthesia|perioperative|orthopedic"),
    ("Neurology and neuroscience",
     r"neurolog|neuro"),
    ("Cardiovascular medicine",
     r"cardio|heart|coronary"),
    ("Pediatrics",
     r"pediatric|paediatric|child"),
    ("Obstetrics and gynecology",
     r"obstetric|gynec"),
    ("Dentistry and oral health",
     r"dent|oral|endodont|odont"),
    ("Ophthalmology and vision",
     r"ophthalm|ocular|optometry"),
    ("Respiratory medicine",
     r"respirat|pulmon"),
    ("Renal medicine",
     r"nephro|renal"),
    ("Endocrine and metabolic medicine",
     r"endocr|diabetes|obesity"),
    ("Rheumatology and immunology",
     r"rheumat|immun"),
    ("Oncology",
     r"oncology|cancer"),
    ("Other specialties",
     r".*")
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            obj = json.loads(line)

            if isinstance(obj.get("payload"), dict):
                obj = obj["payload"]

            records.append(obj)

    return records


def normalize_specialty(text: str) -> str:
    text = text.lower().replace("_", " ")

    for label, pattern in SPECIALTY_GROUP_RULES:
        if re.search(pattern, text):
            return label

    return "Other specialties"


def extract_specialties(landscape: dict[str, Any]) -> list[str]:
    values = []

    for x in landscape.get("specialty_detailed", []) or []:
        values.append(str(x))

    other = landscape.get("specialty_other_specify")

    if isinstance(other, str):
        values.extend(
            [
                x.strip()
                for x in re.split(";|,", other)
                if x.strip()
            ]
        )

    values.extend(
        [str(x) for x in landscape.get("specialty_broad", []) or []]
    )

    if not values:
        values = ["Other specialties"]

    return list({normalize_specialty(x) for x in values})


def main():
    records = load_jsonl(RQ1_PATH)
    counter = Counter()

    for record in records:
        for unit in record.get("study_units", []) or []:
            landscape = unit.get("rq1_landscape", {}) or {}

            for specialty in extract_specialties(landscape):
                counter[specialty] += 1

    df = pd.DataFrame(
        {
            "specialty": list(counter.keys()),
            "evaluation_units": list(counter.values())
        }
    )

    df = df[
        (df["evaluation_units"] >= 3)
        &
        (df["specialty"] != "Other specialties")
    ].copy()

    df = df.sort_values(
        "evaluation_units",
        ascending=False
    ).reset_index(drop=True)

    df.to_csv(
        OUTPUT_DIR / "fig1_panel_e_specialty_lollipop_data.csv",
        index=False,
        encoding="utf-8-sig"
    )

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        facecolor="white"
    )

    y = range(len(df))

    ax.hlines(
        y=y,
        xmin=0,
        xmax=df["evaluation_units"],
        color=LINE_COLOR,
        linewidth=2.1,
        alpha=0.82,
        zorder=1
    )

    ax.scatter(
        df["evaluation_units"],
        y,
        s=135,
        color=DOT_COLOR,
        edgecolor="white",
        linewidth=1.2,
        zorder=3
    )

    for yi, value in zip(y, df["evaluation_units"]):
        ax.text(
            value + 3.0,
            yi + 0.12,
            str(int(value)),
            va="center",
            ha="left",
            fontsize=14,
            fontweight="bold",
            color=TEXT_COLOR
        )

    ax.set_yticks(list(y))
    ax.set_yticklabels(
        df["specialty"],
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_COLOR
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Number of evaluation units",
        fontsize=15.5,
        fontweight="bold",
        color=TEXT_COLOR,
        labelpad=12
    )

    ax.set_ylabel("")

    ax.tick_params(
        axis="y",
        length=0,
        pad=7
    )

    ax.tick_params(
        axis="x",
        labelsize=13.5,
        colors=TEXT_COLOR
    )

    ax.grid(
        axis="x",
        linestyle=":",
        linewidth=1,
        color=GRID_COLOR
    )
    ax.grid(axis="y", visible=False)

    ax.set_xlim(0, df["evaluation_units"].max() * 1.22)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#9AA7B1")

    plt.subplots_adjust(
        left=0.47,
        right=0.97,
        top=0.985,
        bottom=0.10
    )

    fig.savefig(
        OUTPUT_DIR / "fig1_panel_e_specialty_lollipop.png",
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    fig.savefig(
        OUTPUT_DIR / "fig1_panel_e_specialty_lollipop.pdf",
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Finished")
    print(f"Input: {RQ1_PATH}")
    print(f"Output: {OUTPUT_DIR}")
    print(df)


if __name__ == "__main__":
    main()