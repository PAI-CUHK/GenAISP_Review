from __future__ import annotations

import json
import os
import re
import textwrap
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from countryinfo import CountryInfo
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from shapely.geometry import shape
from shapely.ops import unary_union



FULL_RESULTS_ROOT = Path(os.environ.get("AIPATIENT_FULL_ROOT", "/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/AIPatientReview_Server/LabelResults/Full"))

COMBINED_RUN_DIR = (
    FULL_RESULTS_ROOT
    / "combined_automatic_manual_extractions"
    / "latest"
)

RQ4_ENRICHED_PATH = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "figure_filtered"
    / "combined_rq4_with_publication_dates.jsonl"
)

RQ4_ORIGINAL_PATH = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "figure_filtered"
    / "combined_rq4.jsonl"
)

RQ4_PATH = (
    RQ4_ENRICHED_PATH
    if RQ4_ENRICHED_PATH.exists()
    else RQ4_ORIGINAL_PATH
)

RQ1_PATH = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "figure_filtered"
    / "combined_rq1_rq3.jsonl"
)

COUNTRY_RESOLUTION_CSV = (
    COMBINED_RUN_DIR
    / "CountryResolution"
    / "country_resolution.csv"
)

OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures_Revised_7Excluded"
    / "Figure1_Landscape"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PNG = (
    OUTPUT_DIR
    / "fig1_combined_four_panel_from_scratch_2x2.png"
)

OUTPUT_PDF = (
    OUTPUT_DIR
    / "fig1_combined_four_panel_from_scratch_2x2.pdf"
)



DPI = 300
FIGURE_SIZE = (18.0, 12.2)


PANEL_A_POSITION = [0.065, 0.620, 0.360, 0.285]
PANEL_B_POSITION = [0.495, 0.620, 0.435, 0.285]

PANEL_C_POSITION = [0.1, 0.080, 0.352, 0.395]
PANEL_D_POSITION = [0.575, 0.080, 0.400, 0.395]

TOP_PANEL_LABEL_Y = PANEL_A_POSITION[1] + PANEL_A_POSITION[3] + 0.010
BOTTOM_PANEL_LABEL_Y = PANEL_C_POSITION[1] + PANEL_C_POSITION[3] + 0.010

LEFT_PANEL_LABEL_X = PANEL_A_POSITION[0] - 0.026
RIGHT_PANEL_LABEL_X = PANEL_B_POSITION[0] - 0.026

PANEL_LABEL_SIZE = 24
PANEL_LABEL_WEIGHT = "bold"

TOP_ROW_AXIS_LABEL_Y = 0.550
TOP_ROW_AXIS_LABEL_SIZE = 13.0



FONT_FAMILY = "DejaVu Sans"
TEXT_COLOR = "#20242B"
AXIS_COLOR = "#9AA7B1"
GRID_COLOR = "#D9E3EA"

SEARCH_END_DATE = date(2026, 6, 1)

MANUAL_YEAR_PANEL_ADJUSTMENTS = {2024: 1}
MANUAL_YEAR_PANEL_CATEGORY = "Observational or qualitative"

SHOW_GENAI_MARKER = True
GENAI_MARKER_YEAR = 2022.5

plt.rcParams.update(
    {
        "font.family": FONT_FAMILY,
        "font.size": 11.2,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "axes.edgecolor": AXIS_COLOR,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)



def load_jsonl(
    path: Path,
) -> list[dict[str, Any]]:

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
                    f"Invalid JSON at "
                    f"{path}:{line_number}: {exc}"
                ) from exc

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected a JSON object at "
                    f"{path}:{line_number}."
                )

            payload = value.get("payload")

            if isinstance(payload, dict):
                value = payload

            records.append(value)

    return records


def get_payload(
    record: dict[str, Any],
) -> dict[str, Any]:

    payload = record.get("payload")

    if isinstance(payload, dict):
        return payload

    return record


def add_figure_panel_label(
    fig: plt.Figure,
    x: float,
    y: float,
    label: str,
) -> None:

    fig.text(
        x,
        y,
        label,
        ha="left",
        va="bottom",
        fontsize=PANEL_LABEL_SIZE,
        fontweight=PANEL_LABEL_WEIGHT,
        color="black",
    )



CATEGORY_ORDER = [
    "Development/descriptive",
    "Validation/reliability",
    "Feasibility/usability",
    "Observational or qualitative",
    "Nonrandomized comparative",
    "Randomized controlled",
]

CATEGORY_PRIORITY = {
    "Development/descriptive": 0,
    "Validation/reliability": 1,
    "Feasibility/usability": 2,
    "Observational or qualitative": 3,
    "Nonrandomized comparative": 4,
    "Randomized controlled": 5,
}

CATEGORY_COLORS = {
    "Development/descriptive": "#B8C4CE",
    "Validation/reliability": "#6BAED6",
    "Feasibility/usability": "#74C69D",
    "Observational or qualitative": "#F4A261",
    "Nonrandomized comparative": "#9B72CF",
    "Randomized controlled": "#D1495B",
}


def classify_evaluation_unit(
    unit: dict[str, Any],
) -> str:

    design = (
        unit.get(
            "evaluation_design",
            {},
        )
        or {}
    )

    summary = (
        unit.get(
            "educational_effectiveness_summary",
            {},
        )
        or {}
    )

    overall = str(
        design.get(
            "overall_design_broad",
            "",
        )
        or ""
    )

    primary = str(
        design.get(
            "primary_quantitative_design",
            "",
        )
        or ""
    )

    maturity = str(
        summary.get(
            "evidence_maturity",
            "",
        )
        or ""
    )

    if (
        overall == "randomized_parallel_controlled"
        or primary == "randomized_parallel_controlled"
    ):
        return "Randomized controlled"

    if (
        overall == "nonrandomized_comparative"
        or primary
        in {
            "nonrandomized_controlled",
            "nonrandomized_comparative",
            "pre_post_with_nonrandomized_control",
            "historical_control",
            "quasi_experimental",
        }
    ):
        return "Nonrandomized comparative"

    if (
        overall
        in {
            "mixed_methods",
            "qualitative_only",
            "observational_descriptive",
        }
        or primary
        in {
            "single_group_pre_post",
            "single_group_post_only",
            "cross_sectional_descriptive",
            "survey_only",
        }
    ):
        return "Observational or qualitative"

    if (
        overall == "feasibility_or_usability"
        or maturity
        == "feasibility_usability_or_acceptability"
    ):
        return "Feasibility/usability"

    if (
        primary == "technical_benchmark"
        or maturity
        in {
            "technical_or_response_quality_testing",
            "validation_or_reliability_testing",
        }
    ):
        return "Validation/reliability"

    return "Development/descriptive"


def classify_article(
    payload: dict[str, Any],
) -> str:

    categories = [
        classify_evaluation_unit(unit)
        for unit in (
            payload.get(
                "study_units",
                [],
            )
            or []
        )
        if isinstance(unit, dict)
    ]

    if not categories:
        return "Development/descriptive"

    return max(
        categories,
        key=lambda category: CATEGORY_PRIORITY[category],
    )


def build_publication_data(
    records: list[dict[str, Any]],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    list[int],
]:

    included_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    for record_number, record in enumerate(
        records,
        start=1,
    ):
        payload = get_payload(record)

        article = (
            payload.get(
                "article",
                {},
            )
            or {}
        )

        paper_id = (
            payload.get("paper_id")
            or record.get("merge_record_id")
            or f"record_{record_number:06d}"
        )

        year = article.get(
            "publication_year_exact"
        )

        if not isinstance(year, int):
            year = article.get(
                "publication_year"
            )

        if not isinstance(year, int):
            excluded_rows.append(
                {
                    "record_number": record_number,
                    "paper_id": paper_id,
                    "title": article.get("title"),
                    "doi": article.get("doi"),
                    "reason": (
                        "publication_year_missing_or_invalid"
                    ),
                }
            )
            continue

        included_rows.append(
            {
                "record_number": record_number,
                "paper_id": paper_id,
                "title": article.get("title"),
                "doi": article.get("doi"),
                "publication_year": year,
                "design_category": (
                    classify_article(payload)
                ),
            }
        )

    article_df = pd.DataFrame(
        included_rows
    )

    excluded_df = pd.DataFrame(
        excluded_rows
    )

    if article_df.empty:
        raise RuntimeError(
            "No articles with valid publication years "
            "were found."
        )

    years = list(
        range(
            int(
                article_df[
                    "publication_year"
                ].min()
            ),
            int(
                article_df[
                    "publication_year"
                ].max()
            )
            + 1,
        )
    )

    counts = (
        article_df
        .groupby(
            [
                "publication_year",
                "design_category",
            ],
            observed=False,
        )
        .size()
        .unstack(
            fill_value=0
        )
        .reindex(
            index=years,
            columns=CATEGORY_ORDER,
            fill_value=0,
        )
    )

    counts.index.name = (
        "publication_year"
    )

    if MANUAL_YEAR_PANEL_CATEGORY not in counts.columns:
        raise ValueError(
            f"Manual Year-panel category {MANUAL_YEAR_PANEL_CATEGORY!r} "
            "is not present in the plotting table."
        )
    for target_year, amount in MANUAL_YEAR_PANEL_ADJUSTMENTS.items():
        if target_year not in counts.index:
            raise ValueError(
                f"Manual Year-panel adjustment targets {target_year}, "
                "which is not represented in the source-data year range. "
                "Review the new corpus before applying this correction."
            )
        if not isinstance(amount, int) or amount < 0:
            raise ValueError("Manual Year-panel adjustment must be a nonnegative integer")
        counts.loc[target_year, MANUAL_YEAR_PANEL_CATEGORY] += amount

    return (
        article_df,
        excluded_df,
        counts,
        years,
    )


def draw_publication_panel(
    ax: plt.Axes,
    counts: pd.DataFrame,
    years: list[int],
) -> None:

    totals = (
        counts
        .sum(axis=1)
        .astype(int)
    )

    x = np.arange(
        len(years),
        dtype=float,
    )

    bottoms = np.zeros(
        len(years),
        dtype=float,
    )

    for category in CATEGORY_ORDER:
        values = (
            counts[category]
            .to_numpy(
                dtype=float
            )
        )

        ax.bar(
            x,
            values,
            bottom=bottoms,
            width=0.82,
            color=CATEGORY_COLORS[category],
            edgecolor="white",
            linewidth=0.7,
            label=category,
            zorder=3,
        )

        bottoms += values


    total_offset = max(
        0.45,
        float(totals.max()) * 0.018,
    )

    for xpos, total in zip(
        x,
        totals,
    ):
        if total <= 0:
            continue

        ax.text(
            xpos,
            float(total) + total_offset,
            str(int(total)),
            ha="center",
            va="bottom",
            fontsize=10.8,
            fontweight="bold",
            color="#2F3542",
            clip_on=False,
        )

    tick_labels = [
        (
            f"{year}\n(partial)"
            if year
            == SEARCH_END_DATE.year
            else str(year)
        )
        for year in years
    ]

    ax.set_xticks(x)

    ax.set_xticklabels(
        tick_labels,
        fontsize=11.2,
    )

    ax.set_xlabel("")

    ax.set_ylabel(
        "Number of included articles",
        fontsize=14.0,
        fontweight="bold",
        labelpad=10,
    )

    ax.grid(
        axis="y",
        color="#D9E0E5",
        linewidth=0.8,
        alpha=0.75,
        zorder=0,
    )

    ax.grid(
        axis="x",
        visible=False,
    )

    ax.spines[
        "top"
    ].set_visible(False)

    ax.spines[
        "right"
    ].set_visible(False)

    ax.spines[
        "left"
    ].set_color(AXIS_COLOR)

    ax.spines[
        "bottom"
    ].set_color(AXIS_COLOR)

    ax.tick_params(
        axis="both",
        labelsize=11.2,
        width=0.9,
        length=4.5,
    )

    ymax = max(
        1.0,
        float(totals.max()) * 1.23,
    )

    ax.set_ylim(
        0,
        ymax,
    )

    ax.set_xlim(
        -0.65,
        len(years) - 0.35,
    )

    if (
        SHOW_GENAI_MARKER
        and years[0]
        <= GENAI_MARKER_YEAR
        <= years[-1] + 1
    ):
        marker_x = (
            GENAI_MARKER_YEAR
            - years[0]
        )

        ax.axvline(
            marker_x,
            color="#5C677D",
            linestyle=(0, (4, 3)),
            linewidth=1.25,
            zorder=2,
        )

        ax.text(
            marker_x - 0.24,
            ymax * 0.63,
            (
                "Wider public availability\n"
                "of generative AI systems"
            ),
            ha="center",
            va="top",
            multialignment="center",
            fontsize=10.2,
            color="#4A4E69",
            bbox={
                "boxstyle": (
                    "round,pad=0.20"
                ),
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.92,
            },
            zorder=5,
        )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(
            0.0,
            0.995,
        ),
        ncol=1,
        frameon=False,
        fontsize=8.8,
        handlelength=1.4,
        handletextpad=0.5,
        columnspacing=0.9,
        labelspacing=0.30,
        borderaxespad=0.0,
        alignment="left",
    )



INCLUDED_DECISIONS = {
    "include"
}

COLOR_MAP = "YlOrRd"
MAX_COUNTRY_LABELS = 15

BASE_MAP_COLOR = "#F1F1F1"
BASE_EDGE_COLOR = "white"
BASE_EDGE_WIDTH = 0.30

FILLED_EDGE_COLOR = "white"
FILLED_EDGE_WIDTH = 0.50

COMBINE_CHINA_TAIWAN_FOR_DISPLAY = True

CHINA_TAIWAN_CODES = {
    "CHN",
    "TWN",
}

CHINA_TAIWAN_LABEL = (
    "CHN + TWN"
)


def eligibility_decision(
    record: dict[str, Any],
) -> str:

    return str(
        (
            record.get(
                "eligibility",
                {},
            )
            or {}
        ).get(
            "decision",
            "",
        )
    ).strip().lower()


def participant_count(
    unit: dict[str, Any],
) -> int | None:

    flow = (
        unit.get(
            "participant_flow",
            {},
        )
        or {}
    )

    for key in (
        "participants_analyzed_unique",
        "participants_completed_unique",
        "participants_enrolled_unique",
    ):
        value = flow.get(key)

        if (
            isinstance(value, int)
            and value >= 0
        ):
            return value

    return None


def clean_iso3(
    value: Any,
) -> str | None:

    normalized = re.sub(
        r"[^A-Za-z]",
        "",
        str(value or ""),
    ).upper()

    if len(normalized) == 3:
        return normalized

    return None


def all_country_records() -> dict[
    str,
    dict[str, Any],
]:

    try:
        data = CountryInfo.all()

        if (
            isinstance(data, dict)
            and data
        ):
            return data

    except (
        TypeError,
        ValueError,
        AttributeError,
    ):
        pass

    try:
        from countryinfo import all_countries

        countries = all_countries()

        data: dict[
            str,
            dict[str, Any],
        ] = {}

        for country in countries:
            try:
                info = country.info()

            except Exception:
                continue

            if isinstance(info, dict):
                key = str(
                    info.get("name")
                    or len(data)
                ).lower()

                data[key] = info

        if data:
            return data

    except (
        ImportError,
        TypeError,
        ValueError,
        AttributeError,
    ):
        pass

    try:
        data = CountryInfo(
            "Singapore"
        ).all()

        if (
            isinstance(data, dict)
            and data
        ):
            return data

    except Exception as exc:
        raise RuntimeError(
            "Could not retrieve countryinfo "
            "country data."
        ) from exc

    raise RuntimeError(
        "countryinfo returned an empty "
        "country dataset."
    )


def country_geojson(
    info: dict[str, Any],
    iso3: str,
) -> dict[str, Any]:

    geojson = (
        info.get("geoJSON")
        or info.get("geo_json")
        or {}
    )

    if (
        isinstance(geojson, dict)
        and geojson.get("features")
    ):
        return geojson

    try:
        candidate = CountryInfo(
            iso3
        ).geo_json()

        if isinstance(candidate, dict):
            return candidate

    except Exception:
        pass

    return {}


def world_geodataframe() -> gpd.GeoDataFrame:

    rows: list[
        dict[str, Any]
    ] = []

    for _key, info in (
        all_country_records()
        .items()
    ):
        if not isinstance(info, dict):
            continue

        iso = (
            info.get("ISO")
            or info.get("iso")
            or {}
        )

        iso3 = clean_iso3(
            iso.get("alpha3")
            if isinstance(iso, dict)
            else None
        )

        if not iso3:
            continue

        features = (
            country_geojson(
                info,
                iso3,
            ).get(
                "features"
            )
            or []
        )

        geometries = []

        for feature in features:
            geometry_obj = (
                feature
                or {}
            ).get(
                "geometry"
            )

            if not geometry_obj:
                continue

            try:
                geometry = shape(
                    geometry_obj
                )

                if not geometry.is_valid:
                    geometry = (
                        geometry.buffer(0)
                    )

                if not geometry.is_empty:
                    geometries.append(
                        geometry
                    )

            except Exception:
                continue

        if not geometries:
            continue

        try:
            geometry = unary_union(
                geometries
            )

            if not geometry.is_valid:
                geometry = (
                    geometry.buffer(0)
                )

        except Exception:
            geometry = geometries[0]

        rows.append(
            {
                "iso3": iso3,
                "country_name": (
                    info.get("name")
                    or iso3
                ),
                "geometry": geometry,
            }
        )

    if not rows:
        raise RuntimeError(
            "No country polygons were available "
            "from countryinfo."
        )

    world = gpd.GeoDataFrame(
        rows,
        geometry="geometry",
        crs="EPSG:4326",
    )

    world = world.dissolve(
        by="iso3",
        as_index=False,
        aggfunc={
            "country_name": "first"
        },
    )

    return world.loc[
        world["iso3"] != "ATA"
    ].copy()


def add_map_display_counts(
    merged: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:

    merged = merged.copy()

    merged[
        "display_article_count"
    ] = (
        merged[
            "article_count"
        ]
        .fillna(0)
        .astype(int)
    )

    merged[
        "display_group"
    ] = merged[
        "iso3"
    ].astype(str)

    if not COMBINE_CHINA_TAIWAN_FOR_DISPLAY:
        return merged

    mask = merged[
        "iso3"
    ].isin(
        CHINA_TAIWAN_CODES
    )

    combined_count = int(
        merged.loc[
            mask,
            "article_count",
        ].sum()
    )

    merged.loc[
        mask,
        "display_article_count",
    ] = combined_count

    merged.loc[
        mask,
        "display_group",
    ] = CHINA_TAIWAN_LABEL

    return merged


def label_style(
    value: int,
    vmax: int,
) -> tuple[str, str]:

    if vmax <= 0:
        return (
            "black",
            "white",
        )

    if value >= 0.45 * vmax:
        return (
            "white",
            "black",
        )

    return (
        "black",
        "white",
    )


def build_country_data(
    resolution_path: Path,
    rq4_records: list[dict[str, Any]],
) -> tuple[
    gpd.GeoDataFrame,
    pd.DataFrame,
    dict[str, int],
]:

    if not resolution_path.exists():
        raise FileNotFoundError(
            "Country-resolution CSV not found. "
            "Run the country-resolution workflow first:\n"
            f"{resolution_path}"
        )

    resolution = pd.read_csv(
        resolution_path,
        dtype=str,
        keep_default_na=False,
    )

    resolution = resolution.loc[
        resolution[
            "eligibility_decision"
        ]
        .str.lower()
        .isin(
            INCLUDED_DECISIONS
        )
    ].copy()

    if (
        resolution[
            "paper_id"
        ]
        .duplicated()
        .any()
    ):
        duplicate_ids = (
            resolution.loc[
                resolution[
                    "paper_id"
                ].duplicated(
                    keep=False
                ),
                "paper_id",
            ]
            .drop_duplicates()
            .tolist()
        )

        raise RuntimeError(
            "Duplicate paper IDs in "
            "country-resolution table: "
            + ", ".join(
                duplicate_ids[:20]
            )
        )

    resolved = resolution.loc[
        resolution[
            "country_iso3"
        ].str.strip()
        != ""
    ].copy()

    unresolved = resolution.loc[
        resolution[
            "country_iso3"
        ].str.strip()
        == ""
    ].copy()

    included_rq4_records = [
        record
        for record in rq4_records
        if eligibility_decision(record)
        in INCLUDED_DECISIONS
    ]

    rq4_by_paper = {
        str(
            record.get(
                "paper_id",
                "",
            )
        ): record
        for record in included_rq4_records
    }

    country_matched_ids = set(resolution["paper_id"].astype(str))
    no_country_row = sorted(set(rq4_by_paper) - country_matched_ids)
    country_missing_path = OUTPUT_DIR / "fig1_country_resolution_missing_papers.csv"
    pd.DataFrame([
        {
            "paper_id": pid,
            "title": (rq4_by_paper[pid].get("article") or {}).get("title", ""),
            "doi": (rq4_by_paper[pid].get("article") or {}).get("doi", ""),
            "reason": "not_in_curated_country_resolution_csv",
        }
        for pid in no_country_row
    ], columns=["paper_id", "title", "doi", "reason"]).to_csv(
        country_missing_path, index=False, encoding="utf-8-sig"
    )
    if no_country_row:
        print(
            f"WARNING: {len(no_country_row)} included papers lack curated country "
            f"resolution; the country map omits them. Review: {country_missing_path}"
        )

    resolution = resolution.loc[
        resolution["paper_id"].astype(str).isin(set(rq4_by_paper))
    ].copy()
    resolved = resolved.loc[
        resolved["paper_id"].astype(str).isin(set(rq4_by_paper))
    ].copy()
    unresolved = unresolved.loc[
        unresolved["paper_id"].astype(str).isin(set(rq4_by_paper))
    ].copy()

    country_articles: dict[
        str,
        set[str],
    ] = defaultdict(set)

    country_learner_totals: dict[
        str,
        int,
    ] = defaultdict(int)

    assignment_rows: list[
        dict[str, Any]
    ] = []

    for _, row in resolved.iterrows():
        paper_id = str(
            row["paper_id"]
        )

        iso3_values = [
            value.strip().upper()
            for value in str(
                row[
                    "country_iso3"
                ]
            ).split("|")
            if value.strip()
        ]

        country_names = [
            value.strip()
            for value in str(
                row.get(
                    "country_names",
                    "",
                )
            ).split("|")
            if value.strip()
        ]

        rq4_record = rq4_by_paper.get(
            paper_id,
            {},
        )

        participant_values = [
            participant_count(unit)
            for unit in (
                rq4_record.get(
                    "study_units",
                    [],
                )
                or []
            )
        ]

        participant_values = [
            value
            for value in participant_values
            if value is not None
        ]

        article_learner_n = (
            max(participant_values)
            if participant_values
            else 0
        )

        for iso3 in sorted(
            set(iso3_values)
        ):
            country_articles[
                iso3
            ].add(
                paper_id
            )

            assignment_rows.append(
                {
                    "paper_id": paper_id,
                    "title": row.get(
                        "title",
                        "",
                    ),
                    "country_iso3": iso3,
                    "country_names": (
                        " | ".join(
                            country_names
                        )
                    ),
                    "country_basis": row.get(
                        "country_basis",
                        "",
                    ),
                    "confidence": row.get(
                        "confidence",
                        "",
                    ),
                    "source_method": row.get(
                        "source_method",
                        "",
                    ),
                    "evidence_quote": row.get(
                        "evidence_quote",
                        "",
                    ),
                    "needs_manual_review": row.get(
                        "needs_manual_review",
                        "",
                    ),
                }
            )

        if len(
            set(iso3_values)
        ) == 1:
            country_learner_totals[
                iso3_values[0]
            ] += article_learner_n

    assignment_df = pd.DataFrame(
        assignment_rows
    )

    summary_rows = [
        {
            "iso3": iso3,
            "article_count": len(
                paper_ids
            ),
            "conservative_learner_total": (
                country_learner_totals.get(
                    iso3,
                    0,
                )
            ),
        }
        for iso3, paper_ids
        in country_articles.items()
    ]

    extracted_summary = pd.DataFrame(
        summary_rows
    )

    if extracted_summary.empty:
        raise RuntimeError(
            "No resolved country assignments "
            "were available."
        )

    world = world_geodataframe()

    geometry_codes = set(
        world[
            "iso3"
        ].astype(str)
    )

    mapped_summary = (
        extracted_summary.loc[
            extracted_summary[
                "iso3"
            ].isin(
                geometry_codes
            )
        ]
        .copy()
    )

    merged = world.merge(
        mapped_summary,
        on="iso3",
        how="left",
    )

    merged[
        "article_count"
    ] = (
        merged[
            "article_count"
        ]
        .fillna(0)
        .astype(int)
    )

    merged[
        "conservative_learner_total"
    ] = (
        merged[
            "conservative_learner_total"
        ]
        .fillna(0)
        .astype(int)
    )

    merged = add_map_display_counts(
        merged
    )

    audit_counts = {
        "included_articles": int(
            len(resolution)
        ),
        "resolved_articles": int(
            len(resolved)
        ),
        "unresolved_articles": int(
            len(unresolved)
        ),
        "article_country_assignments": int(
            len(assignment_df)
        ),
        "mapped_countries": int(
            (
                merged[
                    "article_count"
                ]
                > 0
            ).sum()
        ),
    }

    return (
        merged,
        assignment_df,
        audit_counts,
    )


def draw_world_map_panel(
    ax: plt.Axes,
    merged: gpd.GeoDataFrame,
) -> None:

    vmax = max(
        1,
        int(
            merged[
                "display_article_count"
            ].max()
        ),
    )

    norm = Normalize(
        vmin=0,
        vmax=vmax,
    )

    merged.plot(
        ax=ax,
        color=BASE_MAP_COLOR,
        edgecolor=BASE_EDGE_COLOR,
        linewidth=BASE_EDGE_WIDTH,
        zorder=1,
    )

    included = merged.loc[
        merged[
            "display_article_count"
        ]
        > 0
    ].copy()

    included.plot(
        ax=ax,
        column="display_article_count",
        cmap=COLOR_MAP,
        norm=norm,
        edgecolor=FILLED_EDGE_COLOR,
        linewidth=FILLED_EDGE_WIDTH,
        zorder=2,
    )

    label_candidates = (
        included.copy()
    )

    if COMBINE_CHINA_TAIWAN_FOR_DISPLAY:
        label_candidates = (
            label_candidates.loc[
                label_candidates[
                    "iso3"
                ]
                != "TWN"
            ]
            .copy()
        )

    label_rows = (
        label_candidates
        .sort_values(
            [
                "display_article_count",
                "iso3",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .head(
            MAX_COUNTRY_LABELS
        )
    )

    for _, row in (
        label_rows.iterrows()
    ):
        point = (
            row.geometry
            .representative_point()
        )

        count = int(
            row[
                "display_article_count"
            ]
        )

        text_color, halo_color = (
            label_style(
                count,
                vmax,
            )
        )

        if (
            COMBINE_CHINA_TAIWAN_FOR_DISPLAY
            and row["iso3"] == "CHN"
        ):
            label = (
                f"CHN\n"
                f"{count}"
            )
        else:
            label = (
                f"{row['iso3']}\n"
                f"{count}"
            )

        txt = ax.text(
            point.x,
            point.y,
            label,
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=text_color,
            zorder=10,
        )

        txt.set_path_effects(
            [
                pe.Stroke(
                    linewidth=2.2,
                    foreground=halo_color,
                ),
                pe.Normal(),
            ]
        )

    ax.set_xlim(
        -180,
        180,
    )

    ax.set_ylim(
        -60,
        90,
    )

    ax.set_axis_off()

    cax = inset_axes(
        ax,
        width="64%",
        height="4.2%",
        loc="lower center",
        bbox_to_anchor=(
            0.0,
            0.045,
            1.0,
            1.0,
        ),
        bbox_transform=ax.transAxes,
        borderpad=0,
    )

    colorbar = plt.colorbar(
        ScalarMappable(
            norm=norm,
            cmap=COLOR_MAP,
        ),
        cax=cax,
        orientation="horizontal",
    )

    colorbar.set_label("")

    colorbar.ax.tick_params(
        labelsize=9.8,
        length=3,
    )

    tick_step = max(
        1,
        int(
            np.ceil(
                vmax / 6
            )
        ),
    )

    colorbar.set_ticks(
        np.arange(
            0,
            vmax + 1,
            tick_step,
        )
    )

    colorbar.outline.set_linewidth(
        0.6
    )

    colorbar.outline.set_edgecolor(
        AXIS_COLOR
    )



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

BUBBLE_FILL = "#78B7D4"
BUBBLE_EDGE = "#326F96"
EMPTY_EDGE = "#CCD7DF"
BUBBLE_TEXT = "#172533"


def profession_label(
    values: list[str],
) -> str:

    values = values or []

    if (
        "interprofessional"
        in values
        or len(set(values)) > 1
    ):
        return "Interprofessional"

    mapping = {
        "medicine": "Medicine",
        "nursing": "Nursing",
        "dentistry_or_oral_health": (
            "Dentistry/oral health"
        ),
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

    values = values or []

    mapping = {
        "prelicensure": "Prelicensure",
        "postgraduate_training": (
            "Postgraduate training"
        ),
        "qualified_professional": (
            "Qualified professionals"
        ),
        "faculty_or_educator": (
            "Faculty/educators"
        ),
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


def build_profession_stage_data(
    rq1_records: list[dict[str, Any]],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:

    rows: list[
        dict[str, Any]
    ] = []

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
            "No profession × learner-stage "
            "article data were found."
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

    cells[
        "paper_count"
    ] = (
        cells[
            "paper_count"
        ]
        .fillna(0)
        .astype(int)
    )

    x_lookup = {
        stage: index + 0.5
        for index, stage
        in enumerate(
            STAGE_ORDER
        )
    }

    y_lookup = {
        profession: index + 0.5
        for index, profession
        in enumerate(
            PROFESSION_ORDER
        )
    }

    cells[
        "x"
    ] = (
        cells[
            "learner_stage"
        ]
        .map(
            x_lookup
        )
        .astype(float)
    )

    cells[
        "y"
    ] = (
        cells[
            "profession"
        ]
        .map(
            y_lookup
        )
        .astype(float)
    )

    return (
        paper_cell_df,
        cells,
    )


def add_bubble_sizes(
    cells: pd.DataFrame,
) -> pd.DataFrame:

    output = cells.copy()

    positive_mask = (
        output[
            "paper_count"
        ]
        > 0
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

    output[
        "bubble_area"
    ] = 0.0

    if positive_counts.size == 0:
        return output

    transformed = np.power(
        positive_counts,
        0.52,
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
        65.0
        + normalized
        * (
            760.0
            - 65.0
        )
    )

    output.loc[
        positive_mask,
        "bubble_area",
    ] = areas

    return output


def draw_profession_stage_panel(
    ax: plt.Axes,
    cells: pd.DataFrame,
) -> None:

    cells = add_bubble_sizes(
        cells
    )

    populated = cells.loc[
        cells[
            "paper_count"
        ]
        > 0
    ].copy()

    empty = cells.loc[
        cells[
            "paper_count"
        ]
        == 0
    ].copy()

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
            color="#D9E0E5",
            linewidth=0.8,
            zorder=0,
        )

    for boundary in np.arange(
        0,
        n_y + 1,
        dtype=float,
    ):
        ax.axhline(
            boundary,
            color="#D9E0E5",
            linewidth=0.8,
            zorder=0,
        )

    if not empty.empty:
        ax.scatter(
            empty["x"],
            empty["y"],
            s=11,
            facecolor="white",
            edgecolor=EMPTY_EDGE,
            linewidth=0.7,
            zorder=1,
        )

    if not populated.empty:
        ax.scatter(
            populated["x"],
            populated["y"],
            s=populated[
                "bubble_area"
            ],
            facecolor=BUBBLE_FILL,
            edgecolor=BUBBLE_EDGE,
            linewidth=1.0,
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
                    9.3
                    if row.paper_count <= 2
                    else 10.0
                ),
                fontweight="bold",
                color=BUBBLE_TEXT,
                zorder=3,
            )

    ax.set_xlim(
        0,
        n_x,
    )

    ax.set_ylim(
        n_y,
        0,
    )

    ax.set_xticks(
        np.arange(
            n_x,
            dtype=float,
        )
        + 0.5
    )

    ax.set_yticks(
        np.arange(
            n_y,
            dtype=float,
        )
        + 0.5
    )

    ax.set_xticklabels(
        STAGE_DISPLAY,
        fontsize=9.6,
        fontweight="bold",
        linespacing=1.0,
    )

    ax.set_yticklabels(
        PROFESSION_DISPLAY,
        fontsize=9.2,
        fontweight="bold",
        linespacing=0.98,
    )

    ax.tick_params(
        axis="x",
        length=0,
        pad=6,
    )

    ax.tick_params(
        axis="y",
        length=0,
        pad=5,
    )

    ax.set_xlabel(
        "Learner stage",
        fontsize=12.4,
        fontweight="bold",
        labelpad=7,
    )

    ax.set_ylabel(
        "Profession",
        fontsize=12.4,
        fontweight="bold",
        labelpad=7,
    )

    for spine in (
        ax.spines.values()
    ):
        spine.set_visible(
            True
        )
        spine.set_linewidth(
            0.8
        )
        spine.set_color(
            "#AEB8BE"
        )

    ax.grid(False)



SPECIALTY_GROUP_RULES = [
    (
        "General medicine",
        (
            r"general|unspecified|primary care|"
            r"family medicine|internal medicine"
        ),
    ),
    (
        "Psychiatry and mental health",
        r"psychi|mental health|behavioral",
    ),
    (
        "Emergency and acute care",
        (
            r"emergency|intensive care|"
            r"critical care|acute"
        ),
    ),
    (
        "Surgery and perioperative care",
        (
            r"surgery|surgical|anesthesia|"
            r"perioperative|orthopedic"
        ),
    ),
    (
        "Neurology and neuroscience",
        r"neurolog|neuro",
    ),
    (
        "Cardiovascular medicine",
        r"cardio|heart|coronary",
    ),
    (
        "Pediatrics",
        r"pediatric|paediatric|child",
    ),
    (
        "Obstetrics and gynecology",
        r"obstetric|gynec",
    ),
    (
        "Dentistry and oral health",
        r"dent|oral|endodont|odont",
    ),
    (
        "Ophthalmology and vision",
        r"ophthalm|ocular|optometry",
    ),
    (
        "Respiratory medicine",
        r"respirat|pulmon",
    ),
    (
        "Renal medicine",
        r"nephro|renal",
    ),
    (
        "Endocrine and metabolic medicine",
        r"endocr|diabetes|obesity",
    ),
    (
        "Rheumatology and immunology",
        r"rheumat|immun",
    ),
    (
        "Oncology",
        r"oncology|cancer",
    ),
    (
        "Other specialties",
        r".*",
    ),
]

LOLLIPOP_LINE_COLOR = "#9BB7C8"
LOLLIPOP_DOT_COLOR = "#4F88A8"


def normalize_specialty(
    text: str,
) -> str:

    normalized = (
        text
        .lower()
        .replace(
            "_",
            " ",
        )
    )

    for label, pattern in (
        SPECIALTY_GROUP_RULES
    ):
        if re.search(
            pattern,
            normalized,
        ):
            return label

    return "Other specialties"


def extract_specialties(
    landscape: dict[str, Any],
) -> list[str]:

    values: list[str] = []

    for value in (
        landscape.get(
            "specialty_detailed",
            [],
        )
        or []
    ):
        values.append(
            str(value)
        )

    other = landscape.get(
        "specialty_other_specify"
    )

    if isinstance(other, str):
        values.extend(
            value.strip()
            for value in re.split(
                r";|,",
                other,
            )
            if value.strip()
        )

    values.extend(
        str(value)
        for value in (
            landscape.get(
                "specialty_broad",
                [],
            )
            or []
        )
    )

    if not values:
        values = [
            "Other specialties"
        ]

    return list(
        {
            normalize_specialty(value)
            for value in values
        }
    )


def build_specialty_data(
    rq1_records: list[dict[str, Any]],
) -> pd.DataFrame:

    counter: Counter[str] = Counter()

    for record in rq1_records:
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

            for specialty in extract_specialties(
                landscape
            ):
                counter[
                    specialty
                ] += 1

    dataframe = pd.DataFrame(
        {
            "specialty": list(
                counter.keys()
            ),
            "evaluation_units": list(
                counter.values()
            ),
        }
    )

    dataframe = dataframe.loc[
        (
            dataframe[
                "evaluation_units"
            ]
            >= 3
        )
        &
        (
            dataframe[
                "specialty"
            ]
            != "Other specialties"
        )
    ].copy()

    if dataframe.empty:
        raise RuntimeError(
            "No specialty groups met "
            "the plotting threshold."
        )

    return (
        dataframe
        .sort_values(
            "evaluation_units",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


def draw_specialty_panel(
    ax: plt.Axes,
    dataframe: pd.DataFrame,
) -> None:

    y = np.arange(
        len(dataframe),
        dtype=float,
    )

    values = (
        dataframe[
            "evaluation_units"
        ]
        .to_numpy(
            dtype=float
        )
    )

    ax.hlines(
        y=y,
        xmin=0,
        xmax=values,
        color=LOLLIPOP_LINE_COLOR,
        linewidth=1.8,
        alpha=0.85,
        zorder=1,
    )

    ax.scatter(
        values,
        y,
        s=82,
        color=LOLLIPOP_DOT_COLOR,
        edgecolor="white",
        linewidth=1.0,
        zorder=3,
    )

    x_offset = max(
        0.7,
        float(values.max()) * 0.022,
    )

    for yi, value in zip(
        y,
        values,
    ):
        ax.text(
            value + x_offset,
            yi,
            str(int(value)),
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    n_rows = len(
        dataframe
    )

    tick_font_size = max(
        7.2,
        min(
            9.1,
            10.5 - 0.14 * n_rows,
        ),
    )

    labels = [
        textwrap.fill(
            label,
            width=24,
            break_long_words=False,
        )
        for label in dataframe[
            "specialty"
        ]
    ]

    ax.set_yticks(y)

    ax.set_yticklabels(
        labels,
        fontsize=tick_font_size,
        fontweight="bold",
        color=TEXT_COLOR,
        linespacing=0.95,
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Number of evaluation units",
        fontsize=12.4,
        fontweight="bold",
        labelpad=8,
    )

    ax.set_ylabel(
        "Clinical specialties",
        fontsize=12.4,
        fontweight="bold",
        labelpad=6,
    )

    ax.yaxis.set_label_coords(-0.25, 0.5)

    ax.tick_params(
        axis="y",
        length=0,
        pad=3,
    )

    ax.tick_params(
        axis="x",
        labelsize=9.6,
        length=4,
        width=0.8,
    )

    ax.grid(
        axis="x",
        linestyle=":",
        linewidth=0.8,
        color=GRID_COLOR,
    )

    ax.grid(
        axis="y",
        visible=False,
    )

    ax.set_xlim(
        0,
        float(values.max()) * 1.22,
    )

    ax.spines[
        "top"
    ].set_visible(False)

    ax.spines[
        "right"
    ].set_visible(False)

    ax.spines[
        "left"
    ].set_visible(False)

    ax.spines[
        "bottom"
    ].set_color(AXIS_COLOR)



def manual_year_adjustment_audit(counts: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "publication_year": year,
            "manual_addition": amount,
            "unadjusted_count": int(counts.loc[year, CATEGORY_ORDER].sum()) - amount,
            "displayed_count": int(counts.loc[year, CATEGORY_ORDER].sum()),
            "design_category": MANUAL_YEAR_PANEL_CATEGORY,
            "scope": "Figure 1 Year panel only; no JSONL or other-panel modification",
        }
        for year, amount in MANUAL_YEAR_PANEL_ADJUSTMENTS.items()
    ])


def write_audit_outputs(
    article_df: pd.DataFrame,
    excluded_year_df: pd.DataFrame,
    annual_counts: pd.DataFrame,
    country_merged: gpd.GeoDataFrame,
    assignment_df: pd.DataFrame,
    profession_stage_cells: pd.DataFrame,
    specialty_df: pd.DataFrame,
) -> None:

    article_df.to_csv(
        (
            OUTPUT_DIR
            / "fig1_combined_panel_a_"
              "article_design_classification.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    excluded_year_df.to_csv(
        (
            OUTPUT_DIR
            / "fig1_combined_panel_a_"
              "excluded_missing_year.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    annual_counts.reset_index().to_csv(
        (
            OUTPUT_DIR
            / "fig1_combined_panel_a_"
              "annual_design_counts.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    manual_year_adjustment_audit(annual_counts).to_csv(
        OUTPUT_DIR / "fig1_combined_panel_a_manual_year_adjustments.csv",
        index=False,
        encoding="utf-8-sig",
    )

    (
        country_merged.loc[
            country_merged[
                "article_count"
            ]
            > 0,
            [
                "iso3",
                "country_name",
                "article_count",
                "display_article_count",
                "display_group",
                "conservative_learner_total",
            ],
        ]
        .sort_values(
            [
                "article_count",
                "country_name",
            ],
            ascending=[
                False,
                True,
            ],
        )
        .to_csv(
            (
                OUTPUT_DIR
                / "fig1_combined_panel_b_"
                  "country_summary.csv"
            ),
            index=False,
            encoding="utf-8-sig",
        )
    )

    assignment_df.to_csv(
        (
            OUTPUT_DIR
            / "fig1_combined_panel_b_"
              "article_country_audit.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    profession_stage_cells.to_csv(
        (
            OUTPUT_DIR
            / "fig1_combined_panel_c_"
              "profession_stage_data.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )

    specialty_df.to_csv(
        (
            OUTPUT_DIR
            / "fig1_combined_panel_d_"
              "specialty_data.csv"
        ),
        index=False,
        encoding="utf-8-sig",
    )



def main() -> None:

    rq4_records = load_jsonl(
        RQ4_PATH
    )

    rq1_records = load_jsonl(
        RQ1_PATH
    )

    (
        article_df,
        excluded_year_df,
        annual_counts,
        years,
    ) = build_publication_data(
        rq4_records
    )

    (
        country_merged,
        assignment_df,
        country_audit,
    ) = build_country_data(
        COUNTRY_RESOLUTION_CSV,
        rq4_records,
    )

    (
        paper_cell_df,
        profession_stage_cells,
    ) = build_profession_stage_data(
        rq1_records
    )

    specialty_df = build_specialty_data(
        rq1_records
    )

    fig = plt.figure(
        figsize=FIGURE_SIZE,
        facecolor="white",
    )

    ax_a = fig.add_axes(
        PANEL_A_POSITION
    )

    ax_b = fig.add_axes(
        PANEL_B_POSITION
    )

    ax_c = fig.add_axes(
        PANEL_C_POSITION
    )

    ax_d = fig.add_axes(
        PANEL_D_POSITION
    )

    draw_world_map_panel(
        ax_b,
        country_merged,
    )

    draw_publication_panel(
        ax_a,
        annual_counts,
        years,
    )

    draw_profession_stage_panel(
        ax_c,
        profession_stage_cells,
    )

    draw_specialty_panel(
        ax_d,
        specialty_df,
    )

    add_figure_panel_label(
        fig,
        LEFT_PANEL_LABEL_X,
        TOP_PANEL_LABEL_Y,
        "a",
    )

    add_figure_panel_label(
        fig,
        RIGHT_PANEL_LABEL_X,
        TOP_PANEL_LABEL_Y,
        "b",
    )

    add_figure_panel_label(
        fig,
        LEFT_PANEL_LABEL_X,
        BOTTOM_PANEL_LABEL_Y,
        "c",
    )

    add_figure_panel_label(
        fig,
        RIGHT_PANEL_LABEL_X,
        BOTTOM_PANEL_LABEL_Y,
        "d",
    )

    fig.text(
        PANEL_A_POSITION[0] + PANEL_A_POSITION[2] / 2,
        TOP_ROW_AXIS_LABEL_Y,
        "Publication year",
        ha="center",
        va="center",
        fontsize=TOP_ROW_AXIS_LABEL_SIZE,
        fontweight="bold",
        color=TEXT_COLOR,
    )

    fig.text(
        PANEL_B_POSITION[0] + PANEL_B_POSITION[2] / 2,
        TOP_ROW_AXIS_LABEL_Y,
        "Number of article-country assignments",
        ha="center",
        va="center",
        fontsize=TOP_ROW_AXIS_LABEL_SIZE,
        fontweight="bold",
        color=TEXT_COLOR,
    )

    write_audit_outputs(
        article_df=article_df,
        excluded_year_df=excluded_year_df,
        annual_counts=annual_counts,
        country_merged=country_merged,
        assignment_df=assignment_df,
        profession_stage_cells=(
            profession_stage_cells
        ),
        specialty_df=specialty_df,
    )

    fig.savefig(
        OUTPUT_PNG,
        dpi=DPI,
        facecolor="white",
    )

    fig.savefig(
        OUTPUT_PDF,
        facecolor="white",
    )

    plt.close(fig)

    row_gap = (
        PANEL_A_POSITION[1]
        - (
            PANEL_C_POSITION[1]
            + PANEL_C_POSITION[3]
        )
    )

    print("=" * 88)
    print(
        "FIGURE 1 CREATED DIRECTLY "
        "FROM SOURCE DATA"
    )
    print("=" * 88)

    print(
        f"RQ4 input: {RQ4_PATH}"
    )

    print(
        f"RQ1 input: {RQ1_PATH}"
    )

    print(
        "Country resolution: "
        f"{COUNTRY_RESOLUTION_CSV}"
    )

    print(
        "Visible row gap: "
        f"{100 * row_gap:.1f}% "
        "of figure height"
    )

    print(
        "Panel a/b height: "
        f"{PANEL_A_POSITION[3]:.3f}"
    )

    print(
        "Panel c/d height: "
        f"{PANEL_C_POSITION[3]:.3f}"
    )

    print(
        "Articles in panel a: "
        f"{len(article_df)}"
    )

    print(
        "Unique articles represented "
        "in panel c: "
        f"{paper_cell_df['paper_id'].nunique()}"
    )

    print(
        "Specialty groups in panel d: "
        f"{len(specialty_df)}"
    )

    print(
        "Article-country assignments "
        "in panel b: "
        f"{country_audit['article_country_assignments']}"
    )

    print(
        f"Saved PNG: {OUTPUT_PNG}"
    )

    print(
        f"Saved PDF: {OUTPUT_PDF}"
    )


if __name__ == "__main__":
    from prepare_figure_inputs import ensure_prepared
    ensure_prepared()
    main()
