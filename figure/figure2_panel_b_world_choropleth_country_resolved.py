#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from countryinfo import CountryInfo
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from shapely.geometry import shape
from shapely.ops import unary_union


# =============================================================================
# PATHS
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

COUNTRY_RESOLUTION_CSV = (
    COMBINED_RUN_DIR
    / "CountryResolution"
    / "country_resolution.csv"
)

RQ4_PATH = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "combined_rq4.jsonl"
)

OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures"
    / "Figure1_Landscape"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# SETTINGS
# =============================================================================

DPI = 300
COLOR_MAP = "YlOrRd"
MAX_COUNTRY_LABELS = 15
INCLUDED_DECISIONS = {"include"}

FIG_WIDTH = 14.5
FIG_HEIGHT = 7.8

BASE_MAP_COLOR = "#f1f1f1"
BASE_EDGE_COLOR = "white"
BASE_EDGE_WIDTH = 0.35

FILLED_EDGE_COLOR = "white"
FILLED_EDGE_WIDTH = 0.55

# China and Taiwan remain separate geometries but use the same combined value
# for map coloring. Set to False to restore independent gradients.
COMBINE_CHINA_TAIWAN_FOR_DISPLAY = True
CHINA_TAIWAN_CODES = {"CHN", "TWN"}
CHINA_TAIWAN_LABEL = "CHN"


# =============================================================================
# HELPERS
# =============================================================================

def load_combined_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load ordinary or combined-wrapper JSONL records."""
    if not path.exists():
        raise FileNotFoundError(path)

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            value = json.loads(line)

            if (
                isinstance(value, dict)
                and isinstance(value.get("payload"), dict)
            ):
                value = value["payload"]

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected object at line {line_number}: {path}"
                )

            records.append(value)

    return records


def eligibility_decision(record: dict[str, Any]) -> str:
    """Return normalized eligibility decision."""
    return str(
        (record.get("eligibility", {}) or {}).get("decision", "")
    ).strip().lower()


def participant_count(unit: dict[str, Any]) -> int | None:
    """Return the most appropriate available participant count."""
    flow = unit.get("participant_flow", {}) or {}

    for key in (
        "participants_analyzed_unique",
        "participants_completed_unique",
        "participants_enrolled_unique",
    ):
        value = flow.get(key)

        if isinstance(value, int) and value >= 0:
            return value

    return None


def clean_iso3(value: Any) -> str | None:
    """Normalize a possible ISO3 country code."""
    text = re.sub(r"[^A-Za-z]", "", str(value or "")).upper()
    return text if len(text) == 3 else None


def add_map_display_counts(
    merged: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """
    Add map-display values without altering original country-level counts.

    When enabled:
    - CHN and TWN each receive the sum of their original article_count values.
    - Both polygons therefore use the same color intensity.
    - display_group records the visual grouping for audit.
    """
    merged = merged.copy()

    merged["display_article_count"] = (
        merged["article_count"]
        .fillna(0)
        .astype(int)
    )

    merged["display_group"] = merged["iso3"].astype(str)

    if not COMBINE_CHINA_TAIWAN_FOR_DISPLAY:
        return merged

    china_taiwan_mask = merged["iso3"].isin(CHINA_TAIWAN_CODES)

    combined_count = int(
        merged.loc[
            china_taiwan_mask,
            "article_count",
        ].sum()
    )

    merged.loc[
        china_taiwan_mask,
        "display_article_count",
    ] = combined_count

    merged.loc[
        china_taiwan_mask,
        "display_group",
    ] = CHINA_TAIWAN_LABEL

    return merged


# =============================================================================
# COUNTRY GEOMETRY
# =============================================================================

def all_country_records() -> dict[str, dict[str, Any]]:
    """Retrieve country metadata from countryinfo."""
    try:
        data = CountryInfo.all()

        if isinstance(data, dict) and data:
            return data

    except (TypeError, ValueError, AttributeError):
        pass

    try:
        from countryinfo import all_countries  # type: ignore

        countries = all_countries()
        data: dict[str, dict[str, Any]] = {}

        for country in countries:
            try:
                info = country.info()
            except Exception:
                continue

            if isinstance(info, dict):
                key = str(info.get("name") or len(data)).lower()
                data[key] = info

        if data:
            return data

    except (ImportError, TypeError, ValueError, AttributeError):
        pass

    try:
        data = CountryInfo("Singapore").all()

        if isinstance(data, dict) and data:
            return data

    except Exception as exc:
        raise RuntimeError(
            "Could not retrieve countryinfo country data."
        ) from exc

    raise RuntimeError("countryinfo returned an empty country dataset.")


def country_geojson(
    info: dict[str, Any],
    iso3: str,
) -> dict[str, Any]:
    """Retrieve one country's GeoJSON."""
    geojson = info.get("geoJSON") or info.get("geo_json") or {}

    if isinstance(geojson, dict) and geojson.get("features"):
        return geojson

    try:
        candidate = CountryInfo(iso3).geo_json()

        if isinstance(candidate, dict):
            return candidate

    except Exception:
        pass

    return {}


def world_geodataframe() -> gpd.GeoDataFrame:
    """Construct a world GeoDataFrame from countryinfo geometries."""
    rows: list[dict[str, Any]] = []

    for _key, info in all_country_records().items():
        if not isinstance(info, dict):
            continue

        iso = info.get("ISO") or info.get("iso") or {}

        iso3 = clean_iso3(
            iso.get("alpha3")
            if isinstance(iso, dict)
            else None
        )

        if not iso3:
            continue

        features = (
            country_geojson(info, iso3).get("features")
            or []
        )

        geometries = []

        for feature in features:
            geometry_obj = (feature or {}).get("geometry")

            if not geometry_obj:
                continue

            try:
                geometry = shape(geometry_obj)

                if not geometry.is_valid:
                    geometry = geometry.buffer(0)

                if not geometry.is_empty:
                    geometries.append(geometry)

            except Exception:
                continue

        if not geometries:
            continue

        try:
            geometry = unary_union(geometries)

            if not geometry.is_valid:
                geometry = geometry.buffer(0)

        except Exception:
            geometry = geometries[0]

        rows.append(
            {
                "iso3": iso3,
                "country_name": info.get("name") or iso3,
                "geometry": geometry,
            }
        )

    if not rows:
        raise RuntimeError(
            "No country polygons were available from countryinfo."
        )

    world = gpd.GeoDataFrame(
        rows,
        geometry="geometry",
        crs="EPSG:4326",
    )

    world = world.dissolve(
        by="iso3",
        as_index=False,
        aggfunc={"country_name": "first"},
    )

    return world.loc[
        world["iso3"] != "ATA"
    ].copy()


# =============================================================================
# LABEL STYLING
# =============================================================================

def label_style(
    value: int,
    vmax: int,
) -> tuple[str, str]:
    """Return text and halo colors for a map label."""
    if vmax <= 0:
        return "black", "white"

    if value >= 0.45 * vmax:
        return "white", "black"

    return "black", "white"


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    if not COUNTRY_RESOLUTION_CSV.exists():
        raise FileNotFoundError(
            "Country-resolution CSV not found. Run "
            "resolve_all_paper_countries_chatanywhere.py first:\n"
            f"{COUNTRY_RESOLUTION_CSV}"
        )

    resolution = pd.read_csv(
        COUNTRY_RESOLUTION_CSV,
        dtype=str,
        keep_default_na=False,
    )

    resolution = resolution.loc[
        resolution["eligibility_decision"]
        .str.lower()
        .isin(INCLUDED_DECISIONS)
    ].copy()

    if resolution["paper_id"].duplicated().any():
        duplicate_ids = (
            resolution.loc[
                resolution["paper_id"].duplicated(keep=False),
                "paper_id",
            ]
            .drop_duplicates()
            .tolist()
        )

        raise RuntimeError(
            "Duplicate paper IDs in country-resolution table: "
            + ", ".join(duplicate_ids[:20])
        )

    unresolved = resolution.loc[
        resolution["country_iso3"].str.strip() == ""
    ].copy()

    resolved = resolution.loc[
        resolution["country_iso3"].str.strip() != ""
    ].copy()

    rq4_records = [
        record
        for record in load_combined_jsonl(RQ4_PATH)
        if eligibility_decision(record) in INCLUDED_DECISIONS
    ]

    rq4_by_paper = {
        str(record.get("paper_id", "")): record
        for record in rq4_records
    }

    country_articles: dict[str, set[str]] = defaultdict(set)
    country_learner_totals: dict[str, int] = defaultdict(int)
    assignment_rows: list[dict[str, Any]] = []

    for _, row in resolved.iterrows():
        paper_id = str(row["paper_id"])

        iso3_values = [
            value.strip().upper()
            for value in str(row["country_iso3"]).split("|")
            if value.strip()
        ]

        country_names = [
            value.strip()
            for value in str(row["country_names"]).split("|")
            if value.strip()
        ]

        rq4_record = rq4_by_paper.get(paper_id, {})

        participant_values = [
            participant_count(unit)
            for unit in rq4_record.get("study_units", []) or []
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

        for iso3 in sorted(set(iso3_values)):
            country_articles[iso3].add(paper_id)

            assignment_rows.append(
                {
                    "paper_id": paper_id,
                    "title": row["title"],
                    "country_iso3": iso3,
                    "country_names": " | ".join(country_names),
                    "country_basis": row["country_basis"],
                    "confidence": row["confidence"],
                    "source_method": row["source_method"],
                    "evidence_quote": row["evidence_quote"],
                    "needs_manual_review": row["needs_manual_review"],
                }
            )

        if len(set(iso3_values)) == 1:
            country_learner_totals[
                iso3_values[0]
            ] += article_learner_n

    assignment_df = pd.DataFrame(assignment_rows)

    assignment_df.to_csv(
        OUTPUT_DIR / "fig1_panel_c_article_country_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )

    basis_summary = (
        resolution.groupby(
            ["country_basis", "confidence"],
            dropna=False,
        )
        .size()
        .reset_index(name="article_count")
        .sort_values(
            ["article_count", "country_basis"],
            ascending=[False, True],
        )
    )

    basis_summary.to_csv(
        OUTPUT_DIR / "fig1_panel_c_country_basis_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_rows = [
        {
            "iso3": iso3,
            "article_count": len(paper_ids),
            "conservative_learner_total": (
                country_learner_totals.get(iso3, 0)
            ),
        }
        for iso3, paper_ids in country_articles.items()
    ]

    extracted_summary = pd.DataFrame(summary_rows)

    if extracted_summary.empty:
        raise RuntimeError(
            "No resolved country assignments were available."
        )

    world = world_geodataframe()
    geometry_codes = set(world["iso3"].astype(str))

    unmapped = extracted_summary.loc[
        ~extracted_summary["iso3"].isin(geometry_codes)
    ].copy()

    unmapped.to_csv(
        OUTPUT_DIR / "fig1_panel_c_unmapped_country_codes.csv",
        index=False,
        encoding="utf-8-sig",
    )

    mapped_summary = extracted_summary.loc[
        extracted_summary["iso3"].isin(geometry_codes)
    ].copy()

    merged = world.merge(
        mapped_summary,
        on="iso3",
        how="left",
    )

    merged["article_count"] = (
        merged["article_count"]
        .fillna(0)
        .astype(int)
    )

    merged["conservative_learner_total"] = (
        merged["conservative_learner_total"]
        .fillna(0)
        .astype(int)
    )

    # Preserve original country counts and add visualization-only counts.
    merged = add_map_display_counts(
        merged
    )

    country_summary = merged.loc[
        merged["article_count"] > 0,
        [
            "iso3",
            "country_name",
            "article_count",
            "conservative_learner_total",
        ],
    ].sort_values(
        ["article_count", "country_name"],
        ascending=[False, True],
    )

    country_summary.to_csv(
        OUTPUT_DIR / "fig1_panel_c_country_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Separate display audit makes the China-Taiwan visual transformation explicit.
    map_display_summary = merged.loc[
        merged["display_article_count"] > 0,
        [
            "iso3",
            "country_name",
            "article_count",
            "display_article_count",
            "display_group",
        ],
    ].sort_values(
        [
            "display_article_count",
            "display_group",
            "iso3",
        ],
        ascending=[False, True, True],
    )

    map_display_summary.to_csv(
        OUTPUT_DIR / "fig1_panel_c_map_display_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    total_article_country_assignments = int(
        assignment_df.shape[0]
    )

    proxy_count = int(
        resolution["country_basis"]
        .isin(
            [
                "implementation_institution",
                "author_affiliation_proxy",
            ]
        )
        .sum()
    )

    china_count = int(
        merged.loc[
            merged["iso3"] == "CHN",
            "article_count",
        ].sum()
    )

    taiwan_count = int(
        merged.loc[
            merged["iso3"] == "TWN",
            "article_count",
        ].sum()
    )

    combined_china_taiwan_count = (
        china_count + taiwan_count
    )

    count_summary = pd.DataFrame(
        [
            {
                "metric": "Included articles",
                "count": len(resolution),
            },
            {
                "metric": "Resolved articles",
                "count": len(resolved),
            },
            {
                "metric": "Unresolved articles",
                "count": len(unresolved),
            },
            {
                "metric": "Article-country assignments",
                "count": total_article_country_assignments,
            },
            {
                "metric": "Unique mapped countries/territories",
                "count": len(country_summary),
            },
            {
                "metric": "Institution or affiliation proxy articles",
                "count": proxy_count,
            },
            {
                "metric": "Unmapped country codes",
                "count": len(unmapped),
            },
            {
                "metric": "China article-country assignments",
                "count": china_count,
            },
            {
                "metric": "Taiwan article-country assignments",
                "count": taiwan_count,
            },
            {
                "metric": "China + Taiwan combined display count",
                "count": combined_china_taiwan_count,
            },
        ]
    )

    count_summary.to_csv(
        OUTPUT_DIR / "fig1_panel_c_count_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Plot
    # -------------------------------------------------------------------------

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

    fig, ax = plt.subplots(
        figsize=(
            FIG_WIDTH,
            FIG_HEIGHT,
        )
    )

    # Base map.
    merged.plot(
        ax=ax,
        color=BASE_MAP_COLOR,
        edgecolor=BASE_EDGE_COLOR,
        linewidth=BASE_EDGE_WIDTH,
    )

    included_polygons = merged.loc[
        merged["display_article_count"] > 0
    ].copy()

    included_polygons.plot(
        ax=ax,
        column="display_article_count",
        cmap=COLOR_MAP,
        norm=norm,
        edgecolor=FILLED_EDGE_COLOR,
        linewidth=FILLED_EDGE_WIDTH,
    )

    colorbar = fig.colorbar(
        ScalarMappable(
            norm=norm,
            cmap=COLOR_MAP,
        ),
        ax=ax,
        orientation="horizontal",
        fraction=0.04,
        pad=0.05,
    )

    colorbar.set_label(
        "Number of article-country assignments"
    )

    colorbar.set_ticks(
        np.arange(
            0,
            vmax + 1,
            max(
                1,
                int(
                    np.ceil(
                        vmax / 6
                    )
                ),
            ),
        )
    )

    # -------------------------------------------------------------------------
    # Country labels
    # -------------------------------------------------------------------------

    label_candidates = included_polygons.copy()

    if COMBINE_CHINA_TAIWAN_FOR_DISPLAY:
        # Show only the combined label over the China polygon.
        label_candidates = label_candidates.loc[
            label_candidates["iso3"] != "TWN"
        ].copy()

    label_rows = (
        label_candidates
        .sort_values(
            [
                "display_article_count",
                "iso3",
            ],
            ascending=[False, True],
        )
        .head(MAX_COUNTRY_LABELS)
    )

    for _, row in label_rows.iterrows():
        point = row.geometry.representative_point()
        display_count = int(
            row["display_article_count"]
        )

        text_color, halo_color = label_style(
            value=display_count,
            vmax=vmax,
        )

        if (
            COMBINE_CHINA_TAIWAN_FOR_DISPLAY
            and row["iso3"] == "CHN"
        ):
            label = (
                f"{CHINA_TAIWAN_LABEL}\n"
                f"{display_count}"
            )
        else:
            label = (
                f"{row['iso3']}\n"
                f"{display_count}"
            )

        txt = ax.text(
            point.x,
            point.y,
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=text_color,
            zorder=10,
        )

        txt.set_path_effects(
            [
                pe.Stroke(
                    linewidth=2.5,
                    foreground=halo_color,
                ),
                pe.Normal(),
            ]
        )

    ax.set_axis_off()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR
        / "fig1_panel_c_world_choropleth.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR
        / "fig1_panel_c_world_choropleth.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Country resolution: {COUNTRY_RESOLUTION_CSV}")
    print(f"RQ4 input: {RQ4_PATH}")
    print(f"Included articles: {len(resolution)}")
    print(f"Resolved articles: {len(resolved)}")
    print(f"Unresolved articles: {len(unresolved)}")
    print(
        "Article-country assignments: "
        f"{total_article_country_assignments}"
    )
    print(
        "Unique mapped countries/territories: "
        f"{len(country_summary)}"
    )
    print(
        "Unmapped country codes: "
        f"{len(unmapped)}"
    )
    print(
        "China article-country assignments: "
        f"{china_count}"
    )
    print(
        "Taiwan article-country assignments: "
        f"{taiwan_count}"
    )
    print(
        "China + Taiwan combined display count: "
        f"{combined_china_taiwan_count}"
    )
    print(
        "China and Taiwan share the same map gradient: "
        f"{COMBINE_CHINA_TAIWAN_FOR_DISPLAY}"
    )
    print(f"Outputs: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()