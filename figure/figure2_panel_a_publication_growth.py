#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go


# =============================================================================
# HARD-CODED PATHS AND SETTINGS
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

ENRICHED_RQ4 = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "combined_rq4_with_publication_dates.jsonl"
)

ORIGINAL_RQ4 = (
    COMBINED_RUN_DIR
    / "jsonl"
    / "combined_rq4.jsonl"
)

INPUT_JSONL = ENRICHED_RQ4 if ENRICHED_RQ4.exists() else ORIGINAL_RQ4

OUTPUT_DIR = (
    COMBINED_RUN_DIR
    / "Figures"
    / "Figure1_Landscape"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEARCH_END_DATE = date(2026, 6, 1)

SHOW_GENAI_MARKER = True
GENAI_MARKER_YEAR = 2022.5

WRITE_STATIC_IMAGES = True
PNG_SCALE = 3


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

# High-contrast, publication-friendly palette.
CATEGORY_COLORS = {
    "Development/descriptive": "#B8C4CE",
    "Validation/reliability": "#6BAED6",
    "Feasibility/usability": "#74C69D",
    "Observational or qualitative": "#F4A261",
    "Nonrandomized comparative": "#9B72CF",
    "Randomized controlled": "#D1495B",
}


# =============================================================================
# JSONL HELPERS
# =============================================================================

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL records while preserving wrapper metadata."""
    if not path.exists():
        raise FileNotFoundError(f"RQ4 JSONL was not found: {path}")

    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc}"
                ) from exc

            if not isinstance(value, dict):
                raise ValueError(
                    f"Expected an object at {path}:{line_number}, "
                    f"found {type(value).__name__}."
                )

            records.append(value)

    return records


def get_payload(record: dict[str, Any]) -> dict[str, Any]:
    """
    Return the actual extraction payload.

    Combined files use:
        {"merge_record_id": "...", "payload": {...}}

    Ordinary files use:
        {"paper_id": "...", "article": {...}}
    """
    payload = record.get("payload")

    if isinstance(payload, dict):
        return payload

    return record


# =============================================================================
# ARTICLE-LEVEL DESIGN CLASSIFICATION
# =============================================================================

def classify_unit(unit: dict[str, Any]) -> str:
    """Classify one study unit by the strongest applicable evaluation design."""
    design = unit.get("evaluation_design", {}) or {}
    summary = unit.get("educational_effectiveness_summary", {}) or {}

    overall = str(design.get("overall_design_broad", "") or "")
    primary = str(design.get("primary_quantitative_design", "") or "")
    maturity = str(summary.get("evidence_maturity", "") or "")

    if (
        overall == "randomized_parallel_controlled"
        or primary == "randomized_parallel_controlled"
    ):
        return "Randomized controlled"

    if (
        overall == "nonrandomized_comparative"
        or primary in {
            "nonrandomized_controlled",
            "nonrandomized_comparative",
            "pre_post_with_nonrandomized_control",
            "historical_control",
            "quasi_experimental",
        }
    ):
        return "Nonrandomized comparative"

    if (
        overall in {
            "mixed_methods",
            "qualitative_only",
            "observational_descriptive",
        }
        or primary in {
            "single_group_pre_post",
            "single_group_post_only",
            "cross_sectional_descriptive",
            "survey_only",
        }
    ):
        return "Observational or qualitative"

    if (
        overall == "feasibility_or_usability"
        or maturity == "feasibility_usability_or_acceptability"
    ):
        return "Feasibility/usability"

    if (
        primary == "technical_benchmark"
        or maturity in {
            "technical_or_response_quality_testing",
            "validation_or_reliability_testing",
        }
    ):
        return "Validation/reliability"

    return "Development/descriptive"


def classify_article(payload: dict[str, Any]) -> str:
    """Assign each article its strongest represented evaluation design."""
    categories = [
        classify_unit(unit)
        for unit in payload.get("study_units", []) or []
        if isinstance(unit, dict)
    ]

    if not categories:
        return "Development/descriptive"

    return max(
        categories,
        key=lambda category: CATEGORY_PRIORITY[category],
    )


# =============================================================================
# DATA CONSTRUCTION
# =============================================================================

def build_article_dataframe(
    records: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Construct one row per article.

    Missing or invalid publication years are excluded and written to an audit.
    """
    included_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []

    for record_number, record in enumerate(records, start=1):
        payload = get_payload(record)
        article = payload.get("article", {}) or {}

        paper_id = (
            payload.get("paper_id")
            or record.get("merge_record_id")
            or f"record_{record_number:06d}"
        )

        year = article.get("publication_year_exact")

        if not isinstance(year, int):
            year = article.get("publication_year")

        if not isinstance(year, int):
            excluded_rows.append(
                {
                    "record_number": record_number,
                    "paper_id": paper_id,
                    "title": article.get("title"),
                    "doi": article.get("doi"),
                    "reason": "publication_year_missing_or_invalid",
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
                "design_category": classify_article(payload),
            }
        )

    return pd.DataFrame(included_rows), pd.DataFrame(excluded_rows)


def build_count_table(
    article_df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[int]]:
    """Create a continuous year-by-design count table."""
    if article_df.empty:
        raise RuntimeError("No articles with valid publication years were available.")

    minimum_year = int(article_df["publication_year"].min())
    maximum_year = int(article_df["publication_year"].max())

    years = list(range(minimum_year, maximum_year + 1))

    counts = (
        article_df.groupby(
            ["publication_year", "design_category"],
            observed=False,
        )
        .size()
        .unstack(fill_value=0)
        .reindex(
            index=years,
            columns=CATEGORY_ORDER,
            fill_value=0,
        )
    )

    counts.index.name = "publication_year"

    return counts, years


# =============================================================================
# PLOTLY FIGURE
# =============================================================================

def make_figure(
    counts: pd.DataFrame,
    years: list[int],
) -> go.Figure:
    """Create the annual stacked publication-trend chart.

    The standalone figure intentionally has no plot title or explanatory
    footnote. The article-level design legend is centered beneath the plotting
    area, and all labels use enlarged publication-ready typography.
    """
    totals = counts.sum(axis=1).astype(int)

    # Identify the final search year directly on the x axis so that no separate
    # explanatory line is required beneath the figure.
    tick_labels = [
        (
            f"{year}<br>(partial)"
            if year == SEARCH_END_DATE.year
            else str(year)
        )
        for year in years
    ]

    fig = go.Figure()

    for category in CATEGORY_ORDER:
        values = counts[category].astype(int).tolist()

        fig.add_trace(
            go.Bar(
                x=years,
                y=values,
                name=category,
                marker={
                    "color": CATEGORY_COLORS[category],
                    "line": {
                        "color": "white",
                        "width": 1.0,
                    },
                },
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + category
                    + ": %{y}<extra></extra>"
                ),
            )
        )

    # Exact annual totals above each stacked bar.
    label_offset = max(0.45, float(totals.max()) * 0.020)

    fig.add_trace(
        go.Scatter(
            x=years,
            y=totals + label_offset,
            mode="text",
            text=[
                str(value) if value > 0 else ""
                for value in totals
            ],
            textfont={
                "size": 18,
                "color": "#2F3542",
                "family": "Arial, Helvetica, sans-serif",
            },
            hoverinfo="skip",
            showlegend=False,
            cliponaxis=False,
        )
    )

    if (
        SHOW_GENAI_MARKER
        and years[0] <= GENAI_MARKER_YEAR <= years[-1] + 1
    ):
        fig.add_vline(
            x=GENAI_MARKER_YEAR,
            line_width=1.8,
            line_dash="dash",
            line_color="#5C677D",
        )

        fig.add_annotation(
            x=GENAI_MARKER_YEAR + 0.10,
            y=max(1, float(totals.max()) * 0.95),
            text=(
                "Wider public availability<br>"
                "of generative AI systems"
            ),
            showarrow=False,
            xanchor="left",
            yanchor="top",
            align="left",
            font={
                "size": 17,
                "color": "#4A4E69",
                "family": "Arial, Helvetica, sans-serif",
            },
            bgcolor="rgba(255,255,255,0.88)",
            borderpad=5,
        )

    y_max = max(1, float(totals.max()) * 1.22)

    fig.update_layout(
        template="plotly_white",
        barmode="stack",
        width=1450,
        height=900,
        xaxis={
            "title": {
                "text": "Publication year",
                "font": {"size": 23},
                "standoff": 18,
            },
            "tickmode": "array",
            "tickvals": years,
            "ticktext": tick_labels,
            "tickfont": {"size": 19},
            "showgrid": False,
            "zeroline": False,
            "showline": True,
            "linecolor": "#AEB8BE",
            "linewidth": 1.2,
            "ticks": "outside",
            "ticklen": 6,
            "tickwidth": 1.2,
            "tickcolor": "#AEB8BE",
            "automargin": True,
            "range": [years[0] - 0.65, years[-1] + 0.65],
        },
        yaxis={
            "title": {
                "text": "Number of included articles",
                "font": {"size": 23},
                "standoff": 18,
            },
            "tickfont": {"size": 19},
            "showgrid": True,
            "gridcolor": "rgba(120,130,140,0.22)",
            "gridwidth": 1.2,
            "zeroline": False,
            "showline": True,
            "linecolor": "#AEB8BE",
            "linewidth": 1.2,
            "ticks": "outside",
            "ticklen": 6,
            "tickwidth": 1.2,
            "tickcolor": "#AEB8BE",
            "automargin": True,
            "rangemode": "tozero",
            "range": [0, y_max],
            "dtick": 5 if totals.max() >= 20 else 1,
        },
        legend={
            "font": {
                "size": 18,
                "color": "#20242B",
                "family": "Arial, Helvetica, sans-serif",
            },
            "orientation": "h",
            "x": 0.5,
            "xanchor": "center",
            "y": -0.24,
            "yanchor": "top",
            "traceorder": "normal",
            "bgcolor": "rgba(255,255,255,0)",
            "borderwidth": 0,
            "itemsizing": "constant",
            "itemwidth": 42,
        },
        margin={
            "l": 135,
            "r": 45,
            "t": 40,
            "b": 235,
        },
        bargap=0.16,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={
            "family": "Arial, Helvetica, sans-serif",
            "size": 19,
            "color": "#20242B",
        },
    )

    return fig


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    records = load_jsonl(INPUT_JSONL)

    article_df, excluded_df = build_article_dataframe(records)

    if article_df.empty:
        raise RuntimeError(
            "No valid article-level records were available after year filtering."
        )

    counts, years = build_count_table(article_df)

    article_csv = (
        OUTPUT_DIR
        / "fig1_panel_b_annual_article_design_classification.csv"
    )
    counts_csv = (
        OUTPUT_DIR
        / "fig1_panel_b_annual_design_counts.csv"
    )
    excluded_csv = (
        OUTPUT_DIR
        / "fig1_panel_b_annual_excluded_missing_year.csv"
    )

    article_df.to_csv(
        article_csv,
        index=False,
        encoding="utf-8-sig",
    )

    counts.reset_index().to_csv(
        counts_csv,
        index=False,
        encoding="utf-8-sig",
    )

    excluded_df.to_csv(
        excluded_csv,
        index=False,
        encoding="utf-8-sig",
    )

    fig = make_figure(
        counts=counts,
        years=years,
    )

    html_path = (
        OUTPUT_DIR
        / "fig1_panel_b_publication_growth.html"
    )
    png_path = (
        OUTPUT_DIR
        / "fig1_panel_b_publication_growth.png"
    )
    pdf_path = (
        OUTPUT_DIR
        / "fig1_panel_b_publication_growth.pdf"
    )

    fig.write_html(
        html_path,
        include_plotlyjs="cdn",
        full_html=True,
    )

    static_export_success = False

    if WRITE_STATIC_IMAGES:
        try:
            fig.write_image(
                png_path,
                scale=PNG_SCALE,
            )
            fig.write_image(
                pdf_path,
            )
            static_export_success = True

        except Exception as exc:
            print(
                "\n[WARNING] Interactive HTML was created, but static PNG/PDF "
                "export failed."
            )
            print(f"[WARNING] {type(exc).__name__}: {exc}")
            print(
                "[WARNING] Install or update the export dependencies with:\n"
                "          pip install -U plotly kaleido"
            )

    print("\n" + "=" * 76)
    print("FIGURE 1B ANNUAL PUBLICATION TREND")
    print("=" * 76)
    print(f"Input: {INPUT_JSONL}")
    print(f"Combined records loaded: {len(records)}")
    print(f"Articles plotted: {len(article_df)}")
    print(f"Articles excluded because year was unavailable: {len(excluded_df)}")

    print("\nArticle-level design categories:")
    print(
        article_df["design_category"]
        .value_counts()
        .reindex(CATEGORY_ORDER, fill_value=0)
        .to_string()
    )

    print("\nAnnual totals:")
    print(
        counts.sum(axis=1)
        .rename("articles")
        .to_string()
    )

    print("\nOutputs:")
    print(f"Article data: {article_csv}")
    print(f"Annual count table: {counts_csv}")
    print(f"Missing-year audit: {excluded_csv}")
    print(f"Interactive figure: {html_path}")

    if static_export_success:
        print(f"PNG: {png_path}")
        print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
