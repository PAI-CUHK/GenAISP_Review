#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Polygon,
    FancyBboxPatch,
    FancyArrowPatch,
)

# =============================================================================
# Hard-coded paths
# =============================================================================

PRIMARY_INPUT = Path(
    "/media/disk1/huiziyu/AIPatientReview/"
    "AIPatientReview_Server/LabelResults/Full/"
    "combined_automatic_manual_extractions/latest/jsonl/"
    "combined_rq5_rq6.jsonl"
)

FALLBACK_INPUT = Path(
    "/mnt/data/combined_rq5_rq6.jsonl"
)

PRIMARY_OUTPUT = Path(
    "/media/disk1/huiziyu/AIPatientReview/"
    "AIPatientReview_Server/LabelResults/Full/"
    "combined_automatic_manual_extractions/latest/"
    "Figures/Figure5_Risk_Pyramid"
)

FALLBACK_OUTPUT = Path(
    "/mnt/data/Figure5_Risk_Pyramid"
)

INPUT_JSONL = (
    PRIMARY_INPUT
    if PRIMARY_INPUT.exists()
    else FALLBACK_INPUT
)

if PRIMARY_OUTPUT.parent.exists() and INPUT_JSONL == PRIMARY_INPUT:
    OUTPUT_DIR = PRIMARY_OUTPUT
else:
    OUTPUT_DIR = FALLBACK_OUTPUT

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURE_BASENAME = "Figure5A_Risk_Pyramid"
FIG_DPI = 500

# =============================================================================
# Global typography
# =============================================================================

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 18,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

# =============================================================================
# Pyramid structure
# =============================================================================

PYRAMID_TIERS = [
    {
        "title": "DIRECT POTENTIAL HARM",
        "subtitle": (
            "Safety-critical risks closest to direct adverse consequences"
        ),
        "subdomains": [
            "Emergency recognition and escalation",
            "Learner distress and psychological harm",
            "Invalid automated feedback or scoring",
        ],
        "y0": 9.30,
        "y1": 11.70,
        "columns": 1,
    },
    {
        "title": "CLINICAL AND EDUCATIONAL INTEGRITY",
        "subtitle": (
            "Risks affecting accuracy, fidelity, validity, and reliability"
        ),
        "subdomains": [
            "Hallucination and factual inaccuracy",
            "Clinical inconsistency",
            "Patient-role fidelity and misrepresentation",
            "Technical reliability and availability",
            "Model and version instability",
            "Assessment integrity and gaming",
        ],
        "y0": 6.40,
        "y1": 9.30,
        "columns": 2,
    },
    {
        "title": "HUMAN, ETHICAL, AND EQUITY RISKS",
        "subtitle": (
            "Risks arising through human–AI interaction and unequal access "
            "or performance"
        ),
        "subdomains": [
            "Learner overreliance and automation bias",
            "Bias and representativeness",
            "Cultural and linguistic appropriateness",
            "Accessibility and the digital divide",
            "AI transparency and disclosure",
            "Professionalism and boundary risks",
        ],
        "y0": 3.45,
        "y1": 6.40,
        "columns": 2,
    },
    {
        "title": "DATA, INFRASTRUCTURE, AND GOVERNANCE",
        "subtitle": (
            "Foundational risks shaping safe and responsible deployment"
        ),
        "subdomains": [
            "Privacy and data governance",
            "Security and access control",
            "External vendor and API exposure",
            "Consent and participant rights",
            "Intellectual property and data provenance",
            "Other cross-cutting risks",
        ],
        "y0": 0.45,
        "y1": 3.45,
        "columns": 2,
    },
]

PYRAMID_SUBDOMAIN_ORDER = [
    subdomain
    for tier in PYRAMID_TIERS
    for subdomain in tier["subdomains"]
]

# =============================================================================
# Publication-style colors
# =============================================================================

TIER_STYLES = [
    {
        "fill": "#E9A9A5",
        "edge": "#A94F4A",
        "title": "#6E302D",
        "subtitle": "#6C4441",
        "card_fill": "#FFF9F8",
        "card_edge": "#C87873",
        "accent": "#A94F4A",
    },
    {
        "fill": "#EBCB91",
        "edge": "#A87528",
        "title": "#6A4917",
        "subtitle": "#6C5832",
        "card_fill": "#FFFBF3",
        "card_edge": "#C99A50",
        "accent": "#A87528",
    },
    {
        "fill": "#BFD9C7",
        "edge": "#5F8B6E",
        "title": "#315A40",
        "subtitle": "#496354",
        "card_fill": "#F7FCF8",
        "card_edge": "#82A98E",
        "accent": "#5F8B6E",
    },
    {
        "fill": "#B9CEE3",
        "edge": "#587A9C",
        "title": "#304F6A",
        "subtitle": "#485F75",
        "card_fill": "#F7FAFD",
        "card_edge": "#7797B6",
        "accent": "#587A9C",
    },
]

# =============================================================================
# Risk-domain classification
# =============================================================================

def classify_risk_subdomain(
    record: dict,
) -> str:
    """
    Map one extracted safety-issue record to one conceptual display subdomain.

    The figure itself does not show the resulting counts. This mapping is kept
    for record-level audit and reproducibility.
    """

    broad = str(
        record.get("domain_broad") or ""
    ).lower()

    text = " ".join(
        str(value or "")
        for value in [
            record.get("issue_description"),
            record.get("mitigation_description"),
            record.get("result_or_incident_frequency"),
            record.get("affected_group_or_context"),
        ]
    ).lower()

    # -------------------------------------------------------------------------
    # Direct potential harm
    # -------------------------------------------------------------------------

    if broad == "failure_to_escalate_or_recognize_emergency":
        return "Emergency recognition and escalation"

    if broad == "patient_or_learner_distress":
        return "Learner distress and psychological harm"

    if broad == "assessment_integrity_or_gaming":
        if any(
            term in text
            for term in [
                "score",
                "scoring",
                "feedback",
                "rubric",
                "grade",
                "assessment decision",
            ]
        ):
            return "Invalid automated feedback or scoring"

        return "Assessment integrity and gaming"

    # -------------------------------------------------------------------------
    # Clinical and educational integrity
    # -------------------------------------------------------------------------

    if broad == "clinical_accuracy_and_hallucination":
        if any(
            term in text
            for term in [
                "inconsisten",
                "discordan",
                "mismatch",
                "conflict",
                "contradict",
            ]
        ):
            return "Clinical inconsistency"

        return "Hallucination and factual inaccuracy"

    if broad == "misrepresentation_or_deception":
        return "Patient-role fidelity and misrepresentation"

    if broad == "technical_reliability_or_availability":
        if (
            any(
                term in text
                for term in [
                    "score",
                    "scoring",
                    "feedback",
                    "rubric",
                    "grade",
                ]
            )
            and any(
                term in text
                for term in [
                    "inconsisten",
                    "mismatch",
                    "discordan",
                    "error",
                    "invalid",
                ]
            )
        ):
            return "Invalid automated feedback or scoring"

        if any(
            term in text
            for term in [
                "role drift",
                "out of character",
                "in-character",
                "patient role",
                "unnatural",
                "atypical phrasing",
                "patient could not realistically",
            ]
        ):
            return "Patient-role fidelity and misrepresentation"

        if any(
            term in text
            for term in [
                "version",
                "model drift",
                "provider change",
                "deprecated",
                "instability",
                "unstable",
            ]
        ):
            return "Model and version instability"

        if any(
            term in text
            for term in [
                "inconsisten",
                "discordan",
                "mismatch",
                "contradict",
                "unreliable",
            ]
        ):
            return "Clinical inconsistency"

        return "Technical reliability and availability"

    # -------------------------------------------------------------------------
    # Human, ethical, and equity risks
    # -------------------------------------------------------------------------

    if broad == "overreliance_or_automation_bias":
        return "Learner overreliance and automation bias"

    if broad == "bias_fairness_or_discrimination":
        return "Bias and representativeness"

    if broad == "cultural_or_linguistic_safety":
        return "Cultural and linguistic appropriateness"

    if broad == "accessibility_or_digital_divide":
        return "Accessibility and the digital divide"

    if broad == "professionalism_or_boundary_risk":
        return "Professionalism and boundary risks"

    if broad == "consent_or_transparency":
        if any(
            term in text
            for term in [
                "consent",
                "withdraw",
                "voluntary participation",
                "participant informed",
            ]
        ):
            return "Consent and participant rights"

        return "AI transparency and disclosure"

    # -------------------------------------------------------------------------
    # Data, infrastructure, and governance
    # -------------------------------------------------------------------------

    if broad == "privacy_confidentiality_or_data_security":
        if any(
            term in text
            for term in [
                "vendor",
                "api",
                "third-party",
                "third party",
                "external service",
                "cloud",
            ]
        ):
            return "External vendor and API exposure"

        if any(
            term in text
            for term in [
                "security",
                "authentication",
                "access control",
                "breach",
                "cyber",
                "secure storage",
            ]
        ):
            return "Security and access control"

        return "Privacy and data governance"

    if broad == "intellectual_property_or_data_provenance":
        return "Intellectual property and data provenance"

    return "Other cross-cutting risks"

# =============================================================================
# Load and audit the RQ5/RQ6 extraction
# =============================================================================

def load_and_classify_records(
    path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Load included articles and classify all safety-issue records.

    Returns
    -------
    audit_df
        Record-level audit table.

    metadata
        Article, study-unit, and raw-record totals.
    """

    if not path.exists():
        raise FileNotFoundError(
            "RQ5/RQ6 JSONL was not found.\n"
            f"Primary path: {PRIMARY_INPUT}\n"
            f"Fallback path: {FALLBACK_INPUT}"
        )

    audit_rows: list[dict] = []

    included_articles: set[str] = set()
    included_study_units: set[str] = set()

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

            outer = json.loads(line)
            payload = outer.get("payload", {})

            eligibility = payload.get(
                "eligibility",
                {},
            )

            if eligibility.get("decision") != "include":
                continue

            paper_id = str(
                payload.get("paper_id") or ""
            )

            included_articles.add(paper_id)

            article = payload.get(
                "article",
                {},
            )

            for study_unit in payload.get(
                "study_units",
                [],
            ):
                study_id = str(
                    study_unit.get("study_id") or ""
                )

                system_id = str(
                    study_unit.get("system_id") or ""
                )

                evaluation_id = str(
                    study_unit.get("evaluation_id") or ""
                )

                study_key = "::".join(
                    [
                        paper_id,
                        study_id,
                        evaluation_id,
                    ]
                )

                included_study_units.add(
                    study_key
                )

                for record in study_unit.get(
                    "safety_issue_records",
                    [],
                ):
                    audit_rows.append(
                        {
                            "paper_id": paper_id,
                            "article_title": article.get(
                                "title"
                            ),
                            "study_key": study_key,
                            "study_id": study_id,
                            "system_id": system_id,
                            "evaluation_id": evaluation_id,
                            "raw_domain": record.get(
                                "domain_broad"
                            ),
                            "display_subdomain": (
                                classify_risk_subdomain(
                                    record
                                )
                            ),
                            "reporting_treatment": record.get(
                                "reporting_treatment"
                            ),
                            "observed_or_hypothesized": record.get(
                                "observed_or_hypothesized"
                            ),
                            "issue_description": record.get(
                                "issue_description"
                            ),
                            "mitigation_description": record.get(
                                "mitigation_description"
                            ),
                            "result_or_incident_frequency": record.get(
                                "result_or_incident_frequency"
                            ),
                            "pdf_page": record.get(
                                "pdf_page"
                            ),
                            "printed_page": record.get(
                                "printed_page"
                            ),
                            "source_jsonl_line": line_number,
                        }
                    )

    audit_df = pd.DataFrame(
        audit_rows
    )

    if audit_df.empty:
        raise RuntimeError(
            "No included safety-issue records were found."
        )

    metadata = {
        "included_articles": len(
            included_articles
        ),
        "included_study_units": len(
            included_study_units
        ),
        "raw_safety_records": len(
            audit_df
        ),
    }

    return audit_df, metadata

# =============================================================================
# Geometry helpers
# =============================================================================

def pyramid_half_width(
    y: float,
) -> float:
    """
    Return the pyramid half-width at a given vertical coordinate.
    """

    y_base = 0.45
    y_top = 11.70

    half_width_base = 8.10
    half_width_top = 3.15

    proportion = (
        (y - y_base)
        / (y_top - y_base)
    )

    return (
        half_width_base
        + (
            half_width_top
            - half_width_base
        )
        * proportion
    )


def wrap_subdomain_label(
    label: str,
    card_width: float,
) -> str:
    """
    Wrap subdomain labels according to available card width.
    """

    if card_width >= 6.0:
        wrap_width = 43
    elif card_width >= 4.8:
        wrap_width = 34
    elif card_width >= 3.8:
        wrap_width = 27
    else:
        wrap_width = 22

    return "\n".join(
        textwrap.wrap(
            label,
            width=wrap_width,
            break_long_words=False,
            break_on_hyphens=False,
        )
    )


def add_subdomain_card(
    ax,
    x: float,
    y: float,
    width: float,
    height: float,
    label: str,
    card_fill: str,
    card_edge: str,
    accent_color: str,
) -> None:
    """
    Draw one subdomain card with large text and a colored accent strip.
    """

    card = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=(
            "round,pad=0.025,"
            "rounding_size=0.075"
        ),
        facecolor=card_fill,
        edgecolor=card_edge,
        linewidth=1.35,
        zorder=3,
    )

    ax.add_patch(card)

    accent_width = min(
        0.13,
        width * 0.035,
    )

    accent = FancyBboxPatch(
        (
            x + 0.045,
            y + 0.10,
        ),
        accent_width,
        max(
            0.12,
            height - 0.20,
        ),
        boxstyle=(
            "round,pad=0.002,"
            "rounding_size=0.025"
        ),
        facecolor=accent_color,
        edgecolor="none",
        zorder=4,
    )

    ax.add_patch(accent)

    wrapped_label = wrap_subdomain_label(
        label,
        width,
    )

    if width >= 6.0:
        fontsize = 13.2
    elif width >= 4.8:
        fontsize = 12.4
    elif width >= 3.8:
        fontsize = 11.8
    else:
        fontsize = 11.0

    if len(label) > 42:
        fontsize -= 0.3

    ax.text(
        x + accent_width + 0.21,
        y + height / 2,
        wrapped_label,
        ha="left",
        va="center",
        fontsize=fontsize,
        fontweight="semibold",
        color="#202020",
        linespacing=1.12,
        zorder=5,
    )

# =============================================================================
# Main figure
# =============================================================================

def build_risk_pyramid(
    metadata: dict,
) -> None:
    """
    Generate the publication-style conceptual risk pyramid.
    """

    center_x = 9.0

    fig, ax = plt.subplots(
        figsize=(19, 13),
    )

    ax.set_xlim(
        0,
        18,
    )

    ax.set_ylim(
        0,
        13.25,
    )

    ax.axis("off")

    # -------------------------------------------------------------------------
    # Title area
    # -------------------------------------------------------------------------

    # ax.text(
    #     0.45,
    #     12.90,
    #     (
    #         "Figure 5A. Risk pyramid for generative AI-powered "
    #         "simulated patients"
    #     ),
    #     ha="left",
    #     va="center",
    #     fontsize=22,
    #     fontweight="bold",
    #     color="#151515",
    # )

    # ax.text(
    #     0.45,
    #     12.48,
    #     (
    #         "Risk domains organized by proximity to direct "
    #         "potential harm"
    #     ),
    #     ha="left",
    #     va="center",
    #     fontsize=13.0,
    #     color="#454545",
    # )

    # ax.text(
    #     17.40,
    #     12.48,
    #     (
    #         f"{metadata['included_articles']} included articles"
    #         f"  ·  "
    #         f"{metadata['included_study_units']} study units"
    #     ),
    #     ha="right",
    #     va="center",
    #     fontsize=9.8,
    #     color="#666666",
    # )

    # -------------------------------------------------------------------------
    # Pyramid tiers
    # -------------------------------------------------------------------------

    for tier_index, tier in enumerate(
        PYRAMID_TIERS
    ):
        style = TIER_STYLES[
            tier_index
        ]

        y0 = tier["y0"]
        y1 = tier["y1"]

        coordinates = [
            [
                center_x
                - pyramid_half_width(y0),
                y0,
            ],
            [
                center_x
                + pyramid_half_width(y0),
                y0,
            ],
            [
                center_x
                + pyramid_half_width(y1),
                y1,
            ],
            [
                center_x
                - pyramid_half_width(y1),
                y1,
            ],
        ]

        polygon = Polygon(
            coordinates,
            closed=True,
            facecolor=style["fill"],
            edgecolor="white",
            linewidth=3.4,
            zorder=1,
        )

        ax.add_patch(
            polygon
        )

        # Tier heading
        ax.text(
            center_x,
            y1 - 0.21,
            tier["title"],
            ha="center",
            va="top",
            fontsize=14.8,
            fontweight="bold",
            color=style["title"],
            zorder=2,
        )

        # Tier subtitle
        ax.text(
            center_x,
            y1 - 0.65,
            tier["subtitle"],
            ha="center",
            va="top",
            fontsize=10.0,
            fontweight="medium",
            color=style["subtitle"],
            zorder=2,
        )

        subdomains = tier[
            "subdomains"
        ]

        columns = tier[
            "columns"
        ]

        rows = math.ceil(
            len(subdomains)
            / columns
        )

        content_top = y1 - 1.13
        content_bottom = y0 + 0.24

        row_gap = 0.16
        column_gap = 0.22

        card_height = (
            content_top
            - content_bottom
            - row_gap * (rows - 1)
        ) / rows

        tier_midpoint = (
            y0 + y1
        ) / 2

        available_width = (
            2
            * pyramid_half_width(
                tier_midpoint
            )
            - 0.78
        )

        card_width = (
            available_width
            - column_gap * (columns - 1)
        ) / columns

        first_x = (
            center_x
            - available_width / 2
        )

        for index, subdomain in enumerate(
            subdomains
        ):
            row_index = (
                index // columns
            )

            column_index = (
                index % columns
            )

            x = (
                first_x
                + column_index
                * (
                    card_width
                    + column_gap
                )
            )

            y = (
                content_top
                - (row_index + 1)
                * card_height
                - row_index
                * row_gap
            )

            add_subdomain_card(
                ax=ax,
                x=x,
                y=y,
                width=card_width,
                height=card_height,
                label=subdomain,
                card_fill=style[
                    "card_fill"
                ],
                card_edge=style[
                    "card_edge"
                ],
                accent_color=style[
                    "accent"
                ],
            )

    # -------------------------------------------------------------------------
    # Direction indicator
    # -------------------------------------------------------------------------

    direction_arrow = FancyArrowPatch(
        (
            17.28,
            1.05,
        ),
        (
            17.28,
            11.30,
        ),
        arrowstyle="-|>",
        mutation_scale=17,
        linewidth=1.5,
        color="#525252",
        zorder=6,
    )

    ax.add_patch(
        direction_arrow
    )

    ax.text(
        17.62,
        6.20,
        "Closer to direct potential harm",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="medium",
        color="#454545",
    )

    # -------------------------------------------------------------------------
    # Figure note
    # -------------------------------------------------------------------------

    # ax.text(
    #     0.45,
    #     0.05,
    #     (
    #         "Conceptual framework. Placement indicates proximity to direct "
    #         "potential harm rather than frequency, validated severity, or "
    #         "relative importance. Foundational governance risks may influence "
    #         "all higher levels."
    #     ),
    #     ha="left",
    #     va="bottom",
    #     fontsize=9.0,
    #     color="#555555",
    # )

    plt.tight_layout(
        pad=0.30
    )

    # -------------------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------------------

    for extension in [
        "png",
        "pdf",
        "svg",
    ]:
        output_path = (
            OUTPUT_DIR
            / f"{FIGURE_BASENAME}.{extension}"
        )

        if extension == "png":
            fig.savefig(
                output_path,
                dpi=FIG_DPI,
                bbox_inches="tight",
                facecolor="white",
            )
        else:
            fig.savefig(
                output_path,
                bbox_inches="tight",
                facecolor="white",
            )

    plt.close(fig)

# =============================================================================
# Audit outputs
# =============================================================================

def write_audit_outputs(
    audit_df: pd.DataFrame,
    metadata: dict,
) -> None:
    """
    Save record-level classification and a concise audit summary.
    """

    record_output = (
        OUTPUT_DIR
        / f"{FIGURE_BASENAME}_Record_Audit.csv"
    )

    audit_df.to_csv(
        record_output,
        index=False,
    )

    unique_subdomain_counts = (
        audit_df.drop_duplicates(
            subset=[
                "study_key",
                "display_subdomain",
            ]
        )
        .groupby(
            "display_subdomain"
        )["study_key"]
        .nunique()
        .reindex(
            PYRAMID_SUBDOMAIN_ORDER
        )
        .fillna(0)
        .astype(int)
    )

    audit_lines = [
        "=" * 100,
        "FIGURE 5A CONCEPTUAL RISK PYRAMID AUDIT",
        "=" * 100,
        f"Input JSONL: {INPUT_JSONL}",
        f"Output directory: {OUTPUT_DIR}",
        (
            "Included articles: "
            f"{metadata['included_articles']}"
        ),
        (
            "Included study units: "
            f"{metadata['included_study_units']}"
        ),
        (
            "Raw safety-issue records: "
            f"{metadata['raw_safety_records']}"
        ),
        "",
        "UNIQUE STUDY UNITS BY CONCEPTUAL SUBDOMAIN",
        "-" * 100,
    ]

    for subdomain, count in (
        unique_subdomain_counts.items()
    ):
        audit_lines.append(
            f"{subdomain}: {count}"
        )

    audit_lines.extend(
        [
            "",
            "FIGURE INTERPRETATION",
            "-" * 100,
            (
                "The figure is conceptual. It intentionally excludes numeric "
                "counts, treatment-status colors, evidence-frequency bars, "
                "and count badges."
            ),
            (
                "Pyramid placement represents conceptual proximity to direct "
                "potential harm. It is not a validated severity score and "
                "does not indicate that foundational governance risks are "
                "less important."
            ),
            "=" * 100,
        ]
    )

    audit_path = (
        OUTPUT_DIR
        / f"{FIGURE_BASENAME}_Audit.txt"
    )

    audit_path.write_text(
        "\n".join(
            audit_lines
        ),
        encoding="utf-8",
    )

# =============================================================================
# Main
# =============================================================================

def main() -> None:
    audit_df, metadata = (
        load_and_classify_records(
            INPUT_JSONL
        )
    )

    build_risk_pyramid(
        metadata
    )

    write_audit_outputs(
        audit_df=audit_df,
        metadata=metadata,
    )

    print("=" * 100)
    print("FIGURE 5A CONCEPTUAL RISK PYRAMID COMPLETE")
    print("=" * 100)
    print(f"Input: {INPUT_JSONL}")
    print(
        "Included articles: "
        f"{metadata['included_articles']}"
    )
    print(
        "Included study units: "
        f"{metadata['included_study_units']}"
    )
    print(f"Output directory: {OUTPUT_DIR}")
    print("")
    print("Generated files:")
    print(
        f"  {OUTPUT_DIR / (FIGURE_BASENAME + '.png')}"
    )
    print(
        f"  {OUTPUT_DIR / (FIGURE_BASENAME + '.pdf')}"
    )
    print(
        f"  {OUTPUT_DIR / (FIGURE_BASENAME + '.svg')}"
    )
    print(
        f"  {OUTPUT_DIR / (FIGURE_BASENAME + '_Record_Audit.csv')}"
    )
    print(
        f"  {OUTPUT_DIR / (FIGURE_BASENAME + '_Audit.txt')}"
    )
    print("=" * 100)


if __name__ == "__main__":
    main()