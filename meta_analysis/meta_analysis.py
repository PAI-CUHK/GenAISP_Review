#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t


# =============================================================================
# 1. Output settings
# =============================================================================
OUTPUT_DIR = Path(__file__).resolve().parent

PNG_PATH = OUTPUT_DIR / "AI_SP_Forest_Plot_Large_Readable_Text_All_Columns_v2.png"
PDF_PATH = OUTPUT_DIR / "AI_SP_Forest_Plot_Large_Readable_Text_All_Columns_v2.pdf"
CSV_PATH = OUTPUT_DIR / "AI_SP_Pooled_Estimates_Large_Readable_Text_All_Columns_v2.csv"

STUDY_EFFECTS: list[dict[str, Any]] = [
    # -------------------------------------------------------------------------
    # History taking and information gathering
    # -------------------------------------------------------------------------
    {
        "domain": "History Taking & Information Gathering",
        "study": "Gao et al. (2026)",
        "design": "Randomized parallel",
        "design_group": "comparative",
        "effect": 1.005,
        "lower": 0.356,
        "upper": 1.653,
    },
    {
        "domain": "History Taking & Information Gathering",
        "study": "Borg et al. (2026)",
        "design": "Nonrandomized comparative",
        "design_group": "comparative",
        "effect": 0.743,
        "lower": 0.367,
        "upper": 1.120,
    },
    {
        "domain": "History Taking & Information Gathering",
        "study": "Luo et al. (2025)",
        "design": "Nonrandomized comparative",
        "design_group": "comparative",
        "effect": 1.135,
        "lower": 0.677,
        "upper": 1.593,
    },
    {
        "domain": "History Taking & Information Gathering",
        "study": "Xu et al. (2026)",
        "design": "Historical control",
        "design_group": "comparative",
        "effect": 0.858,
        "lower": 0.204,
        "upper": 1.512,
    },
    {
        "domain": "History Taking & Information Gathering",
        "study": "Aljedaani et al. (2026)",
        "design": "Nonrandomized comparative",
        "design_group": "comparative",
        "effect": 0.351,
        "lower": 0.129,
        "upper": 0.574,
    },
    {
        "domain": "History Taking & Information Gathering",
        "study": "Sindhvananda et al. (2026)",
        "design": "Single-group pre-post",
        "design_group": "single_group_prepost",
        "effect": 1.869,
        "lower": 1.227,
        "upper": 2.511,
    },
    {
        "domain": "History Taking & Information Gathering",
        "study": "McCarrick et al. (2025)",
        "design": "Cluster-randomized pre-post",
        "design_group": "single_group_prepost",
        "effect": 0.364,
        "lower": 0.067,
        "upper": 0.660,
    },

    # -------------------------------------------------------------------------
    # Communication and empathy
    # -------------------------------------------------------------------------
    {
        "domain": "Communication & Empathy",
        "study": "Sun et al. (2026)",
        "design": "Randomized parallel",
        "design_group": "comparative",
        "effect": 0.512,
        "lower": 0.075,
        "upper": 0.948,
    },
    {
        "domain": "Communication & Empathy",
        "study": "Xie et al. (2026)",
        "design": "Randomized rank-based",
        "design_group": "comparative",
        "effect": 1.507,
        "lower": 0.794,
        "upper": 2.221,
    },
    {
        "domain": "Communication & Empathy",
        "study": "Chen et al. (2026)",
        "design": "Randomized parallel",
        "design_group": "comparative",
        "effect": 0.951,
        "lower": 0.492,
        "upper": 1.410,
    },
    {
        "domain": "Communication & Empathy",
        "study": "Karnieli-Miller et al. (2026)",
        "design": "Single-group pre-post",
        "design_group": "single_group_prepost",
        "effect": 0.943,
        "lower": 0.707,
        "upper": 1.178,
    },
    {
        "domain": "Communication & Empathy",
        "study": "Suárez-García et al. (2025)",
        "design": "Single-group pre-post",
        "design_group": "single_group_prepost",
        "effect": 2.495,
        "lower": 1.774,
        "upper": 3.216,
    },
    {
        "domain": "Communication & Empathy",
        "study": "Sanz et al. (2025)",
        "design": "Single-group pre-post",
        "design_group": "single_group_prepost",
        "effect": 0.023,
        "lower": -0.320,
        "upper": 0.366,
    },

    # -------------------------------------------------------------------------
    # OSCE global assessment and overall competence
    # -------------------------------------------------------------------------
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "study": "Shen et al. (2026)",
        "design": "Randomized change-score",
        "design_group": "comparative",
        "effect": 1.689,
        "lower": 1.181,
        "upper": 2.198,
    },
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "study": "Liu et al. (2026)",
        "design": "Propensity-score matched",
        "design_group": "comparative",
        "effect": 0.246,
        "lower": 0.088,
        "upper": 0.404,
    },
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "study": "Hong et al. (2025)",
        "design": "Randomized repeated measures",
        "design_group": "comparative",
        "effect": 0.656,
        "lower": 0.256,
        "upper": 1.056,
    },
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "study": "Yamamoto et al. (2024)",
        "design": "Historical control",
        "design_group": "comparative",
        "effect": 0.480,
        "lower": 0.097,
        "upper": 0.862,
    },
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "study": "Byun et al. (2026)",
        "design": "Single-group pre-post perception",
        "design_group": "single_group_prepost",
        "effect": 0.953,
        "lower": 0.450,
        "upper": 1.455,
    },

    # -------------------------------------------------------------------------
    # Clinical reasoning and diagnostic performance
    # -------------------------------------------------------------------------
    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "study": "Esmail & Concannon (2025)",
        "design": "Nonrandomized controlled",
        "design_group": "comparative",
        "effect": 0.227,
        "lower": -0.275,
        "upper": 0.729,
    },
    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "study": "Shen et al. (2026)",
        "design": "Randomized change-score",
        "design_group": "comparative",
        "effect": 1.628,
        "lower": 1.124,
        "upper": 2.132,
    },
    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "study": "Brügge et al. (2024)",
        "design": "Randomized feedback comparison",
        "design_group": "comparative",
        "effect": 0.954,
        "lower": 0.078,
        "upper": 1.830,
    },
    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "study": "Psychiatric CR trial (2026)",
        "design": "Single-group pre-post",
        "design_group": "single_group_prepost",
        "effect": 0.937,
        "lower": 0.528,
        "upper": 1.345,
    },
]


DOMAIN_ORDER = [
    "History Taking & Information Gathering",
    "Communication & Empathy",
    "OSCE Global Assessment & Overall Competence",
    "Clinical Reasoning & Diagnostic Performance",
]


# =============================================================================
# 3. Statistical functions
# =============================================================================
Z_975 = 1.959963984540054


def add_sampling_variance(records: list[dict[str, Any]]) -> None:
    """Reconstruct each effect's sampling variance from its 95% CI."""
    for record in records:
        standard_error = (
            float(record["upper"]) - float(record["lower"])
        ) / (2.0 * Z_975)

        if not math.isfinite(standard_error) or standard_error <= 0:
            raise ValueError(
                f"Invalid confidence interval for {record['study']}: "
                f"{record['lower']} to {record['upper']}"
            )

        record["variance"] = standard_error**2


def reml_objective(
    tau_squared: float,
    effects: np.ndarray,
    variances: np.ndarray,
) -> float:
    """Restricted negative log-likelihood, up to an additive constant."""
    weights = 1.0 / (variances + tau_squared)
    pooled = np.sum(weights * effects) / np.sum(weights)
    residuals = effects - pooled

    return 0.5 * (
        np.sum(np.log(variances + tau_squared))
        + np.log(np.sum(weights))
        + np.sum(weights * residuals**2)
    )


def random_effects_modified_hk(
    records: list[dict[str, Any]],
) -> dict[str, float | int]:
    """
    REML random-effects model with modified Hartung-Knapp confidence interval.
    """
    if len(records) < 2:
        raise ValueError("At least two effects are required for pooling.")

    effects = np.asarray(
        [float(record["effect"]) for record in records],
        dtype=float,
    )
    variances = np.asarray(
        [float(record["variance"]) for record in records],
        dtype=float,
    )
    number_of_effects = len(records)

    upper_bound = max(
        10.0,
        float(np.var(effects, ddof=1) * 20.0 + np.max(variances)),
    )

    optimization = minimize_scalar(
        reml_objective,
        bounds=(0.0, upper_bound),
        args=(effects, variances),
        method="bounded",
        options={"xatol": 1e-12},
    )

    tau_squared = max(0.0, float(optimization.x))
    random_weights = 1.0 / (variances + tau_squared)
    pooled_effect = float(
        np.sum(random_weights * effects) / np.sum(random_weights)
    )

    residuals = effects - pooled_effect
    hartung_knapp_scale = float(
        np.sum(random_weights * residuals**2) / (number_of_effects - 1)
    )

    # Modified HK: do not allow the variance scale to fall below 1.
    modified_scale = max(1.0, hartung_knapp_scale)
    pooled_standard_error = math.sqrt(
        modified_scale / float(np.sum(random_weights))
    )

    critical_value = float(
        student_t.ppf(0.975, df=number_of_effects - 1)
    )
    lower = pooled_effect - critical_value * pooled_standard_error
    upper = pooled_effect + critical_value * pooled_standard_error

    fixed_weights = 1.0 / variances
    fixed_pooled = float(
        np.sum(fixed_weights * effects) / np.sum(fixed_weights)
    )
    q_statistic = float(
        np.sum(fixed_weights * (effects - fixed_pooled) ** 2)
    )

    if q_statistic > 0:
        i_squared = max(
            0.0,
            (
                q_statistic - (number_of_effects - 1)
            ) / q_statistic * 100.0,
        )
    else:
        i_squared = 0.0

    return {
        "k": number_of_effects,
        "estimate": pooled_effect,
        "lower": lower,
        "upper": upper,
        "tau_squared": tau_squared,
        "i_squared": i_squared,
    }


def calculate_pooled_estimates(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, float | int]]:
    """Calculate one pooled estimate for each outcome domain."""
    pooled_results: dict[str, dict[str, float | int]] = {}

    for domain in DOMAIN_ORDER:
        domain_records = [
            record for record in records
            if record["domain"] == domain
        ]
        pooled_results[domain] = random_effects_modified_hk(
            domain_records
        )

    return pooled_results


# =============================================================================
# 4. Forest-plot helpers
# =============================================================================
def wrap_domain_label(domain: str) -> str:
    """Wrap long domain headings without removing or merging any columns."""
    replacements = {
        "History Taking & Information Gathering":
            "HISTORY TAKING & INFORMATION GATHERING",
        "Communication & Empathy":
            "COMMUNICATION & EMPATHY",
        "OSCE Global Assessment & Overall Competence":
            "OSCE GLOBAL ASSESSMENT & OVERALL COMPETENCE",
        "Clinical Reasoning & Diagnostic Performance":
            "CLINICAL REASONING & DIAGNOSTIC PERFORMANCE",
    }
    return replacements.get(domain, domain.upper())

def wrap_design_label(design: str) -> str:
    """Keep design labels as single-line text."""
    return design


def add_diamond(
    axis: plt.Axes,
    estimate: float,
    lower: float,
    upper: float,
    y_position: float,
) -> None:
    """Draw a true pooled-estimate diamond spanning the confidence interval."""
    half_height = 0.34

    diamond = Polygon(
        [
            (lower, y_position),
            (estimate, y_position + half_height),
            (upper, y_position),
            (estimate, y_position - half_height),
        ],
        closed=True,
        facecolor="#222222",
        edgecolor="#222222",
        linewidth=1.0,
        zorder=5,
    )
    axis.add_patch(diamond)


def construct_plot_rows(
    pooled_results: dict[str, dict[str, float | int]],
) -> list[dict[str, Any]]:
    """Create ordered domain, study, spacer, and pooled rows."""
    rows: list[dict[str, Any]] = []

    for domain_index, domain in enumerate(DOMAIN_ORDER):
        if domain_index > 0:
            rows.append({"row_type": "spacer"})

        rows.append(
            {
                "row_type": "domain",
                "domain": domain,
            }
        )

        for record in STUDY_EFFECTS:
            if record["domain"] == domain:
                rows.append(
                    {
                        "row_type": "study",
                        **record,
                    }
                )

        rows.append(
            {
                "row_type": "pooled",
                "domain": domain,
                **pooled_results[domain],
            }
        )

    return rows


# =============================================================================
# 5. Forest plot
# =============================================================================
def create_forest_plot(
    pooled_results: dict[str, dict[str, float | int]],
) -> None:
    rows = construct_plot_rows(pooled_results)
    number_of_rows = len(rows)

    figure_height = max(
        18.0,
        number_of_rows * 0.62 + 3.4,
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 15.0,
            "axes.titlesize": 18.0,
            "axes.labelsize": 14.5,
            "xtick.labelsize": 13.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    figure = plt.figure(
        figsize=(16.8, figure_height),
        constrained_layout=False,
    )

    grid = figure.add_gridspec(
        nrows=1,
        ncols=4,
        width_ratios=[3.20, 2.05, 2.45, 1.85],
        left=0.035,
        right=0.990,
        top=0.945,
        bottom=0.085,
        wspace=0.030,
    )

    study_axis = figure.add_subplot(grid[0, 0])
    design_axis = figure.add_subplot(
        grid[0, 1],
        sharey=study_axis,
    )
    forest_axis = figure.add_subplot(
        grid[0, 2],
        sharey=study_axis,
    )
    value_axis = figure.add_subplot(
        grid[0, 3],
        sharey=study_axis,
    )

    # Transparent overlay spanning the Study and Design columns.
    # Domain headings are drawn here so long headings remain on one line
    # and can extend naturally into the otherwise-empty Design cell.
    domain_axis = figure.add_subplot(
        grid[0, 0:2],
        sharey=study_axis,
        frame_on=False,
    )
    domain_axis.patch.set_visible(False)
    domain_axis.set_zorder(10)
    domain_axis.set_xlim(0.0, 1.0)
    domain_axis.set_xticks([])
    domain_axis.set_yticks([])
    for spine in domain_axis.spines.values():
        spine.set_visible(False)

    y_positions = np.arange(
        number_of_rows,
        0,
        -1,
        dtype=float,
    )
    header_y = number_of_rows + 1.05

    # -------------------------------------------------------------------------
    # Column headers
    # -------------------------------------------------------------------------
    study_axis.text(
        0.0,
        header_y,
        "Study",
        transform=study_axis.get_yaxis_transform(),
        ha="left",
        va="center",
        fontweight="bold",
        fontsize=17.0,
    )

    design_axis.text(
        0.0,
        header_y,
        "Design",
        transform=design_axis.get_yaxis_transform(),
        ha="left",
        va="center",
        fontweight="bold",
        fontsize=17.0,
    )

    forest_axis.text(
        0.5,
        header_y,
        "Standardized educational effect",
        transform=forest_axis.get_yaxis_transform(),
        ha="center",
        va="center",
        fontweight="bold",
        fontsize=17.0,
    )

    value_axis.text(
        1.0,
        header_y,
        "Hedges g [95% CI]",
        transform=value_axis.get_yaxis_transform(),
        ha="right",
        va="center",
        fontweight="bold",
        fontsize=17.0,
    )

    for axis in (
        study_axis,
        design_axis,
        forest_axis,
        value_axis,
    ):
        axis.axhline(
            header_y - 0.46,
            color="#333333",
            linewidth=1.0,
            clip_on=False,
        )

    # -------------------------------------------------------------------------
    # Rows
    # -------------------------------------------------------------------------
    for row, y_position in zip(rows, y_positions):
        row_type = row["row_type"]

        if row_type == "spacer":
            continue

        if row_type == "domain":
            # Domain label only. No horizontal separator is drawn here.
            # This guarantees that no faint blue line appears under the
            # History Taking & Information Gathering heading.
            domain_axis.text(
                0.0,
                y_position,
                wrap_domain_label(row["domain"]),
                transform=domain_axis.get_yaxis_transform(),
                ha="left",
                va="center",
                fontweight="bold",
                fontsize=14.5,
                clip_on=False,
                zorder=20,
            )
            continue

        if row_type == "study":
            study_axis.text(
                0.025,
                y_position,
                row["study"],
                transform=study_axis.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=14.0,
            )

            design_axis.text(
                0.0,
                y_position,
                wrap_design_label(row["design"]),
                transform=design_axis.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=12.8,
                linespacing=1.06,
            )

            # Use the same filled circular marker for every individual estimate.
            # Study design remains available in the dedicated text column but is not
            # encoded through marker shape or fill.
            forest_axis.errorbar(
                row["effect"],
                y_position,
                xerr=[
                    [row["effect"] - row["lower"]],
                    [row["upper"] - row["effect"]],
                ],
                fmt="o",
                markersize=7.2,
                markerfacecolor="#222222",
                markeredgecolor="#222222",
                markeredgewidth=1.0,
                ecolor="#555555",
                elinewidth=1.45,
                capsize=3.4,
                capthick=1.2,
                linestyle="none",
                zorder=4,
            )

            value_axis.text(
                1.0,
                y_position,
                (
                    f'{row["effect"]:.2f} '
                    f'[{row["lower"]:.2f}, {row["upper"]:.2f}]'
                ),
                transform=value_axis.get_yaxis_transform(),
                ha="right",
                va="center",
                family="DejaVu Sans Mono",
                fontsize=13.2,
            )
            continue

        # ---------------------------------------------------------------------
        # Pooled estimate row
        # ---------------------------------------------------------------------
        estimate = float(row["estimate"])
        lower = float(row["lower"])
        upper = float(row["upper"])
        number_of_effects = int(row["k"])

        # Light neutral background distinguishes the pooled estimate.
        for axis in (
            study_axis,
            design_axis,
            forest_axis,
            value_axis,
        ):
            axis.axhspan(
                y_position - 0.48,
                y_position + 0.48,
                facecolor="#F2F2F2",
                edgecolor="none",
                zorder=0,
            )

        study_axis.text(
            0.0,
            y_position,
            f"Pooled estimate (k={number_of_effects})",
            transform=study_axis.get_yaxis_transform(),
            ha="left",
            va="center",
            fontweight="bold",
            fontsize=14.0,
            zorder=6,
        )

        # The design cell is intentionally blank for the pooled row.

        add_diamond(
            forest_axis,
            estimate=estimate,
            lower=lower,
            upper=upper,
            y_position=y_position,
        )

        value_axis.text(
            1.0,
            y_position,
            f"{estimate:.2f} [{lower:.2f}, {upper:.2f}]",
            transform=value_axis.get_yaxis_transform(),
            ha="right",
            va="center",
            family="DejaVu Sans Mono",
            fontsize=13.4,
            fontweight="bold",
            zorder=6,
        )

    # -------------------------------------------------------------------------
    # Forest-axis formatting
    # -------------------------------------------------------------------------
    # Draw the zero-reference line only across the plotted rows, rather than
    # across the full axis height. This keeps it clear of the header and the
    # lower axis margin.
    forest_axis.vlines(
        x=0.0,
        ymin=0.78,
        ymax=number_of_rows + 0.32,
        color="#333333",
        linestyle="--",
        linewidth=1.0,
        zorder=1,
    )

    forest_axis.xaxis.grid(
        True,
        color="#D5D5D5",
        linestyle=":",
        linewidth=0.7,
    )
    forest_axis.set_axisbelow(True)

    forest_axis.set_xlim(-1.0, 3.6)
    forest_axis.set_xticks([-1, 0, 1, 2, 3])
    forest_axis.set_xlabel(
        "Hedges g; positive values favor AI simulated-patient exposure or improvement",
        fontsize=14.5,
        labelpad=14,
    )

    # -------------------------------------------------------------------------
    # Shared vertical formatting
    # -------------------------------------------------------------------------
    for axis in (
        study_axis,
        design_axis,
        forest_axis,
        value_axis,
        domain_axis,
    ):
        axis.set_ylim(
            0.3,
            number_of_rows + 1.90,
        )
        axis.set_yticks([])
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
        axis.spines["left"].set_visible(False)

    for axis in (
        study_axis,
        design_axis,
        value_axis,
    ):
        axis.set_xlim(0.0, 1.0)
        axis.set_xticks([])
        axis.spines["bottom"].set_visible(False)

    figure.savefig(
        PNG_PATH,
        dpi=400,
        bbox_inches="tight",
    )
    figure.savefig(
        PDF_PATH,
        bbox_inches="tight",
    )
    plt.close(figure)


# =============================================================================
# 6. Export pooled estimates
# =============================================================================
def export_pooled_results(
    pooled_results: dict[str, dict[str, float | int]],
) -> None:
    with CSV_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=[
                "domain",
                "k",
                "pooled_hedges_g",
                "ci_lower",
                "ci_upper",
                "tau_squared",
                "i_squared_percent",
            ],
        )
        writer.writeheader()

        for domain in DOMAIN_ORDER:
            result = pooled_results[domain]
            writer.writerow(
                {
                    "domain": domain,
                    "k": int(result["k"]),
                    "pooled_hedges_g": f'{result["estimate"]:.6f}',
                    "ci_lower": f'{result["lower"]:.6f}',
                    "ci_upper": f'{result["upper"]:.6f}',
                    "tau_squared": f'{result["tau_squared"]:.6f}',
                    "i_squared_percent": f'{result["i_squared"]:.3f}',
                }
            )


# =============================================================================
# 7. Main
# =============================================================================
def main() -> None:
    add_sampling_variance(STUDY_EFFECTS)

    pooled_results = calculate_pooled_estimates(
        STUDY_EFFECTS
    )

    create_forest_plot(
        pooled_results
    )

    export_pooled_results(
        pooled_results
    )

    print("Pooled estimates")
    print("=" * 96)

    for domain in DOMAIN_ORDER:
        result = pooled_results[domain]
        print(
            f"{domain}\n"
            f"  g = {result['estimate']:.3f} "
            f"[{result['lower']:.3f}, {result['upper']:.3f}], "
            f"k = {result['k']}, "
            f"tau^2 = {result['tau_squared']:.3f}, "
            f"I^2 = {result['i_squared']:.1f}%"
        )

    print()
    print(f"Saved PNG: {PNG_PATH}")
    print(f"Saved PDF: {PDF_PATH}")
    print(f"Saved CSV: {CSV_PATH}")


if __name__ == "__main__":
    main()
