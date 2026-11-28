#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import importlib.util
import math
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t


# =============================================================================
# 1. Original broad evidence set
# =============================================================================

ORIGINAL_BROAD_EFFECTS: list[dict[str, Any]] = [{'domain': 'History Taking & Information Gathering',
  'study': 'Gao et al. (2026)',
  'design': 'Randomized parallel',
  'design_group': 'comparative',
  'effect': 1.005,
  'lower': 0.356,
  'upper': 1.653},
 {'domain': 'History Taking & Information Gathering',
  'study': 'Borg et al. (2026)',
  'design': 'Nonrandomized comparative',
  'design_group': 'comparative',
  'effect': 0.743,
  'lower': 0.367,
  'upper': 1.12},
 {'domain': 'History Taking & Information Gathering',
  'study': 'Luo et al. (2025)',
  'design': 'Nonrandomized comparative',
  'design_group': 'comparative',
  'effect': 1.135,
  'lower': 0.677,
  'upper': 1.593},
 {'domain': 'History Taking & Information Gathering',
  'study': 'Xu et al. (2026)',
  'design': 'Historical control',
  'design_group': 'comparative',
  'effect': 0.858,
  'lower': 0.204,
  'upper': 1.512},
 {'domain': 'History Taking & Information Gathering',
  'study': 'Aljedaani et al. (2026)',
  'design': 'Nonrandomized comparative',
  'design_group': 'comparative',
  'effect': 0.351,
  'lower': 0.129,
  'upper': 0.574},
 {'domain': 'History Taking & Information Gathering',
  'study': 'Sindhvananda et al. (2026)',
  'design': 'Single-group pre-post',
  'design_group': 'single_group_prepost',
  'effect': 1.869,
  'lower': 1.227,
  'upper': 2.511},
 {'domain': 'History Taking & Information Gathering',
  'study': 'McCarrick et al. (2025)',
  'design': 'Cluster-randomized pre-post',
  'design_group': 'single_group_prepost',
  'effect': 0.364,
  'lower': 0.067,
  'upper': 0.66},
 {'domain': 'Communication & Empathy',
  'study': 'Sun et al. (2026)',
  'design': 'Randomized parallel',
  'design_group': 'comparative',
  'effect': 0.512,
  'lower': 0.075,
  'upper': 0.948},
 {'domain': 'Communication & Empathy',
  'study': 'Xie et al. (2026)',
  'design': 'Randomized rank-based',
  'design_group': 'comparative',
  'effect': 1.507,
  'lower': 0.794,
  'upper': 2.221},
 {'domain': 'Communication & Empathy',
  'study': 'Chen et al. (2026)',
  'design': 'Randomized parallel',
  'design_group': 'comparative',
  'effect': 0.951,
  'lower': 0.492,
  'upper': 1.41},
 {'domain': 'Communication & Empathy',
  'study': 'Karnieli-Miller et al. (2026)',
  'design': 'Single-group pre-post',
  'design_group': 'single_group_prepost',
  'effect': 0.943,
  'lower': 0.707,
  'upper': 1.178},
 {'domain': 'Communication & Empathy',
  'study': 'Suárez-García et al. (2025)',
  'design': 'Single-group pre-post',
  'design_group': 'single_group_prepost',
  'effect': 2.495,
  'lower': 1.774,
  'upper': 3.216},
 {'domain': 'Communication & Empathy',
  'study': 'Sanz et al. (2025)',
  'design': 'Single-group pre-post',
  'design_group': 'single_group_prepost',
  'effect': 0.023,
  'lower': -0.32,
  'upper': 0.366},
 {'domain': 'OSCE Global Assessment & Overall Competence',
  'study': 'Shen et al. (2026)',
  'design': 'Randomized change-score',
  'design_group': 'comparative',
  'effect': 1.689,
  'lower': 1.181,
  'upper': 2.198},
 {'domain': 'OSCE Global Assessment & Overall Competence',
  'study': 'Liu et al. (2026)',
  'design': 'Propensity-score matched',
  'design_group': 'comparative',
  'effect': 0.246,
  'lower': 0.088,
  'upper': 0.404},
 {'domain': 'OSCE Global Assessment & Overall Competence',
  'study': 'Hong et al. (2025)',
  'design': 'Randomized repeated measures',
  'design_group': 'comparative',
  'effect': 0.656,
  'lower': 0.256,
  'upper': 1.056},
 {'domain': 'OSCE Global Assessment & Overall Competence',
  'study': 'Yamamoto et al. (2024)',
  'design': 'Historical control',
  'design_group': 'comparative',
  'effect': 0.48,
  'lower': 0.097,
  'upper': 0.862},
 {'domain': 'OSCE Global Assessment & Overall Competence',
  'study': 'Byun et al. (2026)',
  'design': 'Single-group pre-post perception',
  'design_group': 'single_group_prepost',
  'effect': 0.953,
  'lower': 0.45,
  'upper': 1.455},
 {'domain': 'Clinical Reasoning & Diagnostic Performance',
  'study': 'Esmail & Concannon (2025)',
  'design': 'Nonrandomized controlled',
  'design_group': 'comparative',
  'effect': 0.227,
  'lower': -0.275,
  'upper': 0.729},
 {'domain': 'Clinical Reasoning & Diagnostic Performance',
  'study': 'Shen et al. (2026)',
  'design': 'Randomized change-score',
  'design_group': 'comparative',
  'effect': 1.628,
  'lower': 1.124,
  'upper': 2.132},
 {'domain': 'Clinical Reasoning & Diagnostic Performance',
  'study': 'Brügge et al. (2024)',
  'design': 'Randomized feedback comparison',
  'design_group': 'comparative',
  'effect': 0.954,
  'lower': 0.078,
  'upper': 1.83},
 {'domain': 'Clinical Reasoning & Diagnostic Performance',
  'study': 'Psychiatric CR trial (2026)',
  'design': 'Single-group pre-post',
  'design_group': 'single_group_prepost',
  'effect': 0.937,
  'lower': 0.528,
  'upper': 1.345}]

DOMAIN_ORDER = [
    "History Taking & Information Gathering",
    "Communication & Empathy",
    "OSCE Global Assessment & Overall Competence",
    "Clinical Reasoning & Diagnostic Performance",
]

# Scope-corrected maximum-inclusive evidence: the legacy Xu et al. (2026)
# history-taking record maps to R001201 in the 157-article corpus and is one of
# the ten excluded articles. All other domain counts are unchanged.
EXPECTED_MAX_K = {
    "History Taking & Information Gathering": 7,
    "Communication & Empathy": 8,
    "OSCE Global Assessment & Overall Competence": 8,
    "Clinical Reasoning & Diagnostic Performance": 7,
}

EXPECTED_PRIMARY_SELECTIONS = {
    "History Taking & Information Gathering": {
        ("R000046", "O1"),   # Gao et al. (2026)
        ("R000066", "O2"),   # Sun et al. (2026)
        ("R000314", "O1"),   # Luo et al. (2025)
        ("R000095", "O2"),   # Borg et al. (2026)
    },
    "Communication & Empathy": {
        ("R000046", "O6"),   # Gao et al. (2026)
        ("R000066", "O1"),   # Sun et al. (2026)
        ("R000174", "O2"),   # Chen (2026)
        ("R000095", "O3"),   # Borg et al. (2026)
    },
    "OSCE Global Assessment & Overall Competence": {
        ("R000046", "O3"),   # Gao et al. (2026)
        ("R000341", "O1"),   # Wang et al. (2025)
        ("R000017", "O2"),   # Wang et al. (2026)
        ("R000018", "O14"),  # Shen et al. (2026)
    },
    "Clinical Reasoning & Diagnostic Performance": {
        ("R000046", "O7"),   # Gao et al. (2026)
        ("R000018", "O1"),   # Shen et al. (2026)
        ("R000095", "O5"),   # Borg et al. (2026)
        ("R000089", "O14"),  # Ji et al. (2026)
    },
}

EXPECTED_PRIMARY_EFFECTS = 16
EXPECTED_UNIQUE_PRIMARY_STUDIES = 9

SHORT_DOMAIN = {
    "History Taking & Information Gathering": "History taking & information gathering",
    "Communication & Empathy": "Communication & empathy",
    "OSCE Global Assessment & Overall Competence": "OSCE global assessment & overall competence",
    "Clinical Reasoning & Diagnostic Performance": "Clinical reasoning & diagnostic performance",
}

Z_975 = 1.959963984540054

PROJECT_ROOT = Path("/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview")
DEFAULT_INPUT_ROOT = (
    PROJECT_ROOT
    / "AIPatientReview_Server"
    / "LabelResults"
    / "Full"
    / "10_Meta_Reanalysis_V3_3_ChatAnywhere"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "V4_2_Maximum_Inclusive"



# =============================================================================
# 2. CLI / primary-module loader
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run maximum-inclusive sensitivity analysis and compare it with the primary analysis."
    )
    p.add_argument(
        "--effect-audit-csv", type=Path, default=None,
        help="Use the harmonized 16-effect audit CSV as primary numeric master."
    )
    p.add_argument(
        "--input-root",
        default=str(DEFAULT_INPUT_ROOT),
        help=f"V3.3 output root. Default: {DEFAULT_INPUT_ROOT}",
    )
    p.add_argument(
        "--primary-script",
        type=Path,
        default=None,
        help=(
            "Path to plot_figure7_revised_four_domain_v4_2.py. "
            "Defaults to the same directory as this script."
        ),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return p.parse_args()


def load_primary_module(path: Path):
    spec = importlib.util.spec_from_file_location("primary_v42", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import primary-analysis script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# =============================================================================
# 3. Study-name normalization / merge logic
# =============================================================================

def canonical_study_name(name: str) -> str:
    """
    Normalize display-name variants only for deduplication.

    Example:
        "Chen et al. (2026)" -> "chen (2026)"
        "Chen (2026)"        -> "chen (2026)"
    """
    x = str(name).strip().lower()
    x = x.replace("–", "-").replace("—", "-")
    x = re.sub(r"\bet\s+al\.?", "", x)
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def add_legacy_variances(records: list[dict[str, Any]]) -> None:
    for r in records:
        se = (float(r["upper"]) - float(r["lower"])) / (2.0 * Z_975)
        if not math.isfinite(se) or se <= 0:
            raise RuntimeError(
                f"Invalid legacy 95% CI for {r['study']} / {r['domain']}: "
                f"{r['lower']}, {r['upper']}"
            )
        r["standard_error"] = se
        r["variance"] = se**2


def prepare_legacy_records() -> list[dict[str, Any]]:
    records = []
    for item in ORIGINAL_BROAD_EFFECTS:
        r = dict(item)
        r["source_set"] = "additional_maximum_inclusive"
        r["metric_compatibility"] = "not_harmonized_with_post_intervention_SMD"
        r["analysis_note"] = "Exploratory stress test only; historical, pre-post, rank-derived and post-score SMD metrics are not commensurate."
        r["paper_id"] = ""
        r["outcome_id"] = ""
        r["model"] = ""
        r["primary_member"] = "no"
        records.append(r)
    add_legacy_variances(records)
    return records


def prepare_primary_records(core, tables) -> list[dict[str, Any]]:
    primary = core.build_study_effects(tables)
    records = []

    for item in primary:
        r = dict(item)
        r["source_set"] = "revised_primary"
        r["metric_compatibility"] = "harmonized_post_intervention_SMD"
        r["analysis_note"] = "Primary: arm-level post-intervention numerator and pooled post SD"
        r["primary_member"] = "yes"

        # Main-analysis records already contain design from V3.3.
        # Keep the display concise and fall back to "Comparative" if needed.
        design = str(r.get("design", "")).strip()
        r["design"] = design if design and design.lower() != "nan" else "Comparative"
        r["design_group"] = "comparative"
        records.append(r)

    return records


def build_maximum_inclusive(
    legacy: list[dict[str, Any]],
    primary: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """
    Union the two sets.

    Revised-primary records take precedence for an identical
    (canonical study, domain) pair.
    """
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    audit_rows = []

    for r in legacy:
        key = (canonical_study_name(r["study"]), r["domain"])
        merged[key] = dict(r)

    for r in primary:
        key = (canonical_study_name(r["study"]), r["domain"])
        old = merged.get(key)

        if old is not None:
            audit_rows.append({
                "domain": r["domain"],
                "study": r["study"],
                "action": "replaced_original_effect_with_revised_primary_effect",
                "old_effect": old["effect"],
                "old_lower": old["lower"],
                "old_upper": old["upper"],
                "new_effect": r["effect"],
                "new_lower": r["lower"],
                "new_upper": r["upper"],
            })
        else:
            audit_rows.append({
                "domain": r["domain"],
                "study": r["study"],
                "action": "added_revised_primary_effect",
                "old_effect": np.nan,
                "old_lower": np.nan,
                "old_upper": np.nan,
                "new_effect": r["effect"],
                "new_lower": r["lower"],
                "new_upper": r["upper"],
            })

        merged[key] = dict(r)

    records = list(merged.values())

    # Sort first by domain, then primary members before additional records, then study.
    domain_rank = {d: i for i, d in enumerate(DOMAIN_ORDER)}
    records.sort(
        key=lambda r: (
            domain_rank[r["domain"]],
            0 if r.get("primary_member") == "yes" else 1,
            canonical_study_name(r["study"]),
        )
    )

    # Validate one study per domain.
    for domain in DOMAIN_ORDER:
        sub = [r for r in records if r["domain"] == domain]
        keys = [canonical_study_name(r["study"]) for r in sub]

        if len(keys) != len(set(keys)):
            raise RuntimeError(f"Duplicate study remains within {domain}: {keys}")

        expected = EXPECTED_MAX_K[domain]
        if len(sub) != expected:
            raise RuntimeError(
                f"Unexpected maximum-inclusive k for {domain}: "
                f"expected {expected}, got {len(sub)}. "
                "Inspect the merge audit before proceeding."
            )

    # Confirm that every revised-primary study-domain pair is present exactly.
    max_lookup = {
        (canonical_study_name(r["study"]), r["domain"]): r
        for r in records
    }

    for p in primary:
        key = (canonical_study_name(p["study"]), p["domain"])
        if key not in max_lookup:
            raise RuntimeError(f"Primary effect missing from maximum-inclusive set: {key}")
        m = max_lookup[key]
        if not math.isclose(float(m["effect"]), float(p["effect"]), rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Primary effect was not preserved exactly in maximum-inclusive set: {key}")

    return records, pd.DataFrame(audit_rows)


# =============================================================================
# 4. Meta-analysis
# =============================================================================

def reml_objective(tau2: float, y: np.ndarray, v: np.ndarray) -> float:
    w = 1.0 / (v + tau2)
    mu = np.sum(w * y) / np.sum(w)
    return 0.5 * (
        np.sum(np.log(v + tau2))
        + np.log(np.sum(w))
        + np.sum(w * (y - mu) ** 2)
    )


def pool_modified_hk(records: list[dict[str, Any]]) -> dict[str, float | int] | None:
    if len(records) < 2:
        return None

    y = np.asarray([float(r["effect"]) for r in records], dtype=float)
    v = np.asarray([float(r["variance"]) for r in records], dtype=float)
    k = len(records)

    upper = max(10.0, float(np.var(y, ddof=1) * 20.0 + np.max(v)))
    opt = minimize_scalar(
        reml_objective,
        bounds=(0.0, upper),
        args=(y, v),
        method="bounded",
        options={"xatol": 1e-12},
    )

    tau2 = max(0.0, float(opt.x))
    w = 1.0 / (v + tau2)
    mu = float(np.sum(w * y) / np.sum(w))

    q_hk = float(np.sum(w * (y - mu) ** 2) / (k - 1))
    q_star = max(1.0, q_hk)
    se_mu = math.sqrt(q_star / float(np.sum(w)))
    tcrit = float(student_t.ppf(0.975, df=k - 1))

    lo = mu - tcrit * se_mu
    hi = mu + tcrit * se_mu

    wf = 1.0 / v
    muf = float(np.sum(wf * y) / np.sum(wf))
    q = float(np.sum(wf * (y - muf) ** 2))
    i2 = max(0.0, (q - (k - 1)) / q * 100.0) if q > 0 else 0.0

    # Approximate prediction interval, exported for interpretation.
    if k >= 3:
        pi_crit = float(student_t.ppf(0.975, df=max(1, k - 2)))
        pi_se = math.sqrt(tau2 + se_mu**2)
        pi_lo = mu - pi_crit * pi_se
        pi_hi = mu + pi_crit * pi_se
    else:
        pi_lo = np.nan
        pi_hi = np.nan

    return {
        "k": k,
        "estimate": mu,
        "lower": lo,
        "upper": hi,
        "tau_squared": tau2,
        "i_squared": i2,
        "prediction_interval_lower": pi_lo,
        "prediction_interval_upper": pi_hi,
    }


def pool_domains(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    out = {}
    for domain in DOMAIN_ORDER:
        sub = [r for r in records if r["domain"] == domain]
        result = pool_modified_hk(sub)
        if result is None:
            raise RuntimeError(f"Could not pool {domain}")
        out[domain] = result
    return out


def design_stratified_results(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for domain in DOMAIN_ORDER:
        domain_records = [r for r in records if r["domain"] == domain]

        for label, subgroup in [
            ("Comparative designs", [r for r in domain_records if r.get("design_group") == "comparative"]),
            ("Single-group / pre-post designs", [r for r in domain_records if r.get("design_group") == "single_group_prepost"]),
            ("All maximum-inclusive evidence", domain_records),
        ]:
            pooled = pool_modified_hk(subgroup)
            rows.append({
                "domain": domain,
                "stratum": label,
                "k": len(subgroup),
                "pooled_hedges_g": np.nan if pooled is None else pooled["estimate"],
                "ci_lower": np.nan if pooled is None else pooled["lower"],
                "ci_upper": np.nan if pooled is None else pooled["upper"],
                "tau_squared": np.nan if pooled is None else pooled["tau_squared"],
                "i_squared_percent": np.nan if pooled is None else pooled["i_squared"],
            })
    return pd.DataFrame(rows)


# =============================================================================
# 5. Forest plot — maximum inclusive analysis
# =============================================================================

def add_diamond(ax, estimate, lower, upper, y, filled=True):
    half = 0.34
    ax.add_patch(
        Polygon(
            [(lower, y), (estimate, y + half), (upper, y), (estimate, y - half)],
            closed=True,
            facecolor="#222222" if filled else "white",
            edgecolor="#222222",
            linewidth=1.0,
            zorder=5,
        )
    )


def maximum_plot_rows(records, pooled):
    rows = []
    for i, domain in enumerate(DOMAIN_ORDER):
        if i:
            rows.append({"row_type": "spacer"})
        rows.append({"row_type": "domain", "domain": domain})
        for r in records:
            if r["domain"] == domain:
                rows.append({"row_type": "study", **r})
        rows.append({"row_type": "pooled", "domain": domain, **pooled[domain]})
    return rows


def plot_maximum_inclusive(records, pooled, pdf_path: Path, png_path: Path) -> None:
    rows = maximum_plot_rows(records, pooled)
    nrows = len(rows)
    height = max(20.0, nrows * 0.60 + 3.5)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 14.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(17.0, height))
    grid = fig.add_gridspec(
        1, 4,
        width_ratios=[3.20, 2.35, 2.45, 1.85],
        left=0.035, right=0.990, top=0.945, bottom=0.085, wspace=0.030,
    )

    study_ax = fig.add_subplot(grid[0, 0])
    design_ax = fig.add_subplot(grid[0, 1], sharey=study_ax)
    forest_ax = fig.add_subplot(grid[0, 2], sharey=study_ax)
    value_ax = fig.add_subplot(grid[0, 3], sharey=study_ax)

    domain_ax = fig.add_subplot(grid[0, 0:2], sharey=study_ax, frame_on=False)
    domain_ax.patch.set_visible(False)
    domain_ax.set_zorder(10)
    domain_ax.set_xlim(0, 1)
    domain_ax.set_xticks([])
    domain_ax.set_yticks([])

    ypos = np.arange(nrows, 0, -1, dtype=float)
    header_y = nrows + 1.05

    headers = [
        (study_ax, 0.0, "Study", "left"),
        (design_ax, 0.0, "Design", "left"),
        (forest_ax, 0.5, "Standardized educational effect", "center"),
        (value_ax, 1.0, "Hedges g [95% CI]", "right"),
    ]
    for ax, x, text, ha in headers:
        ax.text(
            x, header_y, text,
            transform=ax.get_yaxis_transform(),
            ha=ha, va="center", fontweight="bold", fontsize=16.0,
        )
        ax.axhline(header_y - 0.46, linewidth=1.0, color="#333333", clip_on=False)

    for row, y in zip(rows, ypos):
        typ = row["row_type"]

        if typ == "spacer":
            continue

        if typ == "domain":
            domain_ax.text(
                0.0, y, row["domain"].upper(),
                transform=domain_ax.get_yaxis_transform(),
                ha="left", va="center", fontweight="bold", fontsize=14.0,
                clip_on=False,
            )
            continue

        if typ == "study":
            # Primary members are not given a different effect symbol: this is
            # intentionally one maximum-inclusive evidence set.
            study_ax.text(
                0.025, y, row["study"],
                transform=study_ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=13.2,
            )
            design_ax.text(
                0.0, y, str(row.get("design", "")),
                transform=design_ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=11.5,
            )

            forest_ax.errorbar(
                row["effect"], y,
                xerr=[[
                    row["effect"] - row["lower"]
                ], [
                    row["upper"] - row["effect"]
                ]],
                fmt="o",
                markersize=6.8,
                markerfacecolor="#222222",
                markeredgecolor="#222222",
                ecolor="#555555",
                elinewidth=1.35,
                capsize=3.0,
                linestyle="none",
                zorder=4,
            )
            value_ax.text(
                1.0, y,
                f'{row["effect"]:.2f} [{row["lower"]:.2f}, {row["upper"]:.2f}]',
                transform=value_ax.get_yaxis_transform(),
                ha="right", va="center",
                family="DejaVu Sans Mono", fontsize=12.4,
            )
            continue

        # Pooled row
        for ax in (study_ax, design_ax, forest_ax, value_ax):
            ax.axhspan(y - 0.48, y + 0.48, facecolor="#F2F2F2", edgecolor="none", zorder=0)

        study_ax.text(
            0.0, y, f'Pooled estimate (k={int(row["k"])})',
            transform=study_ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=13.2, fontweight="bold",
        )
        add_diamond(forest_ax, row["estimate"], row["lower"], row["upper"], y, filled=True)
        value_ax.text(
            1.0, y,
            f'{row["estimate"]:.2f} [{row["lower"]:.2f}, {row["upper"]:.2f}]',
            transform=value_ax.get_yaxis_transform(),
            ha="right", va="center",
            family="DejaVu Sans Mono", fontsize=12.5, fontweight="bold",
        )

    forest_ax.vlines(
        0.0, ymin=0.78, ymax=nrows + 0.32,
        linestyle="--", linewidth=1.0, color="#333333",
    )
    forest_ax.xaxis.grid(True, linestyle=":", linewidth=0.7, color="#D5D5D5")
    forest_ax.set_axisbelow(True)
    forest_ax.set_xlim(-1.0, 3.6)
    forest_ax.set_xticks([-1, 0, 1, 2, 3])
    forest_ax.set_xlabel(
        "Hedges g; positive values favor AI simulated-patient exposure or improvement",
        fontsize=13.0, labelpad=13,
    )

    for ax in (study_ax, design_ax, forest_ax, value_ax, domain_ax):
        ax.set_ylim(0.3, nrows + 1.90)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)

    for ax in (study_ax, design_ax, value_ax):
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)

    # Short title makes the sensitivity-analysis status explicit.
    fig.suptitle(
        "",
        y=0.978,
        fontsize=15.0,
        fontweight="bold",
    )

    # fig.text(
    #     0.5, 0.018,
    #     (
    #         "Maximum-inclusive sensitivity analysis: randomized and nonrandomized comparisons, "
    #         "historical controls, single-group pre-post designs, and previously reconstructed "
    #         "effects are combined as a broad evidence-synthesis summary."
    #     ),
    #     ha="center", va="bottom", fontsize=10.2,
    # )

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. Direct comparison: primary vs maximum inclusive
# =============================================================================

def build_comparison_df(primary_pooled, maximum_pooled) -> pd.DataFrame:
    rows = []
    for domain in DOMAIN_ORDER:
        for label, result in [
            ("Primary analysis", primary_pooled[domain]),
            ("Maximum inclusive analysis", maximum_pooled[domain]),
        ]:
            rows.append({
                "domain": domain,
                "analysis": label,
                "k": int(result["k"]),
                "pooled_hedges_g": result["estimate"],
                "ci_lower": result["lower"],
                "ci_upper": result["upper"],
                "tau_squared": result["tau_squared"],
                "i_squared_percent": result["i_squared"],
                "prediction_interval_lower": result.get("prediction_interval_lower", np.nan),
                "prediction_interval_upper": result.get("prediction_interval_upper", np.nan),
            })
    return pd.DataFrame(rows)


def plot_primary_vs_maximum(df: pd.DataFrame, pdf_path: Path, png_path: Path) -> None:
    rows = []
    for i, domain in enumerate(DOMAIN_ORDER):
        if i:
            rows.append({"type": "spacer"})
        rows.append({"type": "domain", "domain": domain})
        for analysis in ["Primary analysis", "Maximum inclusive analysis"]:
            r = df[(df["domain"] == domain) & (df["analysis"] == analysis)].iloc[0]
            rows.append({"type": "analysis", **r.to_dict()})

    nrows = len(rows)
    ypos = np.arange(nrows, 0, -1, dtype=float)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 13.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(14.8, max(10.0, nrows * 0.75 + 2.8)))
    grid = fig.add_gridspec(
        1, 4,
        width_ratios=[3.4, 1.4, 3.0, 2.3],
        left=0.055, right=0.985, top=0.93, bottom=0.10, wspace=0.035,
    )

    label_ax = fig.add_subplot(grid[0, 0])
    k_ax = fig.add_subplot(grid[0, 1], sharey=label_ax)
    forest_ax = fig.add_subplot(grid[0, 2], sharey=label_ax)
    value_ax = fig.add_subplot(grid[0, 3], sharey=label_ax)

    header_y = nrows + 0.90
    for ax, x, text, ha in [
        (label_ax, 0.0, "Analysis", "left"),
        (k_ax, 0.5, "k", "center"),
        (forest_ax, 0.5, "Pooled standardized effect", "center"),
        (value_ax, 1.0, "Hedges g [95% CI]", "right"),
    ]:
        ax.text(
            x, header_y, text,
            transform=ax.get_yaxis_transform(),
            ha=ha, va="center", fontweight="bold", fontsize=14.0,
        )
        ax.axhline(header_y - 0.40, linewidth=1.0, color="#333333", clip_on=False)

    for row, y in zip(rows, ypos):
        if row["type"] == "spacer":
            continue

        if row["type"] == "domain":
            label_ax.text(
                0.0, y, row["domain"].upper(),
                transform=label_ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=12.4, fontweight="bold",
            )
            continue

        is_primary = row["analysis"] == "Primary analysis"

        label_ax.text(
            0.04, y, row["analysis"],
            transform=label_ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=12.3,
            fontweight="bold" if is_primary else "normal",
        )
        k_ax.text(
            0.5, y, str(int(row["k"])),
            transform=k_ax.get_yaxis_transform(),
            ha="center", va="center", fontsize=12.2,
        )

        add_diamond(
            forest_ax,
            row["pooled_hedges_g"],
            row["ci_lower"],
            row["ci_upper"],
            y,
            filled=is_primary,
        )

        value_ax.text(
            1.0, y,
            f'{row["pooled_hedges_g"]:.2f} [{row["ci_lower"]:.2f}, {row["ci_upper"]:.2f}]',
            transform=value_ax.get_yaxis_transform(),
            ha="right", va="center",
            family="DejaVu Sans Mono", fontsize=12.1,
            fontweight="bold" if is_primary else "normal",
        )

    forest_ax.axvline(0.0, linestyle="--", linewidth=1.0, color="#333333")
    forest_ax.xaxis.grid(True, linestyle=":", linewidth=0.7, color="#D5D5D5")
    forest_ax.set_axisbelow(True)
    forest_ax.set_xlim(-1.0, 3.6)
    forest_ax.set_xticks([-1, 0, 1, 2, 3])
    forest_ax.set_xlabel("Hedges g", fontsize=12.5)

    for ax in (label_ax, k_ax, forest_ax, value_ax):
        ax.set_ylim(0.4, nrows + 1.55)
        ax.set_yticks([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_visible(False)

    for ax in (label_ax, k_ax, value_ax):
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)

    fig.suptitle(
        "Primary analysis versus maximum inclusive analysis",
        y=0.975, fontsize=14.5, fontweight="bold",
    )
    fig.text(
        0.5, 0.025,
        "Filled diamonds: primary analysis. Open diamonds: maximum inclusive sensitivity analysis.",
        ha="center", fontsize=10.2,
    )

    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 7. Exports
# =============================================================================

def effects_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append({
            "domain": r["domain"],
            "study": r["study"],
            "paper_id": r.get("paper_id", ""),
            "outcome_id": r.get("outcome_id", ""),
            "design": r.get("design", ""),
            "design_group": r.get("design_group", ""),
            "source_set": r.get("source_set", ""),
            "primary_member": r.get("primary_member", ""),
            "metric_compatibility": r.get("metric_compatibility", ""),
            "analysis_note": r.get("analysis_note", ""),
            "hedges_g": r["effect"],
            "ci_lower": r["lower"],
            "ci_upper": r["upper"],
            "standard_error": r.get("standard_error", math.sqrt(r["variance"])),
            "variance": r["variance"],
        })
    return pd.DataFrame(rows)


def pooled_dataframe(pooled: dict[str, dict[str, float | int]]) -> pd.DataFrame:
    rows = []
    for domain in DOMAIN_ORDER:
        r = pooled[domain]
        rows.append({
            "domain": domain,
            "k": int(r["k"]),
            "pooled_hedges_g": r["estimate"],
            "ci_lower": r["lower"],
            "ci_upper": r["upper"],
            "tau_squared": r["tau_squared"],
            "i_squared_percent": r["i_squared"],
            "prediction_interval_lower": r.get("prediction_interval_lower", np.nan),
            "prediction_interval_upper": r.get("prediction_interval_upper", np.nan),
        })
    return pd.DataFrame(rows)


# =============================================================================
# 8. Main
# =============================================================================

def main() -> None:
    # The legacy stand-alone entry point pooled unlike effect-size metrics and
    # is intentionally disabled.  The reviewer-closure script imports only
    # prepare_legacy_records() and build_maximum_inclusive(), applies the exact
    # ten-paper exclusion, and plots all retained effects without pooling.
    raise RuntimeError(
        "Do not run the obsolete stand-alone maximum-inclusive pooling entry "
        "point. Run run_meta_reviewer_closure_v4_3.py instead: it retains "
        "the maximum-inclusive effects as an unpooled inventory, excludes "
        "the ten ineligible articles, and preserves original filenames."
    )
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    primary_script = (
        args.primary_script.expanduser().resolve()
        if args.primary_script
        else script_dir / "plot_figure7_revised_four_domain_v4_2.py"
    )
    if args.effect_audit_csv:
        from audited_primary_loader import from_audit_csv
        primary_records,_metadata=from_audit_csv(args.effect_audit_csv)
        print(f"AUDITED PRIMARY MASTER: {args.effect_audit_csv}")
    else:
        if not primary_script.exists():
            raise FileNotFoundError(f"Companion primary-analysis script not found: {primary_script}")
        core=load_primary_module(primary_script)
        input_root=core.resolve_input_root(args.input_root)
        tables=core.load_source_tables(input_root)
        primary_records=prepare_primary_records(core,tables)
        if any(r.get('stat_type_used')!='post_score' for r in primary_records):
            raise RuntimeError('Refusing to pool non-post-score primary SMDs')
    input_root=Path(args.input_root).expanduser().resolve()

    observed_primary = {
        domain: {
            (str(r["paper_id"]), str(r["outcome_id"]))
            for r in primary_records if r["domain"] == domain
        }
        for domain in DOMAIN_ORDER
    }
    if observed_primary != EXPECTED_PRIMARY_SELECTIONS:
        raise RuntimeError(
            "Maximum-inclusive companion primary set does not match the final "
            "paper/outcome selections.\n"
            f"Expected: {EXPECTED_PRIMARY_SELECTIONS}\n"
            f"Observed: {observed_primary}"
        )

    if len(primary_records) != EXPECTED_PRIMARY_EFFECTS:
        raise RuntimeError(
            f"Expected {EXPECTED_PRIMARY_EFFECTS} revised-primary effects, "
            f"found {len(primary_records)}."
        )
    if len({r["paper_id"] for r in primary_records}) != EXPECTED_UNIQUE_PRIMARY_STUDIES:
        raise RuntimeError(
            f"Expected {EXPECTED_UNIQUE_PRIMARY_STUDIES} unique primary studies."
        )

    primary_pooled = pool_domains(primary_records)

    legacy_records = [r for r in prepare_legacy_records()
                      if canonical_study_name(r['study']) != 'xu (2026)']
    maximum_records, merge_audit = build_maximum_inclusive(
        legacy_records,
        primary_records,
    )
    maximum_pooled = pool_domains(maximum_records)

    output_dir = Path(args.output_dir).expanduser().resolve()
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    effect_df = effects_dataframe(maximum_records)
    max_pooled_df = pooled_dataframe(maximum_pooled)
    comparison_df = build_comparison_df(primary_pooled, maximum_pooled)
    stratified_df = design_stratified_results(maximum_records)

    effect_df.to_csv(
        output_dir / "maximum_inclusive_effects_v4_2.csv",
        index=False,
    )
    max_pooled_df.to_csv(
        output_dir / "maximum_inclusive_pooled_v4_2.csv",
        index=False,
    )
    comparison_df.to_csv(
        output_dir / "primary_vs_maximum_inclusive_v4_2.csv",
        index=False,
    )
    stratified_df.to_csv(
        output_dir / "maximum_inclusive_design_stratified_v4_2.csv",
        index=False,
    )
    merge_audit.to_csv(
        output_dir / "maximum_inclusive_merge_audit_v4_2.csv",
        index=False,
    )

    plot_maximum_inclusive(
        maximum_records,
        maximum_pooled,
        figure_dir / "figS_maximum_inclusive_analysis_v4_2.pdf",
        figure_dir / "figS_maximum_inclusive_analysis_v4_2.png",
    )
    plot_primary_vs_maximum(
        comparison_df,
        figure_dir / "figS_primary_vs_maximum_inclusive_v4_2.pdf",
        figure_dir / "figS_primary_vs_maximum_inclusive_v4_2.png",
    )

    print("=" * 100)
    print("MAXIMUM INCLUSIVE SENSITIVITY ANALYSIS COMPLETE")
    print("WARNING: maximum-inclusive effects mix non-commensurate SMD constructions and study designs. Exploratory stress test only, not evidence of a common pooled causal effect.")
    print("=" * 100)
    print(f"Primary script: {primary_script}")
    print(f"V3.3 input root: {input_root}")
    print(f"Output root: {output_dir}")
    print()

    print("Domain sizes:")
    for domain in DOMAIN_ORDER:
        kp = sum(r["domain"] == domain for r in primary_records)
        km = sum(r["domain"] == domain for r in maximum_records)
        print(f"  {SHORT_DOMAIN[domain]}: primary k={kp}, maximum-inclusive k={km}")

    print()
    print("Pooled comparison:")
    for domain in DOMAIN_ORDER:
        p = primary_pooled[domain]
        m = maximum_pooled[domain]
        print(
            f"  {SHORT_DOMAIN[domain]}\n"
            f"    Primary:           g={p['estimate']:.3f} "
            f"[{p['lower']:.3f}, {p['upper']:.3f}], k={p['k']}, I2={p['i_squared']:.1f}%\n"
            f"    Maximum inclusive: g={m['estimate']:.3f} "
            f"[{m['lower']:.3f}, {m['upper']:.3f}], k={m['k']}, I2={m['i_squared']:.1f}%"
        )

    print()
    print("Saved figures:")
    print(f"  {figure_dir / 'figS_maximum_inclusive_analysis_v4_2.pdf'}")
    print(f"  {figure_dir / 'figS_primary_vs_maximum_inclusive_v4_2.pdf'}")


if __name__ == "__main__":
    main()
