from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon
from scipy.optimize import minimize_scalar
from scipy.stats import t as student_t



DEFAULT_SERVER_INPUT_ROOT = Path(
    "/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/"
    "AIPatientReview_Server/LabelResults/Full/"
    "10_Meta_Reanalysis_V3_3_ChatAnywhere"
)

SOURCE_FILES = {
    "main": "main_fig7_controlled_four_domain_input_v3_3.csv",
    "rct": "main_fig7_rct_only_sensitivity_input_v3_3.csv",
    "unpooled": "supp_controlled_unpooled_input_v3_3.csv",
    "multicomponent": "supp_randomized_multicomponent_input_v3_3.csv",
}

PNG_NAME = "AI_SP_Forest_Plot_Large_Readable_Text_Model_Column_v4_2_expanded.png"
PDF_NAME = "AI_SP_Forest_Plot_Large_Readable_Text_Model_Column_v4_2_expanded.pdf"
POOLED_CSV_NAME = "AI_SP_Pooled_Estimates_Large_Readable_Text_Model_Column_v4_2_expanded.csv"
AUDIT_CSV_NAME = "AI_SP_Selected_Effects_Large_Readable_Text_Model_Column_v4_2_expanded.csv"



DOMAIN_ORDER = [
    "History Taking & Information Gathering",
    "Communication & Empathy",
    "OSCE Global Assessment & Overall Competence",
    "Clinical Reasoning & Diagnostic Performance",
]

EXPECTED_K = {
    "History Taking & Information Gathering": 4,
    "Communication & Empathy": 4,
    "OSCE Global Assessment & Overall Competence": 4,
    "Clinical Reasoning & Diagnostic Performance": 4,
}

SELECTIONS: list[dict[str, Any]] = [
    {
        "domain": "History Taking & Information Gathering",
        "paper_id": "R000046",
        "outcome_id": "O1",
        "source": "main",
        "study": "Gao et al. (2026)",
        "model": "ChatGPT-5.2",
        "selection_note": "Prespecified history-taking total/checklist outcome.",
    },
    {
        "domain": "History Taking & Information Gathering",
        "paper_id": "R000066",
        "outcome_id": "O2",
        "source": "main",
        "study": "Sun et al. (2026)",
        "model": "DeepSeek-chat R1",
        "selection_note": "SEGUE Content score used for information gathering.",
    },
    {
        "domain": "History Taking & Information Gathering",
        "paper_id": "R000314",
        "outcome_id": "O1",
        "source": "main",
        "study": "Luo et al. (2025)",
        "model": "Baichuan-13B-Chat",
        "selection_note": (
            "Medical history-taking assessment (MHTA), the directly assessed "
            "history-taking performance endpoint."
        ),
    },
    {
        "domain": "History Taking & Information Gathering",
        "paper_id": "R000095",
        "outcome_id": "O2",
        "source": "unpooled",
        "study": "Borg et al. (2026)",
        "model": "GPT-4o-mini",
        "selection_note": (
            "Generic medical-history OSCE subscore selected as the first/broader "
            "history-taking subscale; O4 is retained for sensitivity checking."
        ),
    },

    {
        "domain": "Communication & Empathy",
        "paper_id": "R000046",
        "outcome_id": "O6",
        "source": "main",
        "study": "Gao et al. (2026)",
        "model": "ChatGPT-5.2",
        "selection_note": "Humanistic qualities/professionalism subscale.",
    },
    {
        "domain": "Communication & Empathy",
        "paper_id": "R000066",
        "outcome_id": "O1",
        "source": "main",
        "study": "Sun et al. (2026)",
        "model": "DeepSeek-chat R1",
        "selection_note": "SEGUE total communication score.",
    },
    {
        "domain": "Communication & Empathy",
        "paper_id": "R000174",
        "outcome_id": "O2",
        "source": "rct",
        "study": "Chen (2026)",
        "model": "NR",
        "selection_note": "Immediate post-test empathic communication score.",
    },
    {
        "domain": "Communication & Empathy",
        "paper_id": "R000095",
        "outcome_id": "O3",
        "source": "unpooled",
        "study": "Borg et al. (2026)",
        "model": "GPT-4o-mini",
        "selection_note": (
            "Communication-at-consultation-start OSCE subscore selected as the "
            "first communication subscale; O6 is retained for sensitivity checking."
        ),
    },

    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "paper_id": "R000046",
        "outcome_id": "O3",
        "source": "main",
        "study": "Gao et al. (2026)",
        "model": "ChatGPT-5.2",
        "selection_note": "Total OSCE score.",
    },
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "paper_id": "R000341",
        "outcome_id": "O1",
        "source": "main",
        "study": "Wang et al. (2025)",
        "model": "GPT-4",
        "selection_note": (
            "Author-primary post-training structured clinical examination score; "
            "O2 change score is retained for sensitivity checking."
        ),
    },
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "paper_id": "R000017",
        "outcome_id": "O2",
        "source": "multicomponent",
        "study": "Wang et al. (2026)",
        "model": "DoctorU",
        "selection_note": "Mini-CEX overall clinical competence.",
    },
    {
        "domain": "OSCE Global Assessment & Overall Competence",
        "paper_id": "R000018",
        "outcome_id": "O14",
        "source": "multicomponent",
        "study": "Shen et al. (2026)",
        "model": "ChatGLM + LLaMA",
        "selection_note": "Post-intervention OSCE score, original paper Table 2 (harmonized SD).",
    },

    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "paper_id": "R000046",
        "outcome_id": "O7",
        "source": "main",
        "study": "Gao et al. (2026)",
        "model": "ChatGPT-5.2",
        "selection_note": "Clinical judgment subscale.",
    },
    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "paper_id": "R000018",
        "outcome_id": "O1",
        "source": "multicomponent",
        "study": "Shen et al. (2026)",
        "model": "ChatGLM + LLaMA",
        "selection_note": "Post-intervention clinical reasoning, original Table 2 (harmonized SD).",
    },
    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "paper_id": "R000095",
        "outcome_id": "O5",
        "source": "unpooled",
        "study": "Borg et al. (2026)",
        "model": "GPT-4o-mini",
        "selection_note": "Diagnostics and management reasoning OSCE subscore.",
    },
    {
        "domain": "Clinical Reasoning & Diagnostic Performance",
        "paper_id": "R000089",
        "outcome_id": "O14",
        "source": "unpooled",
        "study": "Ji et al. (2026)",
        "model": "AIEIT virtual patient–AI mentor",
        "selection_note": (
            "Imaging-interpretation diagnostic-performance outcome. "
            "n_analyzed is absent in V3.3; randomized/allocated n=62 per arm is "
            "used with an explicit audit flag."
        ),
        "allow_allocated_n_fallback": True,
    },
]



Z_975 = 1.959963984540054

SHEN_POST_TABLE2 = {
    "O14": {
        "source_outcome_name": "OSCE score, post-intervention (Table 2)",
        "ai_mean": 83.1, "ai_sd": 6.1,
        "control_mean": 74.2, "control_sd": 6.9,
        "ai_n": 40, "control_n": 40,
    },
    "O1": {
        "source_outcome_name": "Clinical reasoning score, post-intervention (Table 2)",
        "ai_mean": 7.2, "ai_sd": 1.0,
        "control_mean": 6.1, "control_sd": 1.1,
        "ai_n": 40, "control_n": 40,
    },
}

EXCLUDED_PAPER_IDS = {
    "R000024", "R000169", "R000648", "R000678", "R000711",
    "R000916", "R001245", "R000397", "R001044", "R001201",
}


def resolve_input_root(cli_value: str | None) -> Path:
    if cli_value:
        return Path(cli_value).expanduser().resolve()

    env_value = os.environ.get("V33_OUTPUT_ROOT")
    if env_value:
        return Path(env_value).expanduser().resolve()

    if DEFAULT_SERVER_INPUT_ROOT.exists():
        return DEFAULT_SERVER_INPUT_ROOT

    return Path(__file__).resolve().parent


def load_source_tables(input_root: Path) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    for key, filename in SOURCE_FILES.items():
        path = input_root / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Required V3.3 source file not found: {path}\n"
                f"Use --input-root or set V33_OUTPUT_ROOT."
            )
        tables[key] = pd.read_csv(path)

    return tables


def selected_row(
    tables: dict[str, pd.DataFrame],
    selection: dict[str, Any],
) -> pd.Series:
    table = tables[selection["source"]]

    mask = (
        table["paper_id"].astype(str).eq(selection["paper_id"])
        & table["outcome_id"].astype(str).eq(selection["outcome_id"])
    )

    matches = table.loc[mask]

    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one row for "
            f"{selection['paper_id']} {selection['outcome_id']} "
            f"in source={selection['source']}; found {len(matches)}."
        )

    return matches.iloc[0]


def preferred_stat_type(row: pd.Series) -> str:
    return "post_score"


def choose_arm(
    arms: list[dict[str, Any]],
    roles: set[str],
    stat_type: str,
) -> dict[str, Any]:
    candidates = [
        arm for arm in arms
        if arm.get("group_role") in roles
        and arm.get("stat_type") == stat_type
    ]

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one arm with roles={roles} and stat_type={stat_type}; "
            f"found {len(candidates)}."
        )

    return candidates[0]


def numeric(value: Any, label: str) -> float:
    if value is None:
        raise RuntimeError(f"Missing numeric value: {label}")
    try:
        output = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid numeric value for {label}: {value!r}") from exc

    if not math.isfinite(output):
        raise RuntimeError(f"Non-finite numeric value for {label}: {value!r}")

    return output


def sample_size_for_arm(
    arm: dict[str, Any],
    *,
    allow_allocated_fallback: bool,
    paper_id: str,
) -> tuple[int, str]:
    analyzed = arm.get("n_analyzed_for_outcome")
    if analyzed is not None and not pd.isna(analyzed):
        return int(analyzed), "n_analyzed_for_outcome"

    if allow_allocated_fallback:
        allocated = arm.get("n_randomized_or_allocated")
        if allocated is None or pd.isna(allocated):
            raise RuntimeError(
                f"{paper_id}: n_analyzed is missing and randomized/allocated n "
                f"is also unavailable."
            )

        return int(allocated), "n_randomized_or_allocated_fallback"

    raise RuntimeError(
        f"{paper_id}: n_analyzed_for_outcome is missing. "
        f"No fallback is permitted for this selected effect."
    )


def hedges_g_independent_groups(
    *,
    mean_ai: float,
    sd_ai: float,
    n_ai: int,
    mean_control: float,
    sd_control: float,
    n_control: int,
) -> dict[str, float]:
    if n_ai < 2 or n_control < 2:
        raise RuntimeError("At least two observations per arm are required.")
    if sd_ai <= 0 or sd_control <= 0:
        raise RuntimeError("Arm SDs must be positive.")

    df = n_ai + n_control - 2

    pooled_sd = math.sqrt(
        (
            (n_ai - 1) * sd_ai**2
            + (n_control - 1) * sd_control**2
        ) / df
    )

    if pooled_sd <= 0:
        raise RuntimeError("Pooled SD must be positive.")

    cohens_d = (mean_ai - mean_control) / pooled_sd

    correction_j = 1.0 - 3.0 / (4.0 * df - 1.0)
    hedges_g = correction_j * cohens_d

    variance_d = (
        (n_ai + n_control) / (n_ai * n_control)
        + cohens_d**2 / (2.0 * df)
    )
    variance_g = correction_j**2 * variance_d
    standard_error = math.sqrt(variance_g)

    return {
        "numerator_raw": mean_ai - mean_control,
        "standardizer_pooled_post_sd": pooled_sd,
        "effect": hedges_g,
        "lower": hedges_g - Z_975 * standard_error,
        "upper": hedges_g + Z_975 * standard_error,
        "variance": variance_g,
        "standard_error": standard_error,
        "cohens_d": cohens_d,
        "correction_j": correction_j,
    }


def build_study_effects(
    tables: dict[str, pd.DataFrame],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for selection in SELECTIONS:
        if selection["paper_id"] in EXCLUDED_PAPER_IDS:
            raise RuntimeError("Excluded paper selected in primary Figure 7: "
                               + selection["paper_id"])

        row = selected_row(tables, selection)

        shen_override = (selection["paper_id"] == "R000018")
        if shen_override:
            original = SHEN_POST_TABLE2[selection["outcome_id"]]
            raw_arms = json.dumps([
                {"group_role": "generative_ai_simulated_patient", "stat_type": "post_score",
                 "mean": original["ai_mean"], "sd": original["ai_sd"],
                 "n_analyzed_for_outcome": original["ai_n"]},
                {"group_role": "control_or_comparator", "stat_type": "post_score",
                 "mean": original["control_mean"], "sd": original["control_sd"],
                 "n_analyzed_for_outcome": original["control_n"]},
            ])
        else:
            raw_arms = row.get("arm_statistics_json")
        if not isinstance(raw_arms, str) or not raw_arms.strip():
            raise RuntimeError(
                f"{selection['paper_id']} {selection['outcome_id']}: "
                f"arm_statistics_json is empty."
            )

        arms = json.loads(raw_arms)
        if not isinstance(arms, list):
            raise RuntimeError(
                f"{selection['paper_id']} {selection['outcome_id']}: "
                f"arm_statistics_json is not a list."
            )

        stat_type = preferred_stat_type(row)
        if not shen_override and str(row.get("timepoint", "")).lower() == "change_from_baseline":
            print(f"NOTE: {selection['paper_id']} {selection['outcome_id']} has change timepoint metadata; post arms will be required.")

        ai_arm = choose_arm(
            arms,
            {"generative_ai_simulated_patient"},
            stat_type,
        )
        control_arm = choose_arm(
            arms,
            {"control_or_comparator", "human_standardized_patient"},
            stat_type,
        )

        allow_fallback = bool(selection.get("allow_allocated_n_fallback", False))

        n_ai, n_ai_basis = sample_size_for_arm(
            ai_arm,
            allow_allocated_fallback=allow_fallback,
            paper_id=selection["paper_id"],
        )
        n_control, n_control_basis = sample_size_for_arm(
            control_arm,
            allow_allocated_fallback=allow_fallback,
            paper_id=selection["paper_id"],
        )

        mean_ai = numeric(ai_arm.get("mean"), "AI mean")
        sd_ai = numeric(ai_arm.get("sd"), "AI SD")
        mean_control = numeric(control_arm.get("mean"), "control mean")
        sd_control = numeric(control_arm.get("sd"), "control SD")

        effect = hedges_g_independent_groups(
            mean_ai=mean_ai,
            sd_ai=sd_ai,
            n_ai=n_ai,
            mean_control=mean_control,
            sd_control=sd_control,
            n_control=n_control,
        )

        n_basis = (
            n_ai_basis
            if n_ai_basis == n_control_basis
            else f"AI:{n_ai_basis}; control:{n_control_basis}"
        )

        record = {
            "domain": selection["domain"],
            "study": selection["study"],
            "model": selection["model"],
            "design_group": "comparative",
            "effect": effect["effect"],
            "lower": effect["lower"],
            "upper": effect["upper"],
            "variance": effect["variance"],

            "paper_id": selection["paper_id"],
            "source_table": SOURCE_FILES[selection["source"]],
            "outcome_id": selection["outcome_id"],
            "outcome_name": (original["source_outcome_name"] if shen_override
                             else str(row.get("outcome_name_verbatim", ""))),
            "source_evidence": (
                "Shen et al. (2026), original Table 2; "
                "doi:10.3389/fmed.2026.1825465; post intervention"
                if shen_override else f"V3.3 CSV: {SOURCE_FILES[selection['source']]}"
            ),
            "numerator_post_mean_difference": effect["numerator_raw"],
            "standardizer_pooled_post_sd": effect["standardizer_pooled_post_sd"],
            "outcome_construct": str(row.get("outcome_construct", "")),
            "design": str(row.get("design", "")),
            "intervention_contrast_type": str(
                row.get("intervention_contrast_type", "")
            ),
            "risk_of_bias_overall": str(row.get("risk_of_bias_overall", "")),
            "article_generativity_status": str(
                row.get("article_generativity_status", "")
            ),
            "stat_type_used": stat_type,
            "original_preferred_effect_source": str(row.get("preferred_effect_source", "")),
            "n_ai": n_ai,
            "n_control": n_control,
            "n_basis": n_basis,
            "mean_ai": mean_ai,
            "sd_ai": sd_ai,
            "mean_control": mean_control,
            "sd_control": sd_control,
            "cohens_d": effect["cohens_d"],
            "hedges_correction_j": effect["correction_j"],
            "standard_error": effect["standard_error"],
            "selection_note": selection["selection_note"],
        }

        records.append(record)

        if "fallback" in n_basis:
            print(
                f"WARNING: {selection['paper_id']} {selection['outcome_id']} "
                f"uses randomized/allocated n as the effect-size denominator "
                f"because n_analyzed_for_outcome is missing."
            )

    for domain in DOMAIN_ORDER:
        domain_records = [r for r in records if r["domain"] == domain]
        expected = EXPECTED_K[domain]

        if len(domain_records) != expected:
            raise RuntimeError(
                f"{domain}: expected k={expected}, found {len(domain_records)}."
            )

        ids = [r["paper_id"] for r in domain_records]
        if len(ids) != len(set(ids)):
            raise RuntimeError(
                f"{domain}: duplicate paper within domain: {ids}"
            )

    return records



def reml_objective(
    tau_squared: float,
    effects: np.ndarray,
    variances: np.ndarray,
) -> float:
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

    pi_critical = float(student_t.ppf(0.975, df=number_of_effects - 2)) if number_of_effects > 2 else float('nan')
    pi_se = math.sqrt(tau_squared + pooled_standard_error**2)
    prediction_lower = pooled_effect - pi_critical * pi_se
    prediction_upper = pooled_effect + pi_critical * pi_se

    return {
        "k": number_of_effects,
        "estimate": pooled_effect,
        "prediction_lower": prediction_lower,
        "prediction_upper": prediction_upper,
        "lower": lower,
        "upper": upper,
        "tau_squared": tau_squared,
        "i_squared": i_squared,
    }


def calculate_pooled_estimates(
    records: list[dict[str, Any]],
) -> dict[str, dict[str, float | int]]:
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



def wrap_domain_label(domain: str) -> str:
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


def wrap_model_label(model: str) -> str:
    return model


def add_diamond(
    axis: plt.Axes,
    estimate: float,
    lower: float,
    upper: float,
    y_position: float,
) -> None:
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
    study_effects: list[dict[str, Any]],
    pooled_results: dict[str, dict[str, float | int]],
) -> list[dict[str, Any]]:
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

        for record in study_effects:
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



def create_forest_plot(
    study_effects: list[dict[str, Any]],
    pooled_results: dict[str, dict[str, float | int]],
    png_path: Path,
    pdf_path: Path,
) -> None:
    rows = construct_plot_rows(study_effects, pooled_results)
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
        figsize=(17.4, figure_height),
        constrained_layout=False,
    )

    grid = figure.add_gridspec(
        nrows=1,
        ncols=4,
        width_ratios=[3.15, 2.25, 2.45, 1.85],
        left=0.035,
        right=0.990,
        top=0.945,
        bottom=0.085,
        wspace=0.030,
    )

    study_axis = figure.add_subplot(grid[0, 0])
    model_axis = figure.add_subplot(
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

    model_axis.text(
        0.0,
        header_y,
        "Model used",
        transform=model_axis.get_yaxis_transform(),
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
        model_axis,
        forest_axis,
        value_axis,
    ):
        axis.axhline(
            header_y - 0.46,
            color="#333333",
            linewidth=1.0,
            clip_on=False,
        )

    for row, y_position in zip(rows, y_positions):
        row_type = row["row_type"]

        if row_type == "spacer":
            continue

        if row_type == "domain":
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

            model_not_reported = row["model"] == "NR"
            model_axis.text(
                0.0,
                y_position,
                wrap_model_label(row["model"]),
                transform=model_axis.get_yaxis_transform(),
                ha="left",
                va="center",
                fontsize=12.7,
                linespacing=1.03,
                color="#666666" if model_not_reported else "#222222",
                fontstyle="italic" if model_not_reported else "normal",
            )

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

        estimate = float(row["estimate"])
        lower = float(row["lower"])
        upper = float(row["upper"])
        number_of_effects = int(row["k"])

        for axis in (
            study_axis,
            model_axis,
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
        "Hedges g; positive values favor the intervention incorporating an AI simulated patient",
        fontsize=14.5,
        labelpad=14,
    )

    for axis in (
        study_axis,
        model_axis,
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
        model_axis,
        value_axis,
    ):
        axis.set_xlim(0.0, 1.0)
        axis.set_xticks([])
        axis.spines["bottom"].set_visible(False)

    figure.savefig(
        png_path,
        dpi=400,
        bbox_inches="tight",
    )
    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )
    plt.close(figure)



def export_pooled_results(
    pooled_results: dict[str, dict[str, float | int]],
    path: Path,
) -> None:
    with path.open(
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
                "prediction_lower",
                "prediction_upper",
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
                    "prediction_lower": f'{result["prediction_lower"]:.6f}',
                    "prediction_upper": f'{result["prediction_upper"]:.6f}',
                }
            )


def export_effect_audit(
    study_effects: list[dict[str, Any]],
    path: Path,
) -> None:
    fields = [
        "domain",
        "paper_id",
        "study",
        "model",
        "source_table",
        "outcome_id",
        "outcome_name",
        "source_evidence",
        "outcome_construct",
        "design",
        "intervention_contrast_type",
        "risk_of_bias_overall",
        "article_generativity_status",
        "stat_type_used",
        "original_preferred_effect_source",
        "n_ai",
        "n_control",
        "n_basis",
        "mean_ai",
        "sd_ai",
        "mean_control",
        "sd_control",
        "numerator_post_mean_difference",
        "standardizer_pooled_post_sd",
        "cohens_d",
        "hedges_correction_j",
        "effect",
        "standard_error",
        "lower",
        "upper",
        "variance",
        "selection_note",
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fields)
        writer.writeheader()

        for record in study_effects:
            writer.writerow(
                {
                    key: record.get(key, "")
                    for key in fields
                }
            )



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recreate revised Figure 7 from V3.3 CSVs using the exact "
            "4/4/4/4 study-domain composition."
        )
    )
    parser.add_argument(
        "--self-test-shen", action="store_true",
        help="Verify the published Shen Table 2 Hedges g values without V3.3 inputs.",
    )
    parser.add_argument(
        "--input-root",
        default=None,
        help=(
            "Directory containing the V3.3 CSV files. Defaults to "
            "V33_OUTPUT_ROOT, then the standard server output path."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to the script directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test_shen:
        for outcome_id, v in SHEN_POST_TABLE2.items():
            eff = hedges_g_independent_groups(
                mean_ai=v["ai_mean"], sd_ai=v["ai_sd"], n_ai=v["ai_n"],
                mean_control=v["control_mean"], sd_control=v["control_sd"],
                n_control=v["control_n"],
            )
            print(outcome_id, v["source_outcome_name"],
                  f'g={eff["effect"]:.6f}',
                  f'95%CI=({eff["lower"]:.6f}, {eff["upper"]:.6f})',
                  f'variance={eff["variance"]:.7f}',
                  f'SD_pooled_post={eff["standardizer_pooled_post_sd"]:.6f}')
        return

    from figure7_whitelist_guard import require_whitelisted_figure7_selections
    require_whitelisted_figure7_selections(SELECTIONS)

    input_root = resolve_input_root(args.input_root)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else Path(__file__).resolve().parent
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    png_path = output_dir / PNG_NAME
    pdf_path = output_dir / PDF_NAME
    pooled_csv_path = output_dir / POOLED_CSV_NAME
    audit_csv_path = output_dir / AUDIT_CSV_NAME

    print(f"Input root: {input_root}")
    print(f"Output directory: {output_dir}")

    tables = load_source_tables(input_root)
    study_effects = build_study_effects(tables)
    pooled_results = calculate_pooled_estimates(study_effects)

    export_effect_audit(study_effects, audit_csv_path)
    export_pooled_results(pooled_results, pooled_csv_path)
    create_forest_plot(
        study_effects,
        pooled_results,
        png_path,
        pdf_path,
    )

    print()
    print("Selected study effects")
    print("=" * 96)

    for domain in DOMAIN_ORDER:
        print(domain)
        for record in study_effects:
            if record["domain"] != domain:
                continue

            print(
                f"  {record['paper_id']} | {record['study']} | "
                f"{record['outcome_id']} | "
                f"g={record['effect']:.3f} "
                f"[{record['lower']:.3f}, {record['upper']:.3f}] | "
                f"n={record['n_ai']} vs {record['n_control']} | "
                f"{record['n_basis']}"
            )

    print()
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
    print(f"Saved PNG: {png_path}")
    print(f"Saved PDF: {pdf_path}")
    print(f"Saved pooled CSV: {pooled_csv_path}")
    print(f"Saved selected-effect audit CSV: {audit_csv_path}")


if __name__ == "__main__":
    main()
