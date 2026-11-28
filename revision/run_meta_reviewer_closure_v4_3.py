#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2
from scipy.stats import t as student_t


# =============================================================================
# 1. Configuration
# =============================================================================

PROJECT_ROOT = Path("/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview")
SCRIPT_ROLE = "reviewer_closure_harmonized_post_SMD_with_descriptive_maximum_inclusion"
DEFAULT_INPUT_ROOT = (
    PROJECT_ROOT
    / "AIPatientReview_Server"
    / "LabelResults"
    / "Full"
    / "10_Meta_Reanalysis_V3_3_ChatAnywhere"
)

PRIMARY_SCRIPT_NAME = "plot_figure7_revised_four_domain_v4_2.py"
MAXIMUM_SCRIPT_NAME = "run_maximum_inclusive_sensitivity_v4_2.py"


# Article-level exclusions after the original 157-article screening audit.
# These ten IDs are excluded from *all* scoped primary and broad inventories.
SCOPE_EXCLUDED_PAPER_IDS = {
    "R000024", "R000169", "R000648", "R000678", "R000711",
    "R000916", "R001245", "R000397", "R001044", "R001201",
}
SCOPE_ORIGINAL_ARTICLE_N = 157
SCOPE_RETAINED_ARTICLE_N = 147

# Strict-generation sensitivity: VERIFIED requires direct patient-role
# language-model response generation in the published system description;
# automated feedback, NLP in source-indexing, and generic "AI" labels are
# insufficient. This is intentionally distinct from the broader 10-exclusion
# scope audit (which applies the authors' inclusive NLP eligibility rule).
PRIMARY_GENERATION_EVIDENCE = {
    "R000046": ("verified", "GPT-5.2 simulated patient responds in role to learner questions", "10.1186/s12909-026-09219-2"),
    "R000066": ("verified", "DeepSeek-R1 used as AI-VSP dialogue model during the encounter", "10.3389/fpubh.2026.1768518"),
    "R000314": ("verified", "Baichuan LLM digital patient conducts learner history-taking", "10.1038/s41746-025-01841-6"),
    "R000095": ("not_verified", "LLM-generated feedback is established; dynamic LM patient-role responses not separately demonstrated", "10.2196/90368"),
    "R000174": ("not_verified", "AI-guided dialogue/voice and automatic assessment established; generative patient-response model not named", "10.1016/j.nedt.2025.106968"),
    "R000341": ("verified", "Custom OpenAI GPT patient simulated direct history-taking encounter", "10.1186/s12909-025-07614-9"),
    "R000017": ("not_verified", "DoctorU patient interaction supported; deployed model mechanism in this trial not independently specified", "10.1080/10872981.2026.2670047"),
    "R000018": ("verified", "Reported generative LM virtual patient combined with human SP training", "10.3389/fmed.2026.1825465"),
    "R000089": ("not_verified", "NLP is used in a knowledge graph upstream, while virtual patient dialogues rely on curated templates; patient-response LM unconfirmed", "10.3389/fmed.2026.1768388"),
}

# Only identified exact (first-author/year) crosswalks are used to prevent an
# excluded source from returning under a legacy study-display label. Xu 2026
# is the only first-author Xu 2026 in the 157-article manifest, R001201;
# this mapping is explicitly recorded in the exported scope-exclusion audit.
LEGACY_EXCLUSION_STUDY_CROSSWALK = {
    "xu (2026)": "R001201",
}

DOMAIN_ORDER = [
    "History Taking & Information Gathering",
    "Communication & Empathy",
    "OSCE Global Assessment & Overall Competence",
    "Clinical Reasoning & Diagnostic Performance",
]

DOMAIN_SHORT = {
    "History Taking & Information Gathering": "History taking and information gathering",
    "Communication & Empathy": "Communication and empathy",
    "OSCE Global Assessment & Overall Competence": "OSCE global assessment and overall competence",
    "Clinical Reasoning & Diagnostic Performance": "Clinical reasoning and diagnostic performance",
}

# Exact primary-study bibliography keys already used in the Supplement.
BIBKEY_BY_PAPER = {
    "R000046": "Gao2026-bo",
    "R000066": "Sun2026-no",
    "R000095": "Borg2026-mf",
    "R000174": "Chen2026-jg",
    "R000314": "Luo2025-uy",
    "R000341": "Wang2025-br",
    "R000017": "Wang2026-zi",
    "R000018": "Shen2026-da",
    "R000089": "Ji2026-xq",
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

# No automatic override of human RoB judgments. In particular, a ROBINS-I
# Serious confounding domain cannot coexist with a Moderate overall judgment.
# The final result-level human-appraised CSV is the authority; fail on conflict.
# Human-adjudicated CSV is authoritative; no silent overrides.
ROB_OVERALL_OVERRIDES = {}
# Tool-specific prespecified exclusion rule (not an ordinal scale):
# RoB 2: High only. ROBINS-I: Moderate, Serious, Critical.
ROB2_EXCLUDE_LEVELS = {"high"}
ROBINSI_EXCLUDE_LEVELS = {"moderate", "serious", "critical"}

# Operational definitions are manuscript-level definitions, not extracted labels.
DOMAIN_OPERATIONALIZATION = {
    "History Taking & Information Gathering": {
        "definition": (
            "Directly assessed acquisition, organization, or completeness of "
            "patient information during a simulated clinical encounter."
        ),
        "included": (
            "History-taking completeness, information-gathering checklist totals, "
            "and communication-instrument content/information-elicitation scores."
        ),
        "excluded": (
            "Self-efficacy, confidence, satisfaction, perceived learning, and "
            "history-taking outcomes without a controlled directly assessed contrast."
        ),
    },
    "Communication & Empathy": {
        "definition": (
            "Directly observed interpersonal communication, empathic behavior, or "
            "closely related humanistic/professional interaction during the encounter."
        ),
        "included": (
            "Communication totals or subscales, empathic communication ratings, and "
            "externally rated humanistic/professional interaction."
        ),
        "excluded": (
            "Communication confidence, attitudes, satisfaction, perceived empathy, "
            "and uncontrolled learner self-report."
        ),
    },
    "OSCE Global Assessment & Overall Competence": {
        "definition": (
            "Composite or global directly assessed clinical-performance measures "
            "intended to summarize overall competence across the simulated encounter."
        ),
        "included": (
            "OSCE totals, Mini-CEX overall competence, and structured global "
            "clinical-performance scores."
        ),
        "excluded": (
            "Single knowledge tests, isolated attitudinal measures, and purely "
            "subjective learner perceptions."
        ),
    },
    "Clinical Reasoning & Diagnostic Performance": {
        "definition": (
            "Directly assessed diagnostic interpretation, clinical judgment, or "
            "reasoning performance using predefined answers, rubrics, or expert ratings."
        ),
        "included": (
            "Diagnostic accuracy/interpretation, clinical-judgment scores, and "
            "structured clinical-reasoning performance."
        ),
        "excluded": (
            "Perceived reasoning ability, satisfaction, and uncontrolled "
            "within-person improvement."
        ),
    },
}


# =============================================================================
# 2. CLI and dynamic loading
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--effect-audit-csv", type=Path, default=None,
        help=("Reproducible harmonized 16-effect post-score audit CSV. If omitted, "
              "the script first looks for Primary_16_StudyDomain_EffectSize_Audit.csv "
              "beside this script, then falls back to the V3.3 source tables.")
    )
    p.add_argument(
        "--manifest-jsonl", type=Path, default=None,
        help="Original 157-paper article manifest for auditable ten-paper removal; defaults to adjacent combined_manifest_source_157.jsonl."
    )
    p.add_argument(
        "--grade-csv", type=Path, default=None,
        help="Optional reviewed GRADE CSV (four domains); defaults to adjacent evidence-grounded proposed GRADE CSV if available."
    )
    p.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help="V3.3 output root.",
    )
    p.add_argument(
        "--primary-script",
        type=Path,
        default=None,
        help=f"Path to {PRIMARY_SCRIPT_NAME}.",
    )
    p.add_argument(
        "--maximum-script",
        type=Path,
        default=None,
        help=f"Path to {MAXIMUM_SCRIPT_NAME}.",
    )
    p.add_argument(
        "--rob-csv",
        type=Path,
        default=None,
        help=(
            "Final manually reviewed primary RoB long CSV. "
            "If omitted, several common locations are tried."
        ),
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to <PROJECT_ROOT>/V4_3_Reviewer_Closure.",
    )
    return p.parse_args()


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_rob_csv(cli: Path | None, input_root: Path, script_dir: Path) -> Path:
    candidates = []
    if cli is not None:
        candidates.append(cli)

    candidates.extend(
        [
            script_dir / "primary_fig7_rob_domain_long_v4_3_revised_manual.csv",
            script_dir / "primary_fig7_rob_domain_long_v4_2_revised_manual.csv",
            script_dir / "primary_fig7_rob_domain_long_v4_2_revised_manual_overall_rule.csv",
            input_root
            / "11_Meta_Analysis_V4_2_RoB"
            / "primary_fig7_rob_domain_long_v4_2_revised_manual.csv",
            input_root
            / "11_Meta_Analysis_V4_2_RoB"
            / "primary_fig7_rob_domain_long_v4_2_revised.csv",
        ]
    )

    for path in candidates:
        path = path.expanduser().resolve()
        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not locate a manually reviewed primary RoB CSV. "
        "Pass --rob-csv explicitly."
    )


# =============================================================================
# 3. Utilities
# =============================================================================

def norm(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def norm_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", norm(value).lower()).strip("_")


def study_author_year_key(value: Any) -> str:
    """
    Stable key for mapping a RoB study_display to the primary paper_id.

    Examples
    --------
    "Wang et al. (2025)" -> "wang|2025"
    "Wang et al. (2026)" -> "wang|2026"
    "Chen (2026)"        -> "chen|2026"
    """
    x = norm(value).lower()

    # The previous version accidentally used a regex that searched for a
    # literal backslash followed by "d", so the publication year was never
    # captured and both Wang studies collapsed to the key "wang|".
    year_match = re.search(r"\b(?:19|20)\d{2}\b", x)
    author_match = re.search(r"[a-z]+", x)

    if author_match is None:
        raise RuntimeError(
            f"Could not extract first-author token from study display: {value!r}"
        )
    if year_match is None:
        raise RuntimeError(
            f"Could not extract publication year from study display: {value!r}"
        )

    author = author_match.group(0)
    year = year_match.group(0)
    return f"{author}|{year}"


def first_nonempty(*values: Any) -> str:
    for value in values:
        text = norm(value)
        if text:
            return text
    return ""


def is_randomized_design(design: str) -> bool:
    x = norm_token(design)
    if "nonrandom" in x:
        return False
    return "random" in x


def excluded_by_tool_specific_rob_rule(tool: str, overall: str) -> bool:
    """RoB 2 Some concerns != ROBINS-I Moderate; avoid generic ordinal mapping."""
    t, r = norm_token(tool), norm_token(overall)
    if t.startswith("rob2") or t.startswith("rob_2"):
        if r not in {"low", "some_concerns", "high"}:
            raise RuntimeError(f"Invalid RoB 2 overall judgment: {overall!r}")
        return r in ROB2_EXCLUDE_LEVELS
    if t in {"robins_i", "robins"}:
        if r not in {"low", "moderate", "serious", "critical"}:
            raise RuntimeError(f"Invalid ROBINS-I overall judgment: {overall!r}")
        return r in ROBINSI_EXCLUDE_LEVELS
    raise RuntimeError(f"Unknown RoB tool: {tool!r}; refuse unknown exclusion rule")


def latex_escape(text: Any) -> str:
    x = norm(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    # Character-wise replacement avoids re-escaping braces/backslashes that
    # are inserted by earlier replacements.
    return "".join(replacements.get(ch, ch) for ch in x)


def fmt_num(value: Any, digits: int = 2) -> str:
    try:
        x = float(value)
    except Exception:
        return "NR"
    if not math.isfinite(x):
        return "NR"
    return f"{x:.{digits}f}"


def fmt_ci(est: Any, lo: Any, hi: Any) -> str:
    return f"{fmt_num(est)} [{fmt_num(lo)}, {fmt_num(hi)}]"


def material_change(primary: dict[str, Any], sensitivity: dict[str, Any]) -> bool:
    """Transparent flag, used only as supportive context for certainty review."""
    if primary is None or sensitivity is None:
        return True
    p = float(primary["estimate"])
    s = float(sensitivity["estimate"])
    if np.sign(p) != np.sign(s) and abs(p) > 1e-12 and abs(s) > 1e-12:
        return True
    return abs(p - s) >= 0.20


# =============================================================================
# 4. Meta-analysis statistics
# =============================================================================

def reml_objective(tau2: float, y: np.ndarray, v: np.ndarray) -> float:
    w = 1.0 / (v + tau2)
    mu = np.sum(w * y) / np.sum(w)
    return 0.5 * (
        np.sum(np.log(v + tau2))
        + np.log(np.sum(w))
        + np.sum(w * (y - mu) ** 2)
    )


def pool_reml_mhk(records: list[dict[str, Any]]) -> dict[str, float | int]:
    if len(records) < 2:
        raise ValueError("At least two effects are required.")

    y = np.asarray([float(r["effect"]) for r in records], dtype=float)
    v = np.asarray([float(r["variance"]) for r in records], dtype=float)
    k = len(records)

    upper = max(
        10.0,
        float(np.var(y, ddof=1) * 20.0 + np.max(v)),
    )
    opt = minimize_scalar(
        reml_objective,
        bounds=(0.0, upper),
        args=(y, v),
        method="bounded",
        options={"xatol": 1e-12},
    )
    tau2 = max(0.0, float(opt.x))

    wr = 1.0 / (v + tau2)
    mu = float(np.sum(wr * y) / np.sum(wr))

    hk_scale = float(np.sum(wr * (y - mu) ** 2) / (k - 1))
    modified_scale = max(1.0, hk_scale)
    se_mu = math.sqrt(modified_scale / float(np.sum(wr)))
    tcrit = float(student_t.ppf(0.975, df=k - 1))
    ci_lo = mu - tcrit * se_mu
    ci_hi = mu + tcrit * se_mu

    wf = 1.0 / v
    fixed_mu = float(np.sum(wf * y) / np.sum(wf))
    q = float(np.sum(wf * (y - fixed_mu) ** 2))
    q_df = k - 1
    q_p = float(chi2.sf(q, q_df))
    i2 = max(0.0, (q - q_df) / q * 100.0) if q > 0 else 0.0

    # Random-effects prediction interval.
    # A t_{k-2} critical value is intentionally used to reflect the very small
    # number of studies. With k=3 after sensitivity restriction, the interval
    # will often be extremely wide; that is informative rather than a failure.
    if k >= 3:
        pi_tcrit = float(student_t.ppf(0.975, df=k - 2))
        pi_se = math.sqrt(tau2 + se_mu**2)
        pi_lo = mu - pi_tcrit * pi_se
        pi_hi = mu + pi_tcrit * pi_se
    else:
        pi_lo = np.nan
        pi_hi = np.nan

    return {
        "k": k,
        "estimate": mu,
        "lower": ci_lo,
        "upper": ci_hi,
        "tau_squared": tau2,
        "i_squared": i2,
        "q": q,
        "q_df": q_df,
        "q_p": q_p,
        "prediction_interval_lower": pi_lo,
        "prediction_interval_upper": pi_hi,
        "hk_scale": hk_scale,
        "modified_hk_scale": modified_scale,
    }


def validate_postscore_derivations(records: list[dict[str, Any]]) -> None:
    """Validate the complete reviewer-required input chain in either input mode.

    A source's Hedges g/variance must agree with its numerator, pooled post SD,
    effect correction and sampling variance. Fail closed on missing arm data.
    """
    for r in records:
        pid=r.get('paper_id')
        if r.get('stat_type_used') != 'post_score':
            raise RuntimeError(f"{pid}: primary effect must be a post-score SMD")
        needed=('n_ai','n_control','mean_ai','mean_control','sd_ai','sd_control')
        if any(k not in r or norm(r[k]) in ('','nan','None') for k in needed):
            raise RuntimeError(f"{pid}: missing arm-level inputs: {needed}")
        ni,nc=int(r['n_ai']),int(r['n_control'])
        mi,mc=float(r['mean_ai']),float(r['mean_control'])
        si,sc=float(r['sd_ai']),float(r['sd_control'])
        if ni<2 or nc<2 or si<=0 or sc<=0:
            raise RuntimeError(f"{pid}: impossible arm-level inputs")
        df=ni+nc-2
        pooled_sd=math.sqrt(((ni-1)*si*si+(nc-1)*sc*sc)/df)
        d=(mi-mc)/pooled_sd
        j=1.0-3.0/(4*df-1.0)
        g=j*d
        var=j*j*((ni+nc)/(ni*nc)+d*d/(2*df))
        if not math.isclose(g,float(r['effect']),rel_tol=1e-5,abs_tol=2e-5):
            raise RuntimeError(f"{pid}: derived g={g:.9f} != supplied {r['effect']}")
        if not math.isclose(var,float(r['variance']),rel_tol=1e-5,abs_tol=2e-5):
            raise RuntimeError(f"{pid}: derived v={var:.9f} != supplied {r['variance']}")
        se=math.sqrt(var)
        expected_lo=g-1.96*se
        expected_hi=g+1.96*se
        if not math.isclose(expected_lo,float(r['lower']),rel_tol=1e-5,abs_tol=2e-5):
            raise RuntimeError(f"{pid}: study-level CI lower does not match g +/- 1.96*SE")
        if not math.isclose(expected_hi,float(r['upper']),rel_tol=1e-5,abs_tol=2e-5):
            raise RuntimeError(f"{pid}: study-level CI upper does not match g +/- 1.96*SE")
        r['numerator']=mi-mc
        r['pooled_post_sd']=pooled_sd
        r['cohens_d']=d
        r['hedges_correction_j']=j
        r['standard_error']=math.sqrt(var)
        # Do not silently infer/analyze sample size for Ji: preserve the flag.
        if pid=='R000089':
            r['analysis_warning']='Outcome-specific analyzed n unverified; n=62 allocated per arm; see no-Ji sensitivity.'
        if pid=='R000095':
            r['analysis_warning']='Nonrandomized AI feedback-addition contrast; source analyzed OSCE subscores with Mann-Whitney U.'


def pool_by_domain(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out = {}
    for domain in DOMAIN_ORDER:
        sub = [r for r in records if r["domain"] == domain]
        if len(sub) < 2:
            out[domain] = None
        else:
            out[domain] = pool_reml_mhk(sub)
    return out


# =============================================================================
# 5. Primary data and human-reviewed metadata
# =============================================================================

def selected_metadata(core, tables, input_root: Path) -> pd.DataFrame:
    unit_path = input_root / "meta_candidate_units_v3_3.csv"
    outcome_path = input_root / "meta_candidate_outcomes_v3_3.csv"

    unit_df = pd.read_csv(unit_path) if unit_path.exists() else pd.DataFrame()
    outcome_df = pd.read_csv(outcome_path) if outcome_path.exists() else pd.DataFrame()

    rows = []

    for selection in core.SELECTIONS:
        src = core.selected_row(tables, selection)

        paper_id = selection["paper_id"]
        outcome_id = selection["outcome_id"]
        study_id = norm(src.get("study_id"))
        system_id = norm(src.get("system_id"))
        evaluation_id = norm(src.get("evaluation_id"))

        unit = None
        if not unit_df.empty:
            mask = (
                unit_df["paper_id"].astype(str).eq(paper_id)
                & unit_df["study_id"].astype(str).eq(study_id)
                & unit_df["system_id"].astype(str).eq(system_id)
                & unit_df["evaluation_id"].astype(str).eq(evaluation_id)
            )
            m = unit_df.loc[mask]
            if len(m) == 1:
                unit = m.iloc[0]

        outcome = None
        if not outcome_df.empty:
            mask = (
                outcome_df["paper_id"].astype(str).eq(paper_id)
                & outcome_df["study_id"].astype(str).eq(study_id)
                & outcome_df["system_id"].astype(str).eq(system_id)
                & outcome_df["evaluation_id"].astype(str).eq(evaluation_id)
                & outcome_df["outcome_id"].astype(str).eq(outcome_id)
            )
            m = outcome_df.loc[mask]
            if len(m) == 1:
                outcome = m.iloc[0]

        def u(field: str) -> str:
            return "" if unit is None else norm(unit.get(field))

        def o(field: str) -> str:
            return "" if outcome is None else norm(outcome.get(field))

        intervention = first_nonempty(
            u("intervention_description"),
            norm(src.get("intervention_description")),
            selection.get("selection_note"),
        )

        comparator = first_nonempty(
            u("comparator_description"),
            o("comparison_description"),
            norm(src.get("comparison_description")),
            u("comparator_types"),
        )

        instrument = first_nonempty(
            o("instrument_or_metric"),
            norm(src.get("instrument_or_metric")),
            norm(src.get("outcome_name_verbatim")),
        )

        measurement_basis = first_nonempty(
            o("measurement_basis"),
            norm(src.get("measurement_basis")),
        )

        objectivity = first_nonempty(
            o("objectivity_class"),
            norm(src.get("objectivity_class")),
        )

        assessment = " | ".join(
            x for x in [instrument, measurement_basis, objectivity] if x
        )

        timepoint = first_nonempty(
            o("timepoint_description"),
            o("timepoint"),
            norm(src.get("timepoint_description")),
            norm(src.get("timepoint")),
            core.preferred_stat_type(src),
        )

        strict_generativity = first_nonempty(
            norm(src.get("article_strict_generativity")),
            norm(src.get("strict_generativity")),
        )

        rows.append(
            {
                "domain": selection["domain"],
                "paper_id": paper_id,
                "study": selection["study"],
                "bibkey": BIBKEY_BY_PAPER.get(paper_id, ""),
                "study_id": study_id,
                "system_id": system_id,
                "evaluation_id": evaluation_id,
                "outcome_id": outcome_id,
                "design": norm(src.get("design")),
                "intervention_contrast_type": norm(
                    src.get("intervention_contrast_type")
                ),
                "intervention_components": intervention,
                "comparator": comparator,
                "assessment_method": assessment,
                "timepoint": timepoint,
                "article_generativity_status": norm(
                    src.get("article_generativity_status")
                ),
                "article_strict_generativity": strict_generativity,
                "selected_outcome": norm(src.get("outcome_name_verbatim")),
                "selection_note": selection.get("selection_note", ""),
            }
        )

    return pd.DataFrame(rows)


def augment_primary_records(
    core,
    tables,
    metadata: pd.DataFrame,
) -> list[dict[str, Any]]:
    effects = core.build_study_effects(tables)

    lookup = {
        (r["paper_id"], r["outcome_id"], r["domain"]): r
        for r in metadata.to_dict("records")
    }

    for r in effects:
        key = (r["paper_id"], r["outcome_id"], r["domain"])
        m = lookup.get(key, {})
        for field in [
            "study_id",
            "system_id",
            "evaluation_id",
            "bibkey",
            "intervention_components",
            "comparator",
            "assessment_method",
            "timepoint",
            "article_strict_generativity",
        ]:
            r[field] = m.get(field, "")
    return effects


def load_final_rob_summary(
    rob_csv: Path,
    primary_records: list[dict[str, Any]],
) -> pd.DataFrame:
    """
    Read the final manually reviewed RoB table and retain only the studies that
    belong to the final primary meta-analysis.

    Important
    ---------
    The manually reviewed RoB CSV may contain legacy rows from an earlier
    primary evidence set (for example Lippitsch et al. 2024). Such rows are
    intentionally ignored rather than treated as mapping errors.

    Borg et al. (R000095) is NOT force-set to Moderate. Its human-adjudicated
    overall value must agree with the most serious ROBINS-I domain. Missing
    domain-level judgments require separate source-level confirmation.
    """
    rob = pd.read_csv(rob_csv)

    if "overall_judgement" not in rob.columns:
        raise RuntimeError(
            "RoB CSV requires an 'overall_judgement' column. "
            f"Available columns: {list(rob.columns)}"
        )

    # Exact final primary paper IDs from the current Figure 7 evidence set.
    expected_primary_ids = {
        norm(r.get("paper_id"))
        for r in primary_records
        if norm(r.get("paper_id"))
    }

    if len(expected_primary_ids) != EXPECTED_UNIQUE_PRIMARY_STUDIES:
        raise RuntimeError(
            "Expected "
            f"{EXPECTED_UNIQUE_PRIMARY_STUDIES} unique primary paper IDs before "
            f"RoB mapping, found {len(expected_primary_ids)}: "
            f"{sorted(expected_primary_ids)}"
        )

    rob = rob.copy()

    # ------------------------------------------------------------------
    # Resolve paper_id when the manually reviewed CSV contains only
    # study_display. Legacy/non-primary rows receive an empty mapping and
    # are then dropped deliberately.
    # ------------------------------------------------------------------
    if "paper_id" not in rob.columns:
        if "study_display" not in rob.columns:
            raise RuntimeError(
                "RoB CSV contains neither 'paper_id' nor 'study_display'. "
                f"Available columns: {list(rob.columns)}"
            )

        primary_name_map: dict[str, str] = {}
        for record in primary_records:
            key = study_author_year_key(record.get("study", ""))
            pid = norm(record.get("paper_id", ""))
            if not key or not pid:
                continue
            if key in primary_name_map and primary_name_map[key] != pid:
                raise RuntimeError(
                    "Ambiguous primary study-name mapping for "
                    f"{key}: {primary_name_map[key]} vs {pid}"
                )
            primary_name_map[key] = pid

        rob["_primary_name_key"] = rob["study_display"].map(
            study_author_year_key
        )
        rob["paper_id"] = (
            rob["_primary_name_key"]
            .map(primary_name_map)
            .fillna("")
            .astype(str)
            .str.strip()
        )

        ignored_display = sorted(
            set(
                rob.loc[
                    rob["paper_id"].eq(""),
                    "study_display",
                ]
                .dropna()
                .astype(str)
                .tolist()
            )
        )
        if ignored_display:
            print(
                "INFO: ignoring legacy/non-primary RoB rows: "
                + "; ".join(ignored_display)
            )

        rob.drop(columns=["_primary_name_key"], inplace=True)

    else:
        rob["paper_id"] = (
            rob["paper_id"].fillna("").astype(str).str.strip()
        )

    # ------------------------------------------------------------------
    # Always restrict to the final primary IDs, even when paper_id was
    # already present in the RoB CSV.
    # ------------------------------------------------------------------
    ignored_ids = sorted(
        set(rob.loc[rob["paper_id"].ne(""), "paper_id"])
        - expected_primary_ids
    )
    if ignored_ids:
        print(
            "INFO: ignoring RoB paper_id values outside the final primary set: "
            + ", ".join(ignored_ids)
        )

    rob = rob[rob["paper_id"].isin(expected_primary_ids)].copy()

    # ------------------------------------------------------------------
    # Collapse the long domain-level RoB file to one final overall
    # judgment per primary study.
    # ------------------------------------------------------------------
    rows = []
    for paper_id, g in rob.groupby("paper_id", dropna=False):
        values = [
            norm_token(x)
            for x in g["overall_judgement"].dropna().tolist()
            if norm(x)
        ]
        values = list(dict.fromkeys(values))
        if len(values) > 1:
            raise RuntimeError(
                f"Conflicting overall RoB judgments for {paper_id}: {values}. "
                "Resolve the human-adjudicated worksheet before analysis."
            )
        overall = values[0] if values else "unclear"

        paper_id = norm(paper_id)

        # The signed/manual worksheet is authoritative. Reject inconsistent
        # domain/overall values rather than fixing labels in code.
        tool_type = norm_token(g["tool"].iloc[0])
        domain_values = [norm_token(v) for v in g["domain_judgement"].tolist()]
        if tool_type in {"robins_i", "robins"}:
            ranks = {"low": 0, "moderate": 1, "serious": 2, "critical": 3}
            if any(v not in ranks for v in domain_values) or len(domain_values) != 7:
                raise RuntimeError(f"{paper_id}: invalid/incomplete ROBINS-I domain judgments")
            worst = max(domain_values, key=lambda v: ranks[v])
            if overall != worst:
                raise RuntimeError(
                    f"{paper_id}: ROBINS-I overall {overall}, worst domain {worst}; "
                    "correct the manually adjudicated CSV."
                )
        elif tool_type.startswith("rob2") or tool_type.startswith("rob_2"):
            if len(domain_values) != 5 or any(v not in {"low", "some_concerns", "high"} for v in domain_values):
                raise RuntimeError(f"{paper_id}: invalid/incomplete RoB 2 domains")
            if overall == "low" and any(v != "low" for v in domain_values):
                raise RuntimeError(f"{paper_id}: RoB 2 overall Low requires all domains Low")
            if "high" in domain_values and overall != "high":
                raise RuntimeError(f"{paper_id}: RoB 2 High domain requires High overall")
            if overall not in {"low", "some_concerns", "high"}:
                raise RuntimeError(f"{paper_id}: invalid RoB 2 overall {overall!r}")
        else:
            raise RuntimeError(f"{paper_id}: unrecognized RoB tool {tool_type!r}")

        provenance = first_nonempty(
            g["provenance"].iloc[0] if "provenance" in g.columns else ""
        )
        provenance_lower = provenance.lower()
        if "requires result-level manual reappraisal" in provenance_lower or "not re-adjudicated" in provenance_lower:
            adjudication_status = "NOT FINAL — source worksheet requires result-level reappraisal"
        elif "manual" in provenance_lower or "adjudicat" in provenance_lower:
            adjudication_status = "Check provenance; human review indicated"
        else:
            available = all(
                col in g.columns and g[col].fillna('').astype(str).str.strip().ne('').all()
                for col in ('domain_rationale','signalling_or_checklist_summary','source_locator')
            )
            adjudication_status = (
                'Outcome-specific rationale and source locations documented'
                if available else 'Source documentation incomplete'
            )

        rows.append(
            {
                "paper_id": paper_id,
                "study": first_nonempty(
                    g["study_display"].iloc[0]
                    if "study_display" in g.columns
                    else "",
                    paper_id,
                ),
                "tool": first_nonempty(
                    g["tool"].iloc[0] if "tool" in g.columns else ""
                ),
                "overall_risk_of_bias": overall,
                "manual_override_applied": (
                    "yes"
                    if paper_id in ROB_OVERALL_OVERRIDES
                    else "no"
                ),
                "adjudication_status": adjudication_status,
                "provenance": provenance,
            }
        )

    result = pd.DataFrame(rows)

    # Every final primary study must still be represented after legacy rows
    # have been filtered away.
    observed = set(result["paper_id"].astype(str))
    missing = sorted(expected_primary_ids - observed)
    if missing:
        raise RuntimeError(
            "Final RoB table is missing primary Figure 7 studies: "
            + ", ".join(missing)
        )

    if len(result) != EXPECTED_UNIQUE_PRIMARY_STUDIES:
        raise RuntimeError(
            "Expected "
            f"{EXPECTED_UNIQUE_PRIMARY_STUDIES} final primary RoB study records, "
            f"found {len(result)}."
        )

    return result


def verify_article_corpus_manifest(path: Path) -> pd.DataFrame:
    """Verify exact 157 -> 147 article filter from the 10 specified paper IDs."""
    rows=[]
    with path.open(encoding='utf-8') as f:
        for number,line in enumerate(f,1):
            if not line.strip():
                continue
            payload=json.loads(line)['payload']
            paper_id=str(payload['paper_id'])
            a=payload.get('article',{})
            rows.append({'paper_id':paper_id,'title':str(a.get('title','')),
                         'doi':str(a.get('doi','')),
                         'excluded_by_ten_article_rule':paper_id in SCOPE_EXCLUDED_PAPER_IDS})
    article_df=pd.DataFrame(rows)
    if len(article_df)!=SCOPE_ORIGINAL_ARTICLE_N or article_df['paper_id'].nunique()!=SCOPE_ORIGINAL_ARTICLE_N:
        raise RuntimeError('Original article manifest must contain 157 unique paper IDs')
    if set(article_df.loc[article_df['excluded_by_ten_article_rule'],'paper_id'])!=SCOPE_EXCLUDED_PAPER_IDS:
        raise RuntimeError('Ten-paper exclusion IDs not all present in manifest')
    if (~article_df['excluded_by_ten_article_rule']).sum()!=SCOPE_RETAINED_ARTICLE_N:
        raise RuntimeError('Scoped retained article count should equal 147')
    return article_df


def scope_and_generation_audit(primary, metadata, legacy, maximum_module):
    """Validate 10-paper scope exclusion and source-grounded strict mechanism classification."""
    bad_primary = sorted({r['paper_id'] for r in primary} & SCOPE_EXCLUDED_PAPER_IDS)
    if bad_primary:
        raise RuntimeError(f'Primary input contains excluded papers: {bad_primary}')
    scope_rows = []
    kept_legacy = []
    for rec in legacy:
        r = dict(rec)
        canon = maximum_module.canonical_study_name(r['study'])
        pid = str(r.get('paper_id') or '').strip()
        if not pid:
            pid = LEGACY_EXCLUSION_STUDY_CROSSWALK.get(canon, '')
        if pid:
            r['paper_id'] = pid
        omit = pid in SCOPE_EXCLUDED_PAPER_IDS
        scope_rows.append({
            'study':r['study'], 'domain':r['domain'],
            'resolved_paper_id':pid or 'not mapped by unique author/year',
            'excluded_by_ten_article_rule':omit,
            'identity_basis':('unique_first_author_year_in_157_manifest' if canon in LEGACY_EXCLUSION_STUDY_CROSSWALK
                 else 'explicit_paper_id' if pid else 'legacy_study_label_only'),
            'action':'exclude' if omit else 'retain',
        })
        if not omit:
            kept_legacy.append(r)
    study_ids = {r['paper_id'] for r in primary}
    if study_ids != set(PRIMARY_GENERATION_EVIDENCE):
        raise RuntimeError('Strict-generativity ledger missing primary studies: '
                            +str(sorted(study_ids-set(PRIMARY_GENERATION_EVIDENCE))))
    ledger = pd.DataFrame([
        {'paper_id':pid, 'status':status, 'evidence_reason':reason,
         'doi':doi, 'scope_eligible_after_ten_exclusions':pid not in SCOPE_EXCLUDED_PAPER_IDS,
         'strict_verified_patient_generation':status=='verified'}
        for pid,(status,reason,doi) in sorted(PRIMARY_GENERATION_EVIDENCE.items())
    ])
    return kept_legacy, pd.DataFrame(scope_rows), ledger


def plot_maximum_inclusive_unpooled_inventory(records, output_dir):
    """Figure S2: show expanded EVIDENCE COVERAGE, not incompatible effect sizes.

    Existing basename is preserved for all manuscript LaTeX references. The
    archived machine-readable effect inventory retains its source values for
    provenance, but no legacy effect estimate is plotted or pooled.
    """
    primary_counts = []
    additional_counts = []
    for domain in DOMAIN_ORDER:
        domain_records = [r for r in records if r.get('domain') == domain]
        n_primary = sum(
            r.get('primary_member') == 'yes'
            or r.get('source_set') in {'audited_primary','revised_primary'}
            for r in domain_records
        )
        primary_counts.append(n_primary)
        additional_counts.append(len(domain_records) - n_primary)
    yy = np.arange(len(DOMAIN_ORDER))[::-1]
    fig,ax=plt.subplots(figsize=(10.7,5.7))
    ax.barh(yy, primary_counts, color='#274d6d', height=.54,
            label='Harmonized controlled primary effects (n=16)')
    ax.barh(yy, additional_counts, left=primary_counts,
            color='#aeb3b6', height=.54, label='Additional evidence records (n=14)')
    for y,a,b in zip(yy,primary_counts,additional_counts):
        ax.text(a+b+.10,y,f'{a+b} total',va='center',fontsize=10)
    ax.set_yticks(yy)
    ax.set_yticklabels([DOMAIN_SHORT[d] for d in DOMAIN_ORDER],fontsize=10.2)
    ax.set_xlim(0,max(a+b for a,b in zip(primary_counts,additional_counts))+1.7)
    ax.set_xticks(range(0,max(a+b for a,b in zip(primary_counts,additional_counts))+2,2))
    ax.set_xlabel('Study–domain records in expanded evidence inventory',fontsize=11)
    ax.set_title('Maximum-inclusive evidence coverage (after ten article exclusions)', fontsize=12.5)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.25),ncol=1,frameon=False,fontsize=9.2)
    ax.grid(axis='x',linestyle=':',alpha=.24)
    ax.set_axisbelow(True)
    fig.subplots_adjust(left=.34,right=.96,top=.87,bottom=.25)
    for ext in ('pdf','png'):
        fig.savefig(output_dir / f'figS_maximum_inclusive_analysis_v4_2.{ext}',
                    dpi=350 if ext=='png' else None,bbox_inches='tight')
    plt.close(fig)


def strict_generativity_is_verified(value: Any) -> bool:
    x = norm_token(value)
    if x in {"yes", "true", "1", "include", "verified", "verified_only"}:
        return True
    if "unverified" in x or "unclear" in x or "not_verified" in x:
        return False
    if "verified" in x and "not" not in x:
        return True
    return False


# =============================================================================
# 6. Sensitivity analyses
# =============================================================================

def leave_one_out(primary: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []

    for domain in DOMAIN_ORDER:
        sub = [r for r in primary if r["domain"] == domain]

        for omitted in sub:
            kept = [
                r for r in sub
                if not (
                    r["paper_id"] == omitted["paper_id"]
                    and r["outcome_id"] == omitted["outcome_id"]
                )
            ]
            pooled = pool_reml_mhk(kept)

            rows.append(
                {
                    "domain": domain,
                    "omitted_paper_id": omitted["paper_id"],
                    "omitted_study": omitted["study"],
                    "k": pooled["k"],
                    "pooled_hedges_g": pooled["estimate"],
                    "ci_lower": pooled["lower"],
                    "ci_upper": pooled["upper"],
                    "tau_squared": pooled["tau_squared"],
                    "i_squared_percent": pooled["i_squared"],
                    "prediction_interval_lower": pooled[
                        "prediction_interval_lower"
                    ],
                    "prediction_interval_upper": pooled[
                        "prediction_interval_upper"
                    ],
                }
            )

    return pd.DataFrame(rows)


def leave_one_out_summary(
    loo: pd.DataFrame,
    primary_pooled: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    rows = []

    for domain in DOMAIN_ORDER:
        x = loo[loo["domain"].eq(domain)].copy()
        p = primary_pooled[domain]

        min_row = x.loc[x["pooled_hedges_g"].idxmin()]
        max_row = x.loc[x["pooled_hedges_g"].idxmax()]

        rows.append(
            {
                "domain": domain,
                "primary_k": p["k"],
                "primary_hedges_g": p["estimate"],
                "primary_ci_lower": p["lower"],
                "primary_ci_upper": p["upper"],
                "loo_min_hedges_g": min_row["pooled_hedges_g"],
                "loo_min_omitted_study": min_row["omitted_study"],
                "loo_max_hedges_g": max_row["pooled_hedges_g"],
                "loo_max_omitted_study": max_row["omitted_study"],
                "loo_all_estimates_positive": bool(
                    (x["pooled_hedges_g"] > 0).all()
                ),
                "loo_cis_excluding_zero_n": int(
                    (
                        (x["ci_lower"] > 0)
                        | (x["ci_upper"] < 0)
                    ).sum()
                ),
                "loo_total_runs": len(x),
            }
        )

    return pd.DataFrame(rows)



def maximum_inclusive_inventory(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Unpooled, study-level inventory for the retained maximum-inclusive set."""
    fields = [
        "domain", "study", "paper_id", "outcome_id", "effect", "lower", "upper",
        "variance", "design", "design_group", "source_set", "primary_member",
        "metric_compatibility", "analysis_note", "timepoint", "model",
        "source_outcome_record", "n_basis", "source_location", "analysis_warning",
    ]
    return pd.DataFrame(records).reindex(columns=fields)


def maximum_inclusive_domain_counts(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for domain in DOMAIN_ORDER:
        sub = [r for r in records if r.get("domain") == domain]
        primary_n = sum(
            1 for r in sub
            if r.get("primary_member") == "yes"
            or r.get("source_set") in {"audited_primary", "revised_primary"}
        )
        additional_n = len(sub) - primary_n
        rows.append({
            "domain": domain,
            "maximum_inclusive_k": len(sub),
            "harmonized_primary_k": primary_n,
            "additional_legacy_k": additional_n,
            "pooling_status": "Not pooled: additional legacy metrics are not verified as commensurate",
        })
    return pd.DataFrame(rows)


def analysis_rows(
    name: str,
    records: list[dict[str, Any]],
    exact_rule: str,
) -> list[dict[str, Any]]:
    pooled = pool_by_domain(records)
    rows = []

    for domain in DOMAIN_ORDER:
        result = pooled.get(domain)
        if result is None:
            rows.append(
                {
                    "domain": domain,
                    "analysis": name,
                    "inclusion_rule": exact_rule,
                    "k": sum(r["domain"] == domain for r in records),
                    "pooled_hedges_g": np.nan,
                    "ci_lower": np.nan,
                    "ci_upper": np.nan,
                    "tau_squared": np.nan,
                    "i_squared_percent": np.nan,
                    "prediction_interval_lower": np.nan,
                    "prediction_interval_upper": np.nan,
                    "analysis_status": (
                        "Not estimable: no studies currently meet the human-reviewed "
                        "verified-generativity criterion"
                        if name == "Verified-generativity only" and sum(r["domain"] == domain for r in records) == 0
                        else "Not estimable: fewer than two eligible effects"
                    ),
                }
            )
        else:
            rows.append(
                {
                    "domain": domain,
                    "analysis": name,
                    "inclusion_rule": exact_rule,
                    "k": result["k"],
                    "pooled_hedges_g": result["estimate"],
                    "ci_lower": result["lower"],
                    "ci_upper": result["upper"],
                    "tau_squared": result["tau_squared"],
                    "i_squared_percent": result["i_squared"],
                    "prediction_interval_lower": result[
                        "prediction_interval_lower"
                    ],
                    "prediction_interval_upper": result[
                        "prediction_interval_upper"
                    ],
                    "analysis_status": "Pooled",
                }
            )
    return rows


# =============================================================================
# 7. Certainty and reviewer mapping
# =============================================================================

def certainty_rows(primary_pooled, rob_sensitivity_pooled, primary_records, rob_summary):
    """Export GRADE adjudication worksheet, NEVER auto-assign final certainty.

    Numerical results are deterministically calculated; RoB, inconsistency,
    indirectness, imprecision and publication bias each require human judgment.
    Avoid I2-only or CI-crosses-zero-only downgrade heuristics.
    """
    rows=[]
    for domain in DOMAIN_ORDER:
        p=primary_pooled[domain]
        rows.append({
            "domain": domain,"k":p["k"],
            "effect_95ci":fmt_ci(p["estimate"],p["lower"],p["upper"]),
            "prediction_interval":f"{fmt_num(p['prediction_interval_lower'])} to {fmt_num(p['prediction_interval_upper'])}",
            "risk_of_bias":"Pending human adjudication",
            "inconsistency":"Pending human adjudication",
            "indirectness":"Pending human adjudication",
            "imprecision":"Pending human adjudication",
            "publication_bias":"Pending human adjudication (k<10; formal tests not informative)",
            "suggested_certainty":"Pending manual confirmation",
            "manual_confirmation_required":"yes",
            "certainty_note":"GRADE must be adjudicated using the corrected statistics and result-level RoB. No automatic downgrading.",
        })
    return pd.DataFrame(rows)


def apply_human_grade(worksheet: pd.DataFrame, grade_csv: Path | None) -> pd.DataFrame:
    if grade_csv is None:
        return worksheet
    user=pd.read_csv(grade_csv, keep_default_na=False)
    need={"domain","risk_of_bias","inconsistency","indirectness","imprecision","publication_bias","suggested_certainty"}
    if not need.issubset(user.columns):
        raise ValueError(f"GRADE CSV missing required fields: {need-set(user.columns)}")
    if set(user['domain'])!=set(DOMAIN_ORDER) or len(user)!=4:
        raise ValueError('GRADE worksheet must include precisely the four primary domains')
    if (user['suggested_certainty'].astype(str).str.contains('pending',case=False)).any():
        raise ValueError('GRADE CSV has unconfirmed domains; do not publish as final')
    out=worksheet.copy()
    for field in need-{'domain'}:
        lookup=dict(zip(user['domain'], user[field]))
        out[field]=out['domain'].map(lookup)
    out['manual_confirmation_required']='Author review recommended before submission'
    out['certainty_note']='Explicit evidence-based domain appraisal; judgments are interpretive rather than computed from I-squared or p-values alone.'
    return out


def reviewer_mapping_table() -> pd.DataFrame:
    rows = [
        {
            "reviewer_request": "Comparative-only controlled synthesis",
            "status_in_revision": "Primary analysis by definition",
            "implementation": (
                "Primary analysis includes randomized or concurrent nonrandomized "
                "comparators only."
            ),
        },
        {
            "reviewer_request": "Objective/directly assessed outcomes only",
            "status_in_revision": "Primary analysis by definition",
            "implementation": (
                "Self-efficacy, perceived competence, attitudes, and uncontrolled "
                "learner self-report are excluded from the primary synthesis."
            ),
        },
        {
            "reviewer_request": "Exclude historical controls",
            "status_in_revision": "Primary analysis by definition",
            "implementation": (
                "Historical controls are excluded from primary pooling and appear "
                "only in the maximum-inclusive sensitivity analysis."
            ),
        },
        {
            "reviewer_request": "Exclude approximate effect reconstructions",
            "status_in_revision": "Primary analysis by definition",
            "implementation": (
                "Primary effects require directly reproducible arm-level post-intervention "
                "means and SDs; change-score-standardized effects are not mixed into "
                "the primary synthesis."
            ),
        },
        {
            "reviewer_request": "Direct-derivation-only sensitivity",
            "status_in_revision": "Primary analysis by definition",
            "implementation": (
                "Every primary effect is directly calculated from reproducible "
                "arm-level post-intervention means, SDs, analyzed sample sizes, a "
                "pooled post-intervention SD, and a documented Hedges correction "
                "and sampling variance."
            ),
        },
        {
            "reviewer_request": "Randomized-only sensitivity",
            "status_in_revision": "New quantitative sensitivity",
            "implementation": (
                "All nonrandomized primary effects are removed; Borg et al. is "
                "therefore omitted from the three domains it contributes to."
            ),
        },
        {
            "reviewer_request": "Risk-of-bias sensitivity",
            "status_in_revision": "New quantitative sensitivity",
            "implementation": (
                "Tool-specific higher-risk exclusion: RoB 2 High, or ROBINS-I "
                "Moderate, Serious, Critical. RoB 2 Some concerns remain included."
            ),
        },
        {
            "reviewer_request": "Verified-generativity-only sensitivity",
            "status_in_revision": "New audit/sensitivity when metadata available",
            "implementation": (
                "Primary effects are retained only when the final human-reviewed "
                "strict-generativity field verifies dynamic generative response production."
            ),
        },
        {
            "reviewer_request": "Leave-one-out sensitivity",
            "status_in_revision": "New quantitative sensitivity",
            "implementation": (
                "Each primary study-domain effect is omitted once and the domain "
                "model is refitted."
            ),
        },
        {
            "reviewer_request": "Broader evidence sensitivity",
            "status_in_revision": "Maximum-inclusive evidence retained; unpooled",
            "implementation": (
                "Original broad study-domain evidence is unioned with corrected "
                "primary effects without double counting. The expanded evidence set "
                "is retained and reported by study/domain, but additional legacy "
                "effects are not pooled with post-intervention SMDs because their "
                "standardizers and effect constructions are not uniformly verified."
            ),
        },
        {
            "reviewer_request": "Prediction intervals / heterogeneity",
            "status_in_revision": "New quantitative reporting",
            "implementation": (
                "Each primary domain reports tau-squared, I-squared, Q, Q p-value, "
                "and a 95% random-effects prediction interval."
            ),
        },
        {
            "reviewer_request": "Small-study effects",
            "status_in_revision": "Explicit limitation",
            "implementation": (
                "Formal asymmetry testing is not performed because each primary "
                "domain contains fewer than 10 studies; selective outcome availability "
                "is discussed explicitly."
            ),
        },
    ]
    return pd.DataFrame(rows)


# =============================================================================
# 8. Tables
# =============================================================================

def write_longtable(
    path: Path,
    *,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    note: str | None = None,
) -> None:
    if len(headers) != len(widths):
        raise ValueError("headers/widths mismatch")

    # Column widths are specified as proportions of \textwidth. Leave a small
    # margin for LaTeX's inter-column padding so longtables do not run beyond
    # the printable width (especially the six- and seven-column tables).
    width_total = float(sum(widths))
    width_scale = min(1.0, 0.90 / width_total) if width_total > 0 else 1.0
    cols = "\n".join(
        f"P{{{(w * width_scale):.3f}\\textwidth}}" for w in widths
    )

    header_tex = "\n&\n".join(
        rf"\textbf{{{latex_escape(h)}}}" for h in headers
    )

    body_lines = []
    for row in rows:
        cells = []
        for cell in row:
            cells.append(cell)
        body_lines.append("\n&\n".join(cells) + r" \\")
        body_lines.append(r"\hline")

    note_tex = ""
    if note:
        note_tex = (
            r"\begin{minipage}{\textwidth}" "\n"
            r"\footnotesize\sloppy\textit{Note:} " + note + "\n"
            r"\end{minipage}" "\n"
        )

    text = rf"""
\small
\begin{{longtable}}{{
{cols}
}}

\caption{{{caption}}}
\label{{{label}}}\\

\hline
\journalhead
{header_tex}
\\
\hline
\endfirsthead

\multicolumn{{{len(headers)}}}{{l}}{{\textit{{Table \thetable\ continued from the previous page.}}}}\\[2pt]
\hline
\journalhead
{header_tex}
\\
\hline
\endhead

\hline
\multicolumn{{{len(headers)}}}{{r}}{{\textit{{Continued on the next page.}}}}\\
\endfoot

\hline
\endlastfoot

{chr(10).join(body_lines)}

\end{{longtable}}
\normalsize

{note_tex}
""".lstrip()

    path.write_text(text, encoding="utf-8")


def write_maximum_inclusive_table(
    table_dir: Path,
    maximum_inventory: pd.DataFrame,
) -> None:
    """Descriptive record inventory only; no noncommensurate effect estimates."""
    rows=[]
    for _,r in maximum_inventory.iterrows():
        primary_flag=(norm(r.get('primary_member')).lower()=='yes'
                      or norm(r.get('source_set')) in {'audited_primary','revised_primary'})
        provenance = ('Harmonized primary comparison' if primary_flag
                      else 'Additional heterogeneous evidence')
        rows.append([
            latex_escape(DOMAIN_SHORT.get(r['domain'], r['domain'])),
            latex_escape(r['study']),
            latex_escape(r['design']),
            latex_escape(provenance),
        ])
    write_longtable(
        table_dir / 'table_maximum_inclusive_effect_inventory_v4_3.tex',
        caption='Maximum-inclusive study-domain evidence inventory.',
        label='tab:maximum_inclusive_effect_inventory',
        headers=['Outcome domain','Study','Design','Evidence category'],
        rows=rows,
        widths=[.25,.21,.27,.24],
        note=('Counts and study designs describe the breadth of the evidence base. '
              'The original effect-size audit is preserved separately in the machine-readable CSV. '
              'No summary estimate or numerical comparison is reported across heterogeneous designs and standardizers.'),
    )


def write_table_files(
    table_dir: Path,
    heterogeneity: pd.DataFrame,
    sensitivity: pd.DataFrame,
    loo_summary: pd.DataFrame,
    characteristics: pd.DataFrame,
    domain_ops: pd.DataFrame,
    reviewer_map: pd.DataFrame,
    small_study: pd.DataFrame,
    certainty: pd.DataFrame,
) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)

    # Primary heterogeneity + prediction intervals.
    rows = []
    for _, r in heterogeneity.iterrows():
        rows.append(
            [
                latex_escape(DOMAIN_SHORT[r["domain"]]),
                str(int(r["k"])),
                rf"\({fmt_ci(r['pooled_hedges_g'], r['ci_lower'], r['ci_upper'])}\)",
                fmt_num(r["tau_squared"], 3),
                fmt_num(r["i_squared_percent"], 1) + r"\%",
                rf"\({fmt_num(r['prediction_interval_lower'])} "
                rf"\text{{ to }} {fmt_num(r['prediction_interval_upper'])}\)",
            ]
        )

    write_longtable(
        table_dir / "table_primary_heterogeneity_prediction_v4_3.tex",
        caption=(
            "Primary meta-analysis heterogeneity and prediction intervals."
        ),
        label="tab:primary_heterogeneity_prediction",
        headers=[
            "Outcome domain",
            "k",
            "Hedges' g [95% CI]",
            "Tau-squared",
            "I-squared",
            "95% prediction interval",
        ],
        rows=rows,
        widths=[0.27, 0.06, 0.21, 0.10, 0.10, 0.20],
        note=(
            "All primary models use REML random effects with modified "
            "Hartung--Knapp confidence intervals. Prediction intervals use a "
            "$t_{k-2}$ critical value and therefore become especially wide in "
            "very small meta-analyses."
        ),
    )

    # Sensitivity summary: ONLY defensibly pooled, finite numerical estimates.
    rows = []
    for domain in DOMAIN_ORDER:
        sub = sensitivity[sensitivity['domain'].eq(domain)]
        for _, r in sub.iterrows():
            if r['analysis'] == 'Maximum inclusive analysis':
                continue
            values = [r.get(k) for k in ('pooled_hedges_g','ci_lower','ci_upper')]
            if not all(pd.notna(v) and math.isfinite(float(v)) for v in values):
                continue
            rows.append([
                latex_escape(DOMAIN_SHORT[domain]),
                latex_escape(r['analysis']),
                str(int(r['k'])),
                rf"\({fmt_ci(r['pooled_hedges_g'], r['ci_lower'], r['ci_upper'])}\)",
                fmt_num(r['i_squared_percent'], 1) + r"\%",
                rf"\({fmt_num(r['prediction_interval_lower'])} \text{{ to }} {fmt_num(r['prediction_interval_upper'])}\)",
            ])
    write_longtable(
        table_dir / 'table_sensitivity_summary_v4_3.tex',
        caption='Pooled primary and sensitivity analyses by outcome domain.',
        label='tab:meta_sensitivity_summary',
        headers=['Outcome domain','Analysis','k',"Hedges' g [95% CI]",'I-squared',
                 '95% prediction interval'],
        rows=rows,
        widths=[.24,.24,.06,.20,.08,.18],
        note=('Only estimates based on harmonized post-intervention standardized mean '
              'differences are shown. Random-effects models use REML and modified '
              'Hartung--Knapp confidence intervals. The separately reported '
              'maximum-inclusive inventory describes evidence coverage; it does not '
              'contribute an effect estimate to this table.'),
    )

    # Leave-one-out.
    rows = []
    for _, r in loo_summary.iterrows():
        rows.append(
            [
                latex_escape(DOMAIN_SHORT[r["domain"]]),
                rf"\({fmt_ci(r['primary_hedges_g'], r['primary_ci_lower'], r['primary_ci_upper'])}\)",
                (
                    rf"\({fmt_num(r['loo_min_hedges_g'])}\) "
                    rf"(omit {latex_escape(r['loo_min_omitted_study'])})"
                ),
                (
                    rf"\({fmt_num(r['loo_max_hedges_g'])}\) "
                    rf"(omit {latex_escape(r['loo_max_omitted_study'])})"
                ),
                (
                    f"{int(r['loo_cis_excluding_zero_n'])}/"
                    f"{int(r['loo_total_runs'])}"
                ),
            ]
        )

    write_longtable(
        table_dir / "table_leave_one_out_summary_v4_3.tex",
        caption="Leave-one-out robustness of the primary meta-analysis.",
        label="tab:leave_one_out_summary",
        headers=[
            "Outcome domain",
            "Primary estimate",
            "Lowest leave-one-out estimate",
            "Highest leave-one-out estimate",
            "LOO CIs excluding zero",
        ],
        rows=rows,
        widths=[0.24, 0.18, 0.23, 0.23, 0.10],
        note=(
            "Each study-domain effect was omitted once and the domain model was "
            "refitted using the same REML plus modified Hartung--Knapp method."
        ),
    )

    # Primary design characteristics.
    rows = []
    for _, r in characteristics.iterrows():
        ref = (
            rf"\citep{{{r['bibkey']}}}"
            if norm(r["bibkey"])
            else ""
        )
        rows.append(
            [
                latex_escape(DOMAIN_SHORT[r["domain"]]),
                latex_escape(r["study"]) + (" " + ref if ref else ""),
                latex_escape(r["design"]),
                latex_escape(
                    first_nonempty(
                        r["intervention_contrast_type"],
                        r["intervention_components"],
                    )
                ),
                latex_escape(r["comparator"]),
                latex_escape(r["assessment_method"]),
                latex_escape(r["timepoint"]),
            ]
        )

    write_longtable(
        table_dir / "table_primary_design_characteristics_v4_3.tex",
        caption=(
            "Design, intervention, comparator, assessment, and time-point "
            "characteristics of effects contributing to the primary synthesis."
        ),
        label="tab:primary_design_characteristics",
        headers=[
            "Domain",
            "Study",
            "Design",
            "Intervention / contrast",
            "Comparator",
            "Assessment",
            "Time point",
        ],
        rows=rows,
        widths=[0.14, 0.14, 0.12, 0.16, 0.15, 0.18, 0.09],
        note=(
            "The table is descriptive. Formal subgroup meta-analysis or "
            "meta-regression was not performed because each domain contained only "
            "four primary studies, providing insufficient degrees of "
            "freedom for stable effect-modifier estimation."
        ),
    )

    # Domain operationalization.
    rows = []
    for _, r in domain_ops.iterrows():
        rows.append(
            [
                latex_escape(r["domain"]),
                latex_escape(r["operational_definition"]),
                latex_escape(r["included_constructs"]),
                latex_escape(r["excluded_constructs"]),
            ]
        )

    write_longtable(
        table_dir / "table_domain_operationalization_v4_3.tex",
        caption="Operational definitions of the four primary meta-analysis domains.",
        label="tab:domain_operationalization",
        headers=[
            "Domain",
            "Operational definition",
            "Included constructs",
            "Excluded constructs",
        ],
        rows=rows,
        widths=[0.19, 0.27, 0.27, 0.25],
        note=(
            "The four domains are competency families used for evidence synthesis; "
            "they do not imply that all instruments within a family measure an "
            "identical latent construct."
        ),
    )

    # Reviewer mapping.
    rows = [
        [
            latex_escape(r["reviewer_request"]),
            latex_escape(r["status_in_revision"]),
            latex_escape(r["implementation"]),
        ]
        for _, r in reviewer_map.iterrows()
    ]
    write_longtable(
        table_dir / "table_reviewer_requested_sensitivity_mapping_v4_3.tex",
        caption=(
            "Mapping of reviewer-requested quantitative robustness analyses "
            "to the revised analysis."
        ),
        label="tab:reviewer_sensitivity_mapping",
        headers=[
            "Reviewer-requested analysis",
            "Revision status",
            "Implementation",
        ],
        rows=rows,
        widths=[0.25, 0.20, 0.53],
    )

    # Small study.
    rows = [
        [
            latex_escape(DOMAIN_SHORT[r["domain"]]),
            str(int(r["k"])),
            latex_escape(r["formal_small_study_test"]),
            latex_escape(r["reason"]),
            latex_escape(r["interpretive_limitation"]),
        ]
        for _, r in small_study.iterrows()
    ]
    write_longtable(
        table_dir / "table_small_study_effects_v4_3.tex",
        caption="Assessment of small-study effects and selective outcome availability.",
        label="tab:small_study_effects",
        headers=[
            "Outcome domain",
            "k",
            "Formal asymmetry test",
            "Reason",
            "Interpretive limitation",
        ],
        rows=rows,
        widths=[0.22, 0.05, 0.15, 0.25, 0.31],
    )

    # Certainty.
    rows = []
    for _, r in certainty.iterrows():
        rows.append(
            [
                latex_escape(DOMAIN_SHORT[r["domain"]]),
                str(int(r["k"])),
                rf"\({latex_escape(r['effect_95ci'])}\)",
                latex_escape(r["risk_of_bias"]),
                latex_escape(r["inconsistency"]),
                latex_escape(r["indirectness"]),
                latex_escape(r["imprecision"]),
                latex_escape(r["suggested_certainty"]),
            ]
        )

    write_longtable(
        table_dir / "table_certainty_of_evidence_v4_3.tex",
        caption=(
            "GRADE-informed certainty assessment for the four primary "
            "quantitative domains."
        ),
        label="tab:certainty_of_evidence",
        headers=[
            "Outcome domain",
            "k",
            "Effect [95% CI]",
            "Risk of bias",
            "Inconsistency",
            "Indirectness",
            "Imprecision",
            "Certainty",
        ],
        rows=rows,
        widths=[0.19, 0.04, 0.17, 0.11, 0.11, 0.11, 0.11, 0.12],
        note=(
            "Numerical estimates are recalculated, but domain GRADE judgments require "
            "source-grounded assessment of the five GRADE domains. The accompanying "
            "GRADE domain rationale file documents the interpretive judgments; "
            "the absence of formal asymmetry tests for k<10 does not establish "
            "absence of publication bias."
        ),
    )


# =============================================================================
# 9. Figures
# =============================================================================

def plot_prediction_intervals(
    heterogeneity: pd.DataFrame,
    pdf_path: Path,
    png_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    y = np.arange(len(DOMAIN_ORDER), 0, -1)

    for yi, domain in zip(y, DOMAIN_ORDER):
        r = heterogeneity[heterogeneity["domain"].eq(domain)].iloc[0]
        est = float(r["pooled_hedges_g"])
        lo = float(r["ci_lower"])
        hi = float(r["ci_upper"])
        pi_lo = float(r["prediction_interval_lower"])
        pi_hi = float(r["prediction_interval_upper"])

        ax.plot([pi_lo, pi_hi], [yi, yi], linewidth=1.0)
        ax.plot([lo, hi], [yi, yi], linewidth=3.0)
        ax.plot(est, yi, marker="D", linestyle="none")

    ax.axvline(0, linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels([DOMAIN_SHORT[d] for d in DOMAIN_ORDER])
    ax.set_xlabel("Hedges g")
    ax.set_title("Primary pooled estimates and 95% prediction intervals")
    ax.grid(axis="x", linestyle=":")
    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=350, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity(sensitivity: pd.DataFrame, pdf_path: Path, png_path: Path) -> None:
    """Forest display of estimable, harmonized meta-analyses only.

    Preserves the historical Figure S5 filename. Maximum-inclusive evidence
    is handled by a separate descriptive figure and does not generate a blank
    estimate, spurious confidence interval, annotation, or empty row here.
    """
    analyses=[
        'Primary analysis',
        'Randomized-only',
        'Tool-specific higher-risk exclusion',
        'Verified-generativity only',
        'Exclude Ji (outcome-specific n unverified)',
    ]
    markers={
        'Primary analysis':'D',
        'Randomized-only':'s',
        'Tool-specific higher-risk exclusion':'o',
        'Verified-generativity only':'^',
        'Exclude Ji (outcome-specific n unverified)':'P',
    }
    display=[]
    for i,domain in enumerate(DOMAIN_ORDER):
        if i: display.append({'type':'spacer'})
        display.append({'type':'header','domain':domain})
        for name in analyses:
            found=sensitivity[(sensitivity['domain']==domain) &
                              (sensitivity['analysis']==name)]
            if len(found)!=1: continue
            r=found.iloc[0]
            vals=[r.get('pooled_hedges_g'),r.get('ci_lower'),r.get('ci_upper')]
            if not all(pd.notna(v) and math.isfinite(float(v)) for v in vals):
                continue
            display.append({'type':'effect','name':name,'result':r})
    fig,ax=plt.subplots(figsize=(12.1,max(9.3,len(display)*.41+1.5)))
    yy=np.arange(len(display),0,-1,dtype=float)
    yt=[];yl=[];lo_all=[];hi_all=[]
    for y,item in zip(yy,display):
        if item['type']=='header':
            ax.text(-.015,y,DOMAIN_SHORT[item['domain']].upper(),
                    transform=ax.get_yaxis_transform(),ha='right',va='center',
                    fontsize=11.5,fontweight='bold',clip_on=False)
            ax.axhline(y-.48,color='#999',lw=.8,alpha=.48,zorder=0)
        elif item['type']=='effect':
            r=item['result']; e=float(r['pooled_hedges_g']); lo=float(r['ci_lower']); hi=float(r['ci_upper'])
            ax.errorbar(e,y,xerr=[[e-lo],[hi-e]],fmt=markers[item['name']],
                        markersize=6.2,capsize=3.1,elinewidth=1.2,
                        linestyle='none',zorder=3)
            yt.append(y);yl.append('    '+item['name']);lo_all.append(lo);hi_all.append(hi)
    ax.axvline(0,color='#666',linestyle='--',linewidth=1,zorder=0)
    ax.set_yticks(yt);ax.set_yticklabels(yl,fontsize=9.9)
    ax.set_ylim(.45,len(display)+.75)
    if lo_all:
        left=min(-.15,min(lo_all));right=max(.15,max(hi_all));margin=max(.2,.03*(right-left))
        ax.set_xlim(left-margin,right+margin)
    ax.set_xlabel("Hedges' g [95% CI]",fontsize=11)
    ax.set_title('Primary and sensitivity meta-analyses',fontsize=12.5,pad=10)
    ax.grid(axis='x',linestyle=':',alpha=.45)
    fig.subplots_adjust(left=.40,right=.97,top=.94,bottom=.06)
    fig.savefig(pdf_path,bbox_inches='tight')
    fig.savefig(png_path,dpi=350,bbox_inches='tight')
    plt.close(fig)


def plot_leave_one_out(
    loo: pd.DataFrame,
    primary_pooled: dict[str, dict[str, Any]],
    pdf_path: Path,
    png_path: Path,
) -> None:
    """
    Plot leave-one-out analyses using the same visual hierarchy as the primary
    sensitivity figure.

    Layout
    ------
    Each competency domain receives a dedicated bold header row with extra
    vertical spacing. The primary estimate and each leave-one-out estimate are
    shown as indented rows beneath that header. Primary estimates use diamonds;
    leave-one-out estimates use circles.
    """

    # ------------------------------------------------------------------
    # Build display rows with the same domain-header structure used by
    # plot_sensitivity().
    # ------------------------------------------------------------------
    display_rows: list[dict[str, Any]] = []

    for domain_index, domain in enumerate(DOMAIN_ORDER):
        if domain_index > 0:
            display_rows.append(
                {
                    "row_type": "spacer",
                    "domain": domain,
                }
            )

        display_rows.append(
            {
                "row_type": "domain_header",
                "domain": domain,
            }
        )

        p = primary_pooled[domain]
        display_rows.append(
            {
                "row_type": "analysis",
                "domain": domain,
                "label": "Primary",
                "estimate": p["estimate"],
                "lower": p["lower"],
                "upper": p["upper"],
                "primary": True,
            }
        )

        domain_loo = loo[loo["domain"].eq(domain)].copy()

        # Keep the underlying leave-one-out row order generated by the analysis
        # so the display remains reproducible and aligned with the CSV.
        for _, r in domain_loo.iterrows():
            display_rows.append(
                {
                    "row_type": "analysis",
                    "domain": domain,
                    "label": f"Omit {r['omitted_study']}",
                    "estimate": r["pooled_hedges_g"],
                    "lower": r["ci_lower"],
                    "upper": r["ci_upper"],
                    "primary": False,
                }
            )

    # Match the primary/RCT sensitivity figure spacing exactly.
    fig_height = max(
        9.5,
        len(display_rows) * 0.48 + 1.8,
    )

    fig, ax = plt.subplots(
        figsize=(11.4, fig_height),
    )

    y_positions = np.arange(
        len(display_rows),
        0,
        -1,
        dtype=float,
    )

    analysis_ticks = []
    analysis_ticklabels = []
    domain_header_positions = []

    finite_lowers = []
    finite_uppers = []

    for y, row in zip(y_positions, display_rows):
        row_type = row["row_type"]

        if row_type == "spacer":
            continue

        if row_type == "domain_header":
            domain_header_positions.append(
                (
                    y,
                    row["domain"],
                )
            )
            continue

        est = float(row["estimate"])
        lo = float(row["lower"])
        hi = float(row["upper"])

        if not (
            math.isfinite(est)
            and math.isfinite(lo)
            and math.isfinite(hi)
        ):
            continue

        marker = "D" if row["primary"] else "o"

        ax.errorbar(
            est,
            y,
            xerr=[
                [est - lo],
                [hi - est],
            ],
            fmt=marker,
            markersize=6.7,
            capsize=3.2,
            elinewidth=1.35,
            linestyle="none",
            zorder=3,
        )

        analysis_ticks.append(y)
        analysis_ticklabels.append(
            "    " + row["label"]
        )

        finite_lowers.append(lo)
        finite_uppers.append(hi)

    # ------------------------------------------------------------------
    # Dedicated bold domain headings, matching the sensitivity figure.
    # ------------------------------------------------------------------
    for y, domain in domain_header_positions:
        ax.text(
            -0.015,
            y,
            DOMAIN_SHORT[domain].upper(),
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=12.4,
            fontweight="bold",
            clip_on=False,
        )

        ax.axhline(
            y - 0.48,
            linewidth=0.8,
            alpha=0.35,
            zorder=0,
        )

    # ------------------------------------------------------------------
    # Axes formatting mirrors plot_sensitivity().
    # ------------------------------------------------------------------
    ax.axvline(
        0,
        linestyle="--",
        linewidth=1.0,
        zorder=0,
    )

    ax.set_yticks(
        analysis_ticks
    )
    ax.set_yticklabels(
        analysis_ticklabels,
        fontsize=10.8,
    )

    for tick in ax.get_yticklabels():
        tick.set_horizontalalignment("right")

    ax.set_xlabel(
        "Hedges g [95% CI]",
        fontsize=11.5,
    )
    ax.set_title(
        "Leave-one-out sensitivity analysis",
        fontsize=13.2,
        pad=12,
    )

    ax.grid(
        axis="x",
        linestyle=":",
        linewidth=0.7,
        alpha=0.55,
    )

    fig.subplots_adjust(
        left=0.36,
        right=0.985,
        top=0.955,
        bottom=0.075,
    )

    ax.set_ylim(
        0.45,
        len(display_rows) + 0.75,
    )

    # Match the sensitivity figure's horizontal-range logic.
    if finite_lowers and finite_uppers:
        xmin = min(
            -0.15,
            min(finite_lowers),
        )
        xmax = max(
            0.15,
            max(finite_uppers),
        )
        span = xmax - xmin
        margin = max(
            0.20,
            span * 0.025,
        )
        ax.set_xlim(
            xmin - margin,
            xmax + margin,
        )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )
    fig.savefig(
        png_path,
        dpi=350,
        bbox_inches="tight",
    )
    plt.close(fig)


# =============================================================================
# 10. Main
# =============================================================================

def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent

    print("=" * 88)
    print(f"Running script role: {SCRIPT_ROLE}")
    print(f"Script file: {Path(__file__).resolve()}")
    print("Primary evidence set: 16 study-domain effects / 9 unique studies / k=4 per domain")
    print("Legacy RoB rows not in the final 9-study primary set will be ignored.")
    print("Maximum-inclusive evidence will be retained descriptively, not pooled across unverified metrics.")
    print("Leave-one-out style: bold domain headers matching primary/RCT sensitivity figure.")
    print("=" * 88)

    # Verify the actual original article corpus, rather than assuming 157-10=147.
    manifest_path=args.manifest_jsonl or (script_dir/'combined_manifest_source_157.jsonl')
    if not manifest_path.exists():
        raise FileNotFoundError(
            'Cannot independently verify 10-paper removal without the 157-record '
            'combined manifest. Supply --manifest-jsonl explicitly.'
        )
    article_scope=verify_article_corpus_manifest(manifest_path)
    print('Article-level scope verified: 157 -> 147; all 10 excluded IDs present')
    input_root = args.input_root.expanduser().resolve()
    primary_script = (
        args.primary_script.expanduser().resolve()
        if args.primary_script
        else script_dir / PRIMARY_SCRIPT_NAME
    )
    maximum_script = (
        args.maximum_script.expanduser().resolve()
        if args.maximum_script
        else script_dir / MAXIMUM_SCRIPT_NAME
    )
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir
        else PROJECT_ROOT / "V4_3_Reviewer_Closure"
    )
    table_dir = output_dir / "Tables"
    figure_dir = output_dir / "Figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    if not maximum_script.exists():
        raise FileNotFoundError(maximum_script)
    maxmod=import_module(maximum_script, "maximum_v42")
    audit_csv = args.effect_audit_csv
    if audit_csv is None:
        adjacent_audit = script_dir / "Primary_16_StudyDomain_EffectSize_Audit.csv"
        if adjacent_audit.exists():
            audit_csv = adjacent_audit
    if audit_csv is not None:
        audit_csv = audit_csv.expanduser().resolve()
        from audited_primary_loader import from_audit_csv
        primary, metadata = from_audit_csv(audit_csv)
        print(f"AUDITED NUMERIC MASTER: {audit_csv}")
        print("CAUTION: V3.3 outcome identifiers can differ from the original article-level extraction; see source_outcome_record.")
    else:
        if not primary_script.exists():
            raise FileNotFoundError(primary_script)
        core=import_module(primary_script, "primary_v42")
        tables=core.load_source_tables(input_root)
        metadata=selected_metadata(core, tables, input_root)
        primary=augment_primary_records(core, tables, metadata)
        incompatible=[(r['paper_id'],r['outcome_id'],r.get('stat_type_used')) for r in primary if r.get('stat_type_used')!='post_score']
        if incompatible:
            raise RuntimeError(f"INCOMPATIBLE PRIMARY SMD: change-score effects cannot be pooled: {incompatible}")

    rob_csv=resolve_rob_csv(args.rob_csv,input_root,script_dir)
    print(f"Risk-of-bias source: {rob_csv}")

    validate_postscore_derivations(primary)

    observed_primary = {
        domain: {
            (str(r["paper_id"]), str(r["outcome_id"]))
            for r in primary if r["domain"] == domain
        }
        for domain in DOMAIN_ORDER
    }
    if observed_primary != EXPECTED_PRIMARY_SELECTIONS:
        raise RuntimeError(
            "Reviewer-closure primary set does not match the final paper/outcome selections.\n"
            f"Expected: {EXPECTED_PRIMARY_SELECTIONS}\n"
            f"Observed: {observed_primary}"
        )

    if len(primary) != EXPECTED_PRIMARY_EFFECTS:
        raise RuntimeError(
            f"Expected {EXPECTED_PRIMARY_EFFECTS} primary study-domain effects, "
            f"found {len(primary)}."
        )

    unique_primary_papers = {str(r["paper_id"]) for r in primary}
    if len(unique_primary_papers) != EXPECTED_UNIQUE_PRIMARY_STUDIES:
        raise RuntimeError(
            f"Expected {EXPECTED_UNIQUE_PRIMARY_STUDIES} unique primary studies, "
            f"found {len(unique_primary_papers)}: {sorted(unique_primary_papers)}"
        )

    primary_pooled = pool_by_domain(primary)
    for domain in DOMAIN_ORDER:
        if primary_pooled[domain] is None or int(primary_pooled[domain]["k"]) != 4:
            raise RuntimeError(
                f"{domain}: final primary synthesis must have k=4; "
                f"observed {None if primary_pooled[domain] is None else primary_pooled[domain]['k']}."
            )

    # -------------------------------------------------------------------------
    # Primary heterogeneity / prediction intervals
    # -------------------------------------------------------------------------
    heterogeneity_rows = []
    for domain in DOMAIN_ORDER:
        r = primary_pooled[domain]
        heterogeneity_rows.append(
            {
                "domain": domain,
                "k": r["k"],
                "pooled_hedges_g": r["estimate"],
                "ci_lower": r["lower"],
                "ci_upper": r["upper"],
                "tau_squared": r["tau_squared"],
                "i_squared_percent": r["i_squared"],
                "cochran_q": r["q"],
                "q_df": r["q_df"],
                "q_p_value": r["q_p"],
                "prediction_interval_lower": r[
                    "prediction_interval_lower"
                ],
                "prediction_interval_upper": r[
                    "prediction_interval_upper"
                ],
            }
        )
    heterogeneity = pd.DataFrame(heterogeneity_rows)

    # -------------------------------------------------------------------------
    # RoB study summary from the supplied human-adjudicated worksheet; no forced override.
    # -------------------------------------------------------------------------
    rob_summary = load_final_rob_summary(rob_csv, primary)
    rob_map = dict(
        zip(rob_summary["paper_id"], rob_summary["overall_risk_of_bias"])
    )
    rob_tool_map = dict(zip(rob_summary["paper_id"], rob_summary["tool"]))
    for r in primary:
        r["final_overall_risk_of_bias"] = rob_map.get(r["paper_id"], "unclear")
        r["final_overall_risk_of_bias_tool"] = rob_tool_map.get(r["paper_id"], "")

    # -------------------------------------------------------------------------
    # RCT-only.
    # -------------------------------------------------------------------------
    rct_only = [
        r for r in primary
        if is_randomized_design(r.get("design", ""))
    ]

    # -------------------------------------------------------------------------
    # Tool-specific higher-risk exclusion: RoB 2 High or ROBINS-I Moderate+.
    # -------------------------------------------------------------------------
    rob_restricted = [
        r for r in primary
        if not excluded_by_tool_specific_rob_rule(
            r.get("final_overall_risk_of_bias_tool", ""),
            r.get("final_overall_risk_of_bias", "unclear"),
        )
    ]
    rob_restricted_pooled = pool_by_domain(rob_restricted)

    # -------------------------------------------------------------------------
    # Verified-generativity only, if human-reviewed strict field is available.
    # If the field is absent or too sparse, the sensitivity row is simply omitted.
    # -------------------------------------------------------------------------
    verified = [
        r for r in primary
        if PRIMARY_GENERATION_EVIDENCE[r['paper_id']][0] == 'verified'
    ]
    verified_counts = {
        d: sum(r["domain"] == d for r in verified)
        for d in DOMAIN_ORDER
    }
    verified_usable = all(v >= 2 for v in verified_counts.values())

    # -------------------------------------------------------------------------
    # Maximum-inclusive union: retain all broad evidence, but separate metrics.
    # Primary effects are harmonized post-intervention SMDs. Additional legacy
    # effects are retained in the evidence inventory but are not pooled because
    # their standardizers/effect constructions are not uniformly verified.
    # -------------------------------------------------------------------------
    for r in primary:
        r["primary_member"] = "yes"
        r["source_set"] = r.get("source_set", "revised_primary")
        r["metric_compatibility"] = "harmonized_post_intervention_SMD"
        r["analysis_note"] = (
            "Primary effect derived from arm-level post-intervention means and "
            "pooled post-intervention SD."
        )
    legacy_records = maxmod.prepare_legacy_records()
    legacy_records, scope_filter_audit, primary_gen_ledger = scope_and_generation_audit(
        primary, metadata, legacy_records, maxmod
    )
    maximum_records, maximum_merge_audit = maxmod.build_maximum_inclusive(
        legacy_records,
        primary,
    )
    if any(str(r.get('paper_id','')) in SCOPE_EXCLUDED_PAPER_IDS for r in maximum_records):
        raise RuntimeError('10-paper scope leakage into maximum-inclusive evidence')
    maximum_inventory = maximum_inclusive_inventory(maximum_records)
    maximum_domain_counts = maximum_inclusive_domain_counts(maximum_records)

    # Confirm that the corrected primary Shen effects (and every other primary
    # effect) replace their legacy counterparts in the expanded evidence set.
    max_primary_lookup = {
        (str(r.get("paper_id")), str(r.get("domain"))): r
        for r in maximum_records
        if r.get("primary_member") == "yes"
        or r.get("source_set") in {"audited_primary", "revised_primary"}
    }
    for p in primary:
        key = (str(p.get("paper_id")), str(p.get("domain")))
        m = max_primary_lookup.get(key)
        if m is None or not math.isclose(float(m["effect"]), float(p["effect"]), rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Maximum-inclusive set did not preserve revised primary effect: {key}")

    # -------------------------------------------------------------------------
    # Sensitivity summary.
    # -------------------------------------------------------------------------
    sensitivity_rows = []
    sensitivity_rows += analysis_rows(
        "Primary analysis",
        primary,
        (
            "Controlled directly assessed outcomes with reproducible effect-size "
            "inputs; one effect per study per domain."
        ),
    )
    sensitivity_rows += analysis_rows(
        "Randomized-only",
        rct_only,
        "Primary set restricted to randomized studies.",
    )
    sensitivity_rows += analysis_rows(
        "Tool-specific higher-risk exclusion",
        rob_restricted,
        (
            "Tool-specific rule: exclude RoB 2 High or ROBINS-I Moderate, Serious, "
            "Critical; retain RoB 2 Some concerns; no code override."
        ),
    )
    sensitivity_rows += analysis_rows(
        "Verified-generativity only",
        verified,
        (
            "Primary set restricted to studies with directly described LM-generated "
            "patient-role dialogue. Paper-specific DOI evidence is supplied in "
            "primary_generativity_evidence_ledger_v4_3.csv."
        ),
    )
    # Maximum-inclusive evidence is exported only as a separate descriptive inventory.

    # Diagnostic robustness: Ji has n=62 per group provisionally allocated,
    # not independently verified as outcome-analyzed denominators.
    no_ji=[r for r in primary if r['paper_id']!='R000089']
    ji_sensitivity=[r for r in analysis_rows(
        "Exclude Ji (outcome-specific n unverified)", no_ji,
        "Remove Ji et al. (2026) because outcome-specific analyzed n is not independently documented."
    ) if r['domain']==DOMAIN_ORDER[3]]
    sensitivity_rows+=ji_sensitivity
    sensitivity = pd.DataFrame(sensitivity_rows)
    if sensitivity["analysis"].eq("Maximum inclusive analysis").any():
        raise RuntimeError("Maximum-inclusive records must stay out of numerical sensitivity results")

    # -------------------------------------------------------------------------
    # Leave-one-out.
    # -------------------------------------------------------------------------
    loo = leave_one_out(primary)
    loo_summary = leave_one_out_summary(loo, primary_pooled)

    # -------------------------------------------------------------------------
    # Descriptive stratification table.
    # -------------------------------------------------------------------------
    characteristics = metadata[
        [
            "domain",
            "paper_id",
            "study",
            "bibkey",
            "design",
            "intervention_contrast_type",
            "intervention_components",
            "comparator",
            "assessment_method",
            "timepoint",
        ]
    ].copy()

    # -------------------------------------------------------------------------
    # Domain operationalization.
    # -------------------------------------------------------------------------
    domain_ops = pd.DataFrame(
        [
            {
                "domain": DOMAIN_SHORT[domain],
                "operational_definition": DOMAIN_OPERATIONALIZATION[domain][
                    "definition"
                ],
                "included_constructs": DOMAIN_OPERATIONALIZATION[domain][
                    "included"
                ],
                "excluded_constructs": DOMAIN_OPERATIONALIZATION[domain][
                    "excluded"
                ],
            }
            for domain in DOMAIN_ORDER
        ]
    )

    # -------------------------------------------------------------------------
    # Small-study/selective outcome availability.
    # -------------------------------------------------------------------------
    small_study = pd.DataFrame(
        [
            {
                "domain": domain,
                "k": primary_pooled[domain]["k"],
                "formal_small_study_test": "Not performed",
                "reason": (
                    "Fewer than 10 studies; funnel-plot asymmetry and "
                    "regression-based tests are unstable and underpowered."
                ),
                "interpretive_limitation": (
                    "Publication bias and selective availability of outcomes "
                    "with extractable continuous statistics cannot be excluded."
                ),
            }
            for domain in DOMAIN_ORDER
        ]
    )

    # -------------------------------------------------------------------------
    # Certainty.
    # -------------------------------------------------------------------------
    certainty = certainty_rows(
        primary_pooled,
        rob_restricted_pooled,
        primary,
        rob_summary,
    )
    grade_csv = args.grade_csv
    if grade_csv is None and (script_dir/'GRADE_proposed_domain_judgments_v4_3.csv').exists():
        grade_csv=script_dir/'GRADE_proposed_domain_judgments_v4_3.csv'
        print('GRADE appraisal: using explicit source-grounded domain-level proposal:',grade_csv)
    certainty=apply_human_grade(certainty,grade_csv)

    reviewer_map = reviewer_mapping_table()

    # -------------------------------------------------------------------------
    # Save source-level unrounded effect audit, including the post-score numerator
    # and standardizer, before all downstream outputs.
    primary_audit_fields=['domain','paper_id','outcome_id','source_outcome_record','study',
        'outcome_name','timepoint','stat_type_used','n_ai','mean_ai','sd_ai','n_control',
        'mean_control','sd_control','numerator','pooled_post_sd','cohens_d',
        'hedges_correction_j','effect','variance','standard_error','lower','upper',
        'n_basis','source_location','selection_note','analysis_warning']
    pd.DataFrame(primary).reindex(columns=primary_audit_fields).to_csv(
        output_dir/'primary_effect_level_unrounded_v4_3.csv',index=False,float_format='%.12g')
    # Save CSVs.
    # -------------------------------------------------------------------------
    heterogeneity.to_csv(
        output_dir / "primary_heterogeneity_prediction_v4_3.csv",
        index=False,
    )
    sensitivity.to_csv(
        output_dir / "sensitivity_summary_v4_3.csv",
        index=False,
    )
    loo.to_csv(
        output_dir / "leave_one_out_v4_3.csv",
        index=False,
    )
    loo_summary.to_csv(
        output_dir / "leave_one_out_summary_v4_3.csv",
        index=False,
    )
    characteristics.to_csv(
        output_dir / "primary_design_characteristics_v4_3.csv",
        index=False,
    )
    domain_ops.to_csv(
        output_dir / "domain_operationalization_v4_3.csv",
        index=False,
    )
    reviewer_map.to_csv(
        output_dir / "reviewer_requested_sensitivity_mapping_v4_3.csv",
        index=False,
    )
    small_study.to_csv(
        output_dir / "small_study_effects_v4_3.csv",
        index=False,
    )
    certainty.to_csv(
        output_dir / "certainty_of_evidence_v4_3.csv",
        index=False,
    )
    rob_summary.to_csv(
        output_dir / "risk_of_bias_study_summary_v4_3.csv",
        index=False,
    )
    maximum_merge_audit.to_csv(
        output_dir / "maximum_inclusive_merge_audit_v4_3.csv",
        index=False,
    )
    maximum_inventory.to_csv(
        output_dir / "maximum_inclusive_effect_inventory_v4_3.csv",
        index=False,
        float_format="%.12g",
    )
    maximum_domain_counts.to_csv(
        output_dir / "maximum_inclusive_domain_counts_v4_3.csv",
        index=False,
    )
    article_scope.to_csv(output_dir / 'article_scope_157_with_ten_exclusion_flags_v4_3.csv',index=False)
    article_scope.loc[~article_scope['excluded_by_ten_article_rule']].to_csv(
        output_dir / 'retained_147_article_scope_v4_3.csv',index=False)
    scope_filter_audit.to_csv(output_dir / 'scope_exclusion_audit_v4_3.csv', index=False)
    primary_gen_ledger.to_csv(output_dir / 'primary_generativity_evidence_ledger_v4_3.csv',index=False)
    pd.DataFrame([{
        'domain':d,
        'scope_original_n_articles':SCOPE_ORIGINAL_ARTICLE_N,
        'excluded_n_articles':len(SCOPE_EXCLUDED_PAPER_IDS),
        'scope_retained_n_articles':SCOPE_RETAINED_ARTICLE_N,
        'primary_study_domain_effects':sum(x['domain']==d for x in primary),
        'strict_verified_study_domain_effects':sum(x['domain']==d for x in verified),
        'primary_scope_exclusions_found':sum(x['domain']==d and x['paper_id'] in SCOPE_EXCLUDED_PAPER_IDS for x in primary),
    } for d in DOMAIN_ORDER]).to_csv(output_dir / 'generativity_scope_sensitivity_audit_v4_3.csv',index=False)
    pd.DataFrame(verified).to_csv(output_dir / 'verified_generativity_primary_effects_v4_3.csv',index=False)


    # -------------------------------------------------------------------------
    # LaTeX tables.
    # -------------------------------------------------------------------------
    write_table_files(
        table_dir,
        heterogeneity,
        sensitivity,
        loo_summary,
        characteristics,
        domain_ops,
        reviewer_map,
        small_study,
        certainty,
    )
    write_maximum_inclusive_table(table_dir, maximum_inventory)

    # -------------------------------------------------------------------------
    # Figures.
    # -------------------------------------------------------------------------
    plot_maximum_inclusive_unpooled_inventory(maximum_records, figure_dir)
    plot_prediction_intervals(
        heterogeneity,
        figure_dir / "figS_primary_prediction_intervals_v4_3.pdf",
        figure_dir / "figS_primary_prediction_intervals_v4_3.png",
    )
    plot_sensitivity(
        sensitivity,
        figure_dir / "figS_sensitivity_primary_rct_rob_verified_max_v4_3.pdf",
        figure_dir / "figS_sensitivity_primary_rct_rob_verified_max_v4_3.png",
    )
    plot_leave_one_out(
        loo,
        primary_pooled,
        figure_dir / "figS_leave_one_out_v4_3.pdf",
        figure_dir / "figS_leave_one_out_v4_3.png",
    )

    print("=" * 100)
    print("V4.3 REVIEWER-CLOSURE ANALYSES COMPLETE")
    print("=" * 100)
    print(f"Primary script: {primary_script}")
    print(f"Maximum-inclusive script: {maximum_script}")
    print(f"RoB CSV: {rob_csv}")
    print(f"Output: {output_dir}")
    print()

    print("Primary heterogeneity and prediction intervals")
    print(
        heterogeneity[
            [
                "domain",
                "k",
                "pooled_hedges_g",
                "ci_lower",
                "ci_upper",
                "tau_squared",
                "i_squared_percent",
                "prediction_interval_lower",
                "prediction_interval_upper",
            ]
        ].to_string(index=False)
    )
    print()

    print("RoB summary (check adjudication_status/provenance before publication)")
    print(rob_summary.to_string(index=False))
    print()

    print("Sensitivity models")
    print(
        sensitivity[
            [
                "domain",
                "analysis",
                "k",
                "pooled_hedges_g",
                "ci_lower",
                "ci_upper",
            ]
        ].to_string(index=False)
    )
    print()

    if not verified_usable:
        print(
            "NOTE: verified-generativity-only rows are retained as not estimable "
            "where the human-reviewed strict-generativity field is absent or fewer "
            "than two verified studies remain. Merge the final article-level "
            "generativity adjudication before submission."
        )
    print(
        "NOTE: maximum-inclusive evidence is retained in maximum_inclusive_effect_inventory_v4_3.csv "
        "and the separately described Figure S2, but is not pooled because the additional "
        "legacy effects do not have uniformly verified commensurate standardizers."
    )

    print()
    print(
        "IMPORTANT: certainty_of_evidence_v4_3.csv is GRADE-informed and must be "
        "manually confirmed before submission."
    )


if __name__ == "__main__":
    main()
