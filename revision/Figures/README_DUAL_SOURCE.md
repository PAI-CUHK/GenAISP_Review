# Figures: two JSONL sources + strict article inclusion whitelist

**Required behavior:** For every descriptive figure, draw articles ONLY if the article is in the authoritative `generativity_classification_corpus.csv`, identified by normalized DOI **or** full article title. Preserve the original ten explicit exclusions even if they appear in that CSV. All three generativity classes in the CSV are allowed for the main figures: Class I, II, III. This does **not** turn these main figures into Class I-only sensitivity figures.

The authoritative CSV expected on the Mac:

```
/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/AIPatientReview_Server/LabelResults/Full/manual_label_generativity/generativity_classification_corpus.csv
```

The two original source directories are unchanged:

1. `.../Full/combined_automatic_manual_extractions/latest/jsonl`
2. `.../Full/combined_additional_published_replacement_extractions/combined_20260901_121413/jsonl`

Both are merged by DOI/title/compatible article identity, with replacement extraction priority. Then the 10 previously excluded papers are removed, and **every other article not present in the classification CSV is removed**. A candidate can pass on DOI alone or exact normalized title alone (case, accent, punctuation, typographic apostrophes, and whitespace ignored). Paper ID or Reference is NOT an inclusion criterion; mismatched IDs cannot bypass the table. Fuzzy title suggestions are audit-only, never automatic admissions. If an apparent DOI match and title match point to two different CSV articles, the script fails for manual review.

The file `reference_corpus_snapshot.csv` in this package is the uploaded 147-article reference snapshot and is used ONLY in testing. The scripts default to the live CSV at the path above; they fail if it is missing rather than silently using an older snapshot. This keeps the Mac directory authoritative for future corrections.

## Running on Mac

Unzip and replace the scripts in:

```
/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/Code/Figures
```

Then run:

```bash
cd /Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/Code/Figures
python master.py
```

`master.py` is a new thin entry point for `run_all_available.py`; the original command `python run_all_available.py` remains equivalent.

Or filter and audit without drawing figures:

```bash
python prepare_figure_inputs.py
python -m unittest discover -s tests -v
```

The standalone figure scripts use the same validated inputs and re-prepare if the CSV or a source JSONL changes, including `figure4_panel_b_outcome_measurement_heatmap.py`:

```bash
python figure4_panel_b_outcome_measurement_heatmap.py
```

Specify an alternative CSV file if needed:

```bash
python run_all_available.py --corpus-csv "/path/to/generativity_classification_corpus.csv"
# or export AIPATIENT_CORPUS_CSV=/path/to/generativity_classification_corpus.csv
```

Or override the additional JSONL directory using `--additional-jsonl-dir`. A missing source JSONL directory or authoritative CSV is an error by default; `--allow-missing-additional` explicitly authorizes a primary-only run.

## Filtering and audits

Everything is written under the original primary `jsonl/figure_filtered/` folder; no source JSONL or corpus CSV is modified:

- `combined_manifest.jsonl`, `combined_rq1_rq3.jsonl`, `combined_rq2.jsonl`, `combined_rq4.jsonl`, `combined_rq5_rq6.jsonl` — the filtered JSONLs used by the figures. The dated RQ4 is derived from the already filtered RQ4 and preserves available publication-date enrichment.
- **`figure_whitelist_audit.csv`** — one row per merged article per RQ, including `INCLUDED`/`EXCLUDED`, exclusion reason (`not_in_generativity_classification_corpus`), DOI/title matching method, classification CSV row/reference/class, and any title/DOI disagreement. For excluded articles only, closest-title suggestions may be provided, but are never automatically included.
- **`figure_whitelist_coverage.csv`** — one row for every study in the CSV, showing which were found in at least one RQ and its canonical paper ID. Inclusion in the CSV does not guarantee that an extraction exists.
- `figure_input_audit.csv` — source/replacement counts, explicit and not-in-CSV removals, retained counts, hashes, DOI-only and title-only matches.
- `figure_input_provenance.csv` — selected extraction source and CSV linkage for each merged article.
- `figure_exclusion_audit.csv` — 50 original exclusion checks (10 papers × 5 RQs) must pass.
- `figure_input_sources.json` — source paths, the authoritative classification CSV path, its SHA-256 and its row count. Its hash invalidates cached figure inputs automatically if the CSV changes.

**All 147 uploaded CSV rows parsed:** 100 Class I, 16 Class II, 31 Class III; one article has no DOI and therefore relies on title matching. The actual post-filter number of studies in your JSONL data cannot be known until the local primary/secondary directories are read on your Mac; use the audit before updating figure captions or manuscript denominators.

## Existing composite panels / Figure 7

All scripts that draw descriptive figures read the filtered RQ JSONLs, including the geographic panel (which still needs the curated CountryResolution CSV) and the conceptual risk pyramid. Figure 3 assembly runs input validation before its child panels. The Figure 4 combiner and the Figure 5 assembly refuse to reuse source PNGs older than the current filtered-data audit. In `run_all_available.py`, `--only-figure4` has been disabled because it could reuse stale pre-whitelist panels; run the complete pipeline to regenerate all panels first.

**Figure 7 is different:** both included Figure 7 scripts operate on separately prepared V3.3 meta-analysis CSVs and manually selected effects. They now require every selected paper ID to be present in the verified, whitelisted JSONL corpus **before** plotting. If a selected study is removed by the CSV, the Figure 7 script stops rather than silently retaining an ineligible effect, removing an effect without refitting a model, or reporting obsolete pooled estimates. In that case, the selected-effect analysis must be recomputed. The old pre-generated Figure 7 PNG/PDF and pooled CSV outputs are intentionally omitted from this ZIP to avoid accidental reuse.

To test code only: `python -m unittest discover -s tests -v`. Tests exercise both sources, duplicate article IDs, ten exclusions, DOI/title matching, missing/modified CSV, cross-RQ metadata recovery, ambiguity failures, and whitelist regeneration. They do **not** substitute for testing on the actual Mac datasets.

## Figure 1 Year panel: explicit 2024 display adjustment

Figure 1 panel a (publication year) is configured with `MANUAL_YEAR_PANEL_ADJUSTMENTS = {2024: 1}` in `fig1_combined_2x2.py`. This adds exactly **one to the plotted 2024 annual count** after the two-JSONL merge and the strict 147-paper whitelist have been applied. All other years are unchanged. The current code and regression tests place the increment in the existing **Observational or qualitative** category, not in a separate unclassified or hatched segment. The total label above the 2024 bar is increased by one accordingly, with no additional legend entry. The category assignment is an existing manual plotting decision, not an independently verified classification of a source article.

The change is **visualization-only**: it does not create a fake JSONL article, modify the 147-row classification table, or affect country, specialty, profession, or any other panels/figures. `fig1_combined_panel_a_annual_design_counts.csv` includes the increment in the `Observational or qualitative` column, and `fig1_combined_panel_a_manual_year_adjustments.csv` contains the before/after totals and correction reason. If you identify the missing 2024 article, correct the source or whitelist and remove the manual adjustment to avoid double-counting.

## Cleanup and execution notes

- All Python comments and docstrings have been removed. Command-line help strings, runtime messages, code, statistical settings, audit logic and data are preserved. Two `argparse` descriptions that previously used `__doc__` are now literal strings to preserve help output. Run scripts via `python`, not directly via a shebang.
- The master runner calls `figure3_panelac_append.py`, which in turn loads panel A and generates panels C and D. It does not call the separate `figure3_panel_b_intended_measured_competency_gap.py`; this legacy/alternative script writes the same panel-B filenames as `figure4_panel_b_outcome_measurement_heatmap.py`, so do not run it after the master unless you intend to replace the current panel.
- Figure 7 is excluded from the master pipeline. Use `plot_figure7_post_intervention_harmonized_READY_FOR_INPUTS.py --input-root /path/to/V3.3/CSV/directory` separately, with the same `AIPATIENT_FULL_ROOT` and, if needed, `AIPATIENT_CORPUS_CSV` and `AIPATIENT_ADDITIONAL_JSONL_DIR` environment variables. Its four V3.3 CSVs are not packaged. The harmonized script's original documentation requires auditing all 16 source effects and verifying Ji et al. (R000089) outcome-specific sample sizes before declaring the output submission-final; the script uses 62 per arm as a fallback for that outcome and audits the assumption. The historical `CANDIDATE_NOT_FINAL` script mixes standardizers and is not a final primary analysis.
- All 20 original Python files were parsed and compiled; the executable syntax trees match after excluding comments/docstrings and preserving the two CLI descriptions. All 16 original regression tests pass before and after cleanup. The harmonized Figure 7 Shen self-test also passes. Full figure regeneration requires the external source JSONLs, live classification CSV, curated country CSV and Figure 7 statistical inputs.
