from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = Path(
    '/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/'
    'AIPatientReview_Server/LabelResults/Full'
)

STEPS = [
    ('Prepare merged, exclusion- and corpus-filtered JSONLs (two sources)', 'prepare_figure_inputs.py'),
    ('Figure 2 landscape (requires curated country CSV)', 'fig1_combined_2x2.py'),
    ('Figure 4 three-panel composite', 'figure3_panelac_append.py'),
    ('Figure 5a evaluation design', 'figure4_panel_a_evaluation_design_evidence_profile.py'),
    ('Figure 5b outcome measurement (updated)', 'figure4_panel_b_outcome_measurement_heatmap.py'),
    ('Figure 4 combined evaluation evidence', 'combine_figure4_panels_ab.py'),
    ('Figure 5 two-panel assembly', 'assemble_published_figure5.py'),
    ('Figure 6 educational-effects harvest', 'figure4_panel_c_harvest_educational_effects.py'),
    ('Figure 8 conceptual risk pyramid', 'figure5_pyramic.py'),
]

PANEL_A_NAME = 'fig4_panel_a_evaluation_design_evidence_profile.png'
PANEL_B_NAME = 'fig4_panel_b_outcome_measurement_heatmap.png'
COMBINED_BASENAME = 'fig4_combined_evaluation_evidence'


def get_results_dir(root: Path) -> Path:
    return (root / 'combined_automatic_manual_extractions' / 'latest'
            / 'Figures_Revised_7Excluded' / 'Figure4_Evaluation_Effectiveness')


def run_figure4_combiner(root: Path, *, dpi: int) -> bool:
    figdir = get_results_dir(root)
    panel_a = figdir / PANEL_A_NAME
    panel_b = figdir / PANEL_B_NAME
    output_base = figdir / COMBINED_BASENAME

    missing = [p for p in (panel_a, panel_b) if not p.is_file()]
    if missing:
        print('\nERROR: Figure 4 input panel(s) missing:', file=sys.stderr)
        for p in missing:
            print(f'  {p}', file=sys.stderr)
        print('Run the panel-A and panel-B generation scripts first;'
              ' no current-working-directory relative paths are used.',
              file=sys.stderr)
        return False

    cmd = [
        sys.executable,
        str(HERE / 'combine_figure4_panels_ab.py'),
        '--panel-a', str(panel_a),
        '--panel-b', str(panel_b),
        '--output-base', str(output_base),
        '--dpi', str(dpi),
    ]
    print(f'  Panel A: {panel_a}', flush=True)
    print(f'  Panel B: {panel_b}', flush=True)
    print(f'  Output:  {output_base}.png / .pdf', flush=True)
    result = subprocess.run(cmd, cwd=HERE)
    if result.returncode:
        print(f'FAILED: combiner returned {result.returncode}', file=sys.stderr)
        return False

    for suffix in ('.png', '.pdf'):
        output = output_base.with_suffix(suffix)
        if not output.is_file() or output.stat().st_size == 0:
            print(f'ERROR: expected Figure 4 output missing/empty: {output}', file=sys.stderr)
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description='Run the figure-generation pipeline; combine Figure 4 after panels A and B.\n\nRun from any working directory. Results are written to the same results\nfolders as the original panel scripts, not to the current working directory.\n')
    parser.add_argument(
        '--only-figure4', action='store_true',
        help='Combine existing Figure 4 panel images without regenerating other figures',
    )
    parser.add_argument(
        '--figure4-dpi', type=int, default=600,
        help='Figure 4 combined PNG resolution (default: 600)',
    )
    parser.add_argument(
        '--additional-jsonl-dir', type=Path, default=None,
        help='Extra published/replacement extraction JSONL folder (default: sibling combined_20260901_121413/jsonl)',
    )
    parser.add_argument(
        '--corpus-csv', type=Path, default=None,
        help='Authoritative generativity classification CSV (default: manual_label_generativity/generativity_classification_corpus.csv)',
    )
    parser.add_argument(
        '--allow-missing-additional', action='store_true',
        help='Explicitly allow a primary-only run if the additional folder is unavailable',
    )
    parser.add_argument(
        '--root', type=Path,
        default=Path(os.environ.get('AIPATIENT_FULL_ROOT', str(DEFAULT_ROOT))),
        help='Root LabelResults/Full directory (or set AIPATIENT_FULL_ROOT)',
    )
    args = parser.parse_args()
    if args.figure4_dpi <= 0:
        parser.error('--figure4-dpi must be positive')

    root = args.root.expanduser().resolve()
    os.environ['AIPATIENT_FULL_ROOT'] = str(root)
    if args.allow_missing_additional:
        os.environ['AIPATIENT_ALLOW_MISSING_ADDITIONAL'] = '1'
    else:
        os.environ.pop('AIPATIENT_ALLOW_MISSING_ADDITIONAL', None)
    if args.additional_jsonl_dir is not None:
        os.environ['AIPATIENT_ADDITIONAL_JSONL_DIR'] = str(args.additional_jsonl_dir.expanduser().resolve())
    if args.corpus_csv is not None:
        os.environ['AIPATIENT_CORPUS_CSV'] = str(args.corpus_csv.expanduser().resolve())

    if args.only_figure4:
        print('ERROR: --only-figure4 would reuse pre-existing panels that may contain excluded articles. '
              'Run python run_all_available.py to regenerate the panels from whitelisted inputs.', file=sys.stderr)
        return 2

    errors = []
    panel_generation_failed = False
    for label, filename in STEPS:
        print(f'\n--- {label} ---', flush=True)
        if filename == 'fig1_combined_2x2.py':
            csv_path = (root / 'combined_automatic_manual_extractions' / 'latest'
                        / 'CountryResolution' / 'country_resolution.csv')
            if not csv_path.is_file():
                print(f'SKIP Figure 2: curated CSV missing: {csv_path}', flush=True)
                continue

        if filename == 'combine_figure4_panels_ab.py':
            if panel_generation_failed:
                print('SKIP Figure 4 composite: panel generation failed earlier', flush=True)
                errors.append(('Figure 4 composite (prerequisites failed)', 1))
                continue
            ok = run_figure4_combiner(root, dpi=args.figure4_dpi)
            if not ok:
                errors.append((label, 1))
            continue

        script = HERE / filename
        if not script.is_file():
            print(f'FAILED: missing script {script}', file=sys.stderr)
            errors.append((label, 'script missing'))
            if filename in {'figure4_panel_a_evaluation_design_evidence_profile.py',
                            'figure4_panel_b_outcome_measurement_heatmap.py'}:
                panel_generation_failed = True
            continue
        command = [sys.executable, str(script)]
        if filename == 'prepare_figure_inputs.py':
            command += ['--root', str(root)]
            if args.additional_jsonl_dir is not None:
                command += ['--additional-jsonl-dir', str(args.additional_jsonl_dir)]
            if args.allow_missing_additional:
                command.append('--allow-missing-additional')
            if args.corpus_csv is not None:
                command += ['--corpus-csv', str(args.corpus_csv)]
        result = subprocess.run(command, cwd=HERE)
        if result.returncode:
            print(f'FAILED: {label} (exit {result.returncode})', flush=True)
            if filename == 'prepare_figure_inputs.py':
                print('Stopping: no figures generated from unverified or stale JSONL inputs.', file=sys.stderr)
                return result.returncode
            errors.append((label, result.returncode))
            if filename in {'figure4_panel_a_evaluation_design_evidence_profile.py',
                            'figure4_panel_b_outcome_measurement_heatmap.py'}:
                panel_generation_failed = True

    print('\nErrors:', errors, flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
