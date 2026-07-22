from workflow_paths import SCREEN_DIR
'\nCreate new ChatAnywhere screening output files excluding arXiv / medRxiv records.\n\nOriginal files are NOT modified.\n\nInputs:\n  screening_results.jsonl\n  screening_results.csv\n\nOutputs:\n  screening_results_no_preprints.jsonl\n  screening_results_no_preprints.csv\n  screening_summary_counts_no_preprints.csv\n  screening_results_dropped_preprints.jsonl\n  screening_results_dropped_preprints.csv\n'
from pathlib import Path
import json
import pandas as pd
OUTDIR = SCREEN_DIR
JSONL_IN = OUTDIR / 'screening_results.jsonl'
CSV_IN = OUTDIR / 'screening_results.csv'
JSONL_OUT = OUTDIR / 'screening_results_no_preprints.jsonl'
CSV_OUT = OUTDIR / 'screening_results_no_preprints.csv'
SUMMARY_OUT = OUTDIR / 'screening_summary_counts_no_preprints.csv'
DROPPED_JSONL_OUT = OUTDIR / 'screening_results_dropped_preprints.jsonl'
DROPPED_CSV_OUT = OUTDIR / 'screening_results_dropped_preprints.csv'
DROP_PATTERNS = ['arxiv', 'medrxiv', 'preprint']

def is_preprint_text(doi, link):
    text = f"{doi or ''} {link or ''}".lower()
    return any((p in text for p in DROP_PATTERNS))

def is_preprint_record(obj):
    return is_preprint_text(obj.get('doi', ''), obj.get('link', ''))

def clean_jsonl():
    if not JSONL_IN.exists():
        print(f'[SKIP] JSONL input not found: {JSONL_IN}')
        return
    kept = []
    dropped = []
    bad_lines = 0
    with open(JSONL_IN, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                bad_lines += 1
                print(f'[WARN] Could not parse JSONL line {line_no}; skipping.')
                continue
            if is_preprint_record(obj):
                dropped.append(obj)
            else:
                kept.append(obj)
    with open(JSONL_OUT, 'w', encoding='utf-8') as f:
        for obj in kept:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    with open(DROPPED_JSONL_OUT, 'w', encoding='utf-8') as f:
        for obj in dropped:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')
    print('\n[JSONL]')
    print(f'Original: {JSONL_IN}')
    print(f'Cleaned:  {JSONL_OUT}')
    print(f'Dropped:  {DROPPED_JSONL_OUT}')
    print(f'Input records:     {len(kept) + len(dropped):,}')
    print(f'Dropped preprints: {len(dropped):,}')
    print(f'Kept records:      {len(kept):,}')
    print(f'Bad lines skipped: {bad_lines:,}')
    if dropped:
        print('\nExamples dropped from JSONL:')
        for obj in dropped[:10]:
            print(f"- {obj.get('record_id', '')} | {obj.get('source', '')} | {obj.get('doi', '')} | {str(obj.get('title', ''))[:120]}")

def clean_csv():
    if not CSV_IN.exists():
        print(f'[SKIP] CSV input not found: {CSV_IN}')
        return None
    df = pd.read_csv(CSV_IN, low_memory=False)
    for col in ['doi', 'link']:
        if col not in df.columns:
            df[col] = ''
    doi_text = df['doi'].fillna('').astype(str).str.lower()
    link_text = df['link'].fillna('').astype(str).str.lower()
    drop_mask = pd.Series(False, index=df.index)
    for p in DROP_PATTERNS:
        drop_mask = drop_mask | doi_text.str.contains(p, na=False) | link_text.str.contains(p, na=False)
    kept = df.loc[~drop_mask].copy()
    dropped = df.loc[drop_mask].copy()
    kept.to_csv(CSV_OUT, index=False)
    dropped.to_csv(DROPPED_CSV_OUT, index=False)
    print('\n[CSV]')
    print(f'Original: {CSV_IN}')
    print(f'Cleaned:  {CSV_OUT}')
    print(f'Dropped:  {DROPPED_CSV_OUT}')
    print(f'Input rows:        {len(df):,}')
    print(f'Dropped preprints: {len(dropped):,}')
    print(f'Kept rows:         {len(kept):,}')
    if len(dropped) > 0:
        print('\nExamples dropped from CSV:')
        cols = [c for c in ['record_id', 'source', 'title', 'doi', 'link'] if c in dropped.columns]
        print(dropped[cols].head(10).to_string(index=False))
    return kept

def rebuild_summary(df):
    if df is None or df.empty or 'decision' not in df.columns:
        print('[SKIP] Cannot rebuild summary; cleaned CSV is empty or missing decision.')
        return
    rows = []
    by_decision = df.groupby('decision', dropna=False).size().reset_index(name='n')
    for _, r in by_decision.iterrows():
        rows.append({'grouping': 'decision', 'category': r['decision'], 'subcategory': '', 'n': int(r['n'])})
    if 'source' in df.columns:
        by_source_decision = df.groupby(['source', 'decision'], dropna=False).size().reset_index(name='n')
        for _, r in by_source_decision.iterrows():
            rows.append({'grouping': 'source_decision', 'category': r['source'], 'subcategory': r['decision'], 'n': int(r['n'])})
    summary = pd.DataFrame(rows)
    summary.to_csv(SUMMARY_OUT, index=False)
    print('\n[SUMMARY]')
    print(f'Cleaned summary saved to: {SUMMARY_OUT}')

def main():
    print('=' * 90)
    print('Creating no-preprint versions of screening outputs')
    print('=' * 90)
    clean_jsonl()
    cleaned_df = clean_csv()
    rebuild_summary(cleaned_df)
    print('\nDone. Original files were not modified.')
if __name__ == '__main__':
    main()
