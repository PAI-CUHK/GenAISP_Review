from __future__ import annotations
from workflow_paths import SCREEN_DIR
import json
import re
import string
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd
OUTDIR = SCREEN_DIR
CSV_IN_CANDIDATES = [OUTDIR / 'screening_results_no_preprints.csv', OUTDIR / 'screening_results.csv']
JSONL_IN_CANDIDATES = [OUTDIR / 'screening_results_no_preprints.jsonl', OUTDIR / 'screening_results.jsonl']
CSV_OUT = OUTDIR / 'screening_results_no_preprints_title_dedup.csv'
JSONL_OUT = OUTDIR / 'screening_results_no_preprints_title_dedup.jsonl'
DUP_AUDIT_CSV = OUTDIR / 'screening_results_title_duplicate_audit.csv'
DUP_AUDIT_JSONL = OUTDIR / 'screening_results_title_duplicate_audit.jsonl'
SUMMARY_OUT = OUTDIR / 'screening_summary_counts_no_preprints_title_dedup.csv'
FUZZY_TITLE_THRESHOLD = 95
ENABLE_BLOCKED_FUZZY = True
SOURCE_PRIORITY = {'pubmed': 1, 'scopus': 2, 'web of science': 3, 'wos': 3, 'springer': 4, 'springer nature': 4, 'openalex': 5, 'arxiv': 9, 'medrxiv': 9, 'osf': 9}
try:
    from rapidfuzz import fuzz
    HAVE_RAPIDFUZZ = True
except Exception:
    fuzz = None
    HAVE_RAPIDFUZZ = False

def pick_existing(candidates: List[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError('None of these input files exist:\n' + '\n'.join((str(p) for p in candidates)))

def safe_str(x: Any) -> str:
    if x is None:
        return ''
    try:
        if pd.isna(x):
            return ''
    except Exception:
        pass
    return str(x)

def normalize_title(title: Any) -> str:
    s = safe_str(title).strip().lower()
    s = s.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'").replace('‐', '-').replace('‑', '-').replace('‒', '-').replace('–', '-').replace('—', '-')
    s = re.sub('^\\s*\\[(html|pdf|citation|full text)\\]\\s*', '', s)
    s = s.translate(str.maketrans({c: ' ' for c in string.punctuation}))
    s = re.sub('\\s+', ' ', s).strip()
    return s

def title_block_key(norm_title: str) -> str:
    if not norm_title:
        return ''
    tokens = norm_title.split()
    first_token = tokens[0] if tokens else ''
    prefix = norm_title[:8]
    return f'{first_token}||{prefix}'

def fuzzy_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if HAVE_RAPIDFUZZ:
        return float(fuzz.token_sort_ratio(a, b))
    return 100.0 * SequenceMatcher(None, a, b).ratio()

def is_preprint_like(row: pd.Series) -> bool:
    text = ' '.join([safe_str(row.get('source', '')), safe_str(row.get('doi', '')), safe_str(row.get('link', ''))]).lower()
    return any((x in text for x in ['arxiv', 'medrxiv', 'biorxiv', 'osf', 'preprint']))

def source_rank(source: Any) -> int:
    s = safe_str(source).strip().lower()
    return SOURCE_PRIORITY.get(s, 50)

def has_doi(row: pd.Series) -> int:
    doi = safe_str(row.get('doi', '')).strip()
    return int(bool(doi))

def summary_length(row: pd.Series) -> int:
    return len(safe_str(row.get('summary', '')))

def choose_keep_row(df_group: pd.DataFrame) -> int:
    tmp = df_group.copy()
    tmp['_preprint_rank'] = tmp.apply(lambda r: 1 if is_preprint_like(r) else 0, axis=1)
    tmp['_source_rank'] = tmp['source'].apply(source_rank) if 'source' in tmp.columns else 50
    tmp['_has_doi_rank'] = tmp.apply(has_doi, axis=1)
    tmp['_summary_len'] = tmp.apply(summary_length, axis=1)
    tmp = tmp.sort_values(by=['_preprint_rank', '_source_rank', '_has_doi_rank', '_summary_len', '_original_row_order'], ascending=[True, True, False, False, True], kind='stable')
    return tmp.index[0]

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, 'r', encoding='utf-8') as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                obj['_jsonl_line_no'] = line_no
                rows.append(obj)
            except Exception as e:
                print(f'[WARN] Failed to parse JSONL line {line_no}: {e}')
    return rows

def flatten_jsonl_record(obj: Dict[str, Any]) -> Dict[str, Any]:
    scr = obj.get('screening', {}) if isinstance(obj.get('screening'), dict) else {}
    return {'record_id': obj.get('record_id', ''), 'source': obj.get('source', ''), 'title': obj.get('title', ''), 'authors': obj.get('authors', ''), 'published': obj.get('published', ''), 'doi': obj.get('doi', ''), 'link': obj.get('link', ''), 'summary': obj.get('summary', ''), 'decision': scr.get('decision', obj.get('decision', '')), '_raw_json': obj, '_jsonl_line_no': obj.get('_jsonl_line_no', None)}

def load_inputs() -> Tuple[pd.DataFrame, List[Dict[str, Any]], Path, Path]:
    csv_path = pick_existing(CSV_IN_CANDIDATES)
    jsonl_path = pick_existing(JSONL_IN_CANDIDATES)
    df_csv = pd.read_csv(csv_path, low_memory=False)
    for c in ['record_id', 'source', 'title', 'authors', 'published', 'doi', 'link', 'summary']:
        if c not in df_csv.columns:
            df_csv[c] = ''
    raw_jsonl = load_jsonl(jsonl_path)
    print(f'[INFO] CSV input:   {csv_path}')
    print(f'[INFO] JSONL input: {jsonl_path}')
    print(f'[INFO] CSV rows:    {len(df_csv):,}')
    print(f'[INFO] JSONL rows:  {len(raw_jsonl):,}')
    return (df_csv, raw_jsonl, csv_path, jsonl_path)

class UnionFind:

    def __init__(self, items: List[int]):
        self.parent = {x: x for x in items}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        ra, rb = (self.find(a), self.find(b))
        if ra != rb:
            self.parent[rb] = ra

def build_duplicate_groups(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df['_original_row_order'] = range(len(df))
    df['title_norm'] = df['title'].apply(normalize_title)
    df['title_block'] = df['title_norm'].apply(title_block_key)
    valid = df[df['title_norm'].str.len() > 0].copy()
    uf = UnionFind(valid.index.tolist())
    pair_rows = []
    print('[INFO] Detecting exact normalized-title duplicates...')
    for norm_title, g in valid.groupby('title_norm', dropna=False):
        idxs = g.index.tolist()
        if len(idxs) <= 1:
            continue
        base_idx = idxs[0]
        for other_idx in idxs[1:]:
            uf.union(base_idx, other_idx)
            pair_rows.append({'match_type': 'exact_normalized_title', 'record_id_1': df.loc[base_idx, 'record_id'], 'record_id_2': df.loc[other_idx, 'record_id'], 'title_1': df.loc[base_idx, 'title'], 'title_2': df.loc[other_idx, 'title'], 'title_norm_1': df.loc[base_idx, 'title_norm'], 'title_norm_2': df.loc[other_idx, 'title_norm'], 'similarity': 100.0})
    if ENABLE_BLOCKED_FUZZY:
        print(f'[INFO] Detecting fuzzy title duplicates at threshold >= {FUZZY_TITLE_THRESHOLD}...')
        print(f"[INFO] Fuzzy matcher: {('rapidfuzz' if HAVE_RAPIDFUZZ else 'difflib SequenceMatcher')}")
        for block, g in valid.groupby('title_block', dropna=False):
            idxs = g.index.tolist()
            if len(idxs) <= 1:
                continue
            if len(idxs) > 5000:
                print(f'[WARN] Skipping very large fuzzy block {block!r} with {len(idxs):,} records.')
                continue
            for i in range(len(idxs)):
                idx_i = idxs[i]
                title_i = df.loc[idx_i, 'title_norm']
                for j in range(i + 1, len(idxs)):
                    idx_j = idxs[j]
                    title_j = df.loc[idx_j, 'title_norm']
                    if title_i == title_j:
                        continue
                    score = fuzzy_score(title_i, title_j)
                    if score >= FUZZY_TITLE_THRESHOLD:
                        uf.union(idx_i, idx_j)
                        pair_rows.append({'match_type': 'fuzzy_title', 'record_id_1': df.loc[idx_i, 'record_id'], 'record_id_2': df.loc[idx_j, 'record_id'], 'title_1': df.loc[idx_i, 'title'], 'title_2': df.loc[idx_j, 'title'], 'title_norm_1': title_i, 'title_norm_2': title_j, 'similarity': score})
    group_root_to_id = {}
    group_ids = []
    for idx in df.index:
        if idx not in uf.parent:
            group_ids.append(f'unique_{idx}')
            continue
        root = uf.find(idx)
        if root not in group_root_to_id:
            group_root_to_id[root] = f'dup_group_{len(group_root_to_id) + 1:06d}'
        group_ids.append(group_root_to_id[root])
    df['title_duplicate_group_id'] = group_ids
    group_sizes = df.groupby('title_duplicate_group_id').size().rename('title_duplicate_group_size')
    df = df.merge(group_sizes, left_on='title_duplicate_group_id', right_index=True, how='left')
    pair_audit = pd.DataFrame(pair_rows)
    return (df, pair_audit)

def deduplicate_df(df: pd.DataFrame, pair_audit: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    keep_indices = []
    audit_rows = []
    for group_id, g in df.groupby('title_duplicate_group_id', sort=False):
        if len(g) == 1:
            keep_idx = g.index[0]
        else:
            keep_idx = choose_keep_row(g)
        keep_indices.append(keep_idx)
        keep_row = df.loc[keep_idx]
        for idx, row in g.iterrows():
            action = 'keep' if idx == keep_idx else 'drop'
            audit_rows.append({'title_duplicate_group_id': group_id, 'title_duplicate_group_size': int(len(g)), 'action': action, 'kept_record_id': keep_row.get('record_id', ''), 'kept_source': keep_row.get('source', ''), 'kept_title': keep_row.get('title', ''), 'record_id': row.get('record_id', ''), 'source': row.get('source', ''), 'title': row.get('title', ''), 'title_norm': row.get('title_norm', ''), 'published': row.get('published', ''), 'doi': row.get('doi', ''), 'link': row.get('link', ''), 'decision': row.get('decision', ''), 'drop_reason': 'duplicate_title_exact_or_fuzzy' if action == 'drop' else 'selected_preferred_record', 'source_priority_rank': source_rank(row.get('source', '')), 'is_preprint_like': is_preprint_like(row), 'summary_length': summary_length(row), '_original_row_order': row.get('_original_row_order', '')})
    dedup = df.loc[keep_indices].copy()
    dedup = dedup.sort_values('_original_row_order', kind='stable').copy()
    audit = pd.DataFrame(audit_rows)
    if not pair_audit.empty:
        pair_audit = pair_audit.copy()
    return (dedup, audit)

def build_jsonl_from_dedup(dedup_df: pd.DataFrame, raw_jsonl: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    raw_by_record_id = {}
    for obj in raw_jsonl:
        rid = safe_str(obj.get('record_id'))
        if rid:
            raw_by_record_id[rid] = obj
    out = []
    for _, row in dedup_df.iterrows():
        rid = safe_str(row.get('record_id', ''))
        obj = raw_by_record_id.get(rid)
        if obj is not None:
            obj = dict(obj)
            obj.pop('_jsonl_line_no', None)
            obj['title_duplicate_group_id'] = row.get('title_duplicate_group_id', '')
            obj['title_duplicate_group_size'] = int(row.get('title_duplicate_group_size', 1))
            out.append(obj)
        else:
            clean = row.drop(labels=[c for c in row.index if str(c).startswith('_')], errors='ignore').to_dict()
            out.append(clean)
    return out

def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        for obj in rows:
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')

def rebuild_summary(df: pd.DataFrame) -> None:
    rows = []
    if 'decision' in df.columns:
        for dec, n in df['decision'].value_counts(dropna=False).items():
            rows.append({'grouping': 'decision', 'category': dec, 'subcategory': '', 'n': int(n)})
    if 'source' in df.columns and 'decision' in df.columns:
        by_source_decision = df.groupby(['source', 'decision'], dropna=False).size().reset_index(name='n')
        for _, r in by_source_decision.iterrows():
            rows.append({'grouping': 'source_decision', 'category': r['source'], 'subcategory': r['decision'], 'n': int(r['n'])})
    rows.extend([{'grouping': 'dedup_qc', 'category': 'n_records_after_title_dedup', 'subcategory': '', 'n': int(len(df))}])
    pd.DataFrame(rows).to_csv(SUMMARY_OUT, index=False)

def main():
    print('=' * 100)
    print('Title-based exact + fuzzy deduplication for screening results')
    print('=' * 100)
    df_csv, raw_jsonl, csv_path, jsonl_path = load_inputs()
    df_csv = df_csv.copy()
    df_csv['_original_row_order'] = range(len(df_csv))
    print('[INFO] Normalizing titles: lower-case first, punctuation stripped, whitespace collapsed.')
    grouped_df, pair_audit = build_duplicate_groups(df_csv)
    n_before = len(grouped_df)
    dedup_df, duplicate_audit = deduplicate_df(grouped_df, pair_audit)
    n_after = len(dedup_df)
    n_dropped = n_before - n_after
    helper_cols_to_drop = [c for c in dedup_df.columns if str(c).startswith('_') or c in {'title_block'}]
    dedup_csv = dedup_df.drop(columns=helper_cols_to_drop, errors='ignore').copy()
    dedup_csv.to_csv(CSV_OUT, index=False)
    jsonl_out_rows = build_jsonl_from_dedup(dedup_df, raw_jsonl)
    write_jsonl(JSONL_OUT, jsonl_out_rows)
    duplicate_audit = duplicate_audit.sort_values(['title_duplicate_group_size', 'title_duplicate_group_id', 'action', '_original_row_order'], ascending=[False, True, False, True], kind='stable')
    duplicate_audit.to_csv(DUP_AUDIT_CSV, index=False)
    write_jsonl(DUP_AUDIT_JSONL, duplicate_audit.to_dict('records'))
    rebuild_summary(dedup_csv)
    print('\n' + '=' * 100)
    print('DONE')
    print('=' * 100)
    print(f'Input CSV:                       {csv_path}')
    print(f'Input JSONL:                     {jsonl_path}')
    print(f'Output dedup CSV:                {CSV_OUT}')
    print(f'Output dedup JSONL:              {JSONL_OUT}')
    print(f'Duplicate audit CSV:             {DUP_AUDIT_CSV}')
    print(f'Duplicate audit JSONL:           {DUP_AUDIT_JSONL}')
    print(f'Dedup summary:                   {SUMMARY_OUT}')
    print(f'Rows before:                     {n_before:,}')
    print(f'Rows after:                      {n_after:,}')
    print(f'Rows dropped as duplicate title: {n_dropped:,}')
    print(f'Pairwise duplicate links found:  {len(pair_audit):,}')
    if n_dropped > 0:
        print('\nTop duplicate groups:')
        cols = ['title_duplicate_group_id', 'title_duplicate_group_size', 'action', 'record_id', 'source', 'title', 'doi', 'link', 'drop_reason']
        print(duplicate_audit[cols].head(40).to_string(index=False))
    print('\nTip: Manually inspect the audit file before using the deduplicated output for final analysis.')
if __name__ == '__main__':
    main()
