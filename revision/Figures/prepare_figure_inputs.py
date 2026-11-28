from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import re
import unicodedata
import html
import difflib
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path(
    '/Users/huiziyu/Dropbox/CUHK_Research/AIPatientReview/'
    'AIPatientReview_Server/LabelResults/Full'
)
PRIMARY_REL = Path('combined_automatic_manual_extractions/latest/jsonl')
ADDITIONAL_REL = Path(
    'combined_additional_published_replacement_extractions/'
    'combined_20260901_121413/jsonl'
)
FILES = (
    'combined_manifest.jsonl',
    'combined_rq1_rq3.jsonl',
    'combined_rq2.jsonl',
    'combined_rq4.jsonl',
    'combined_rq5_rq6.jsonl',
)
DATED = 'combined_rq4_with_publication_dates.jsonl'
AUDIT_NAME = 'figure_input_audit.csv'
PROVENANCE_NAME = 'figure_input_provenance.csv'
EXCLUSION_AUDIT_NAME = 'figure_exclusion_audit.csv'
SOURCE_MANIFEST_NAME = 'figure_input_sources.json'
WHITELIST_REL = Path('manual_label_generativity/generativity_classification_corpus.csv')
WHITELIST_AUDIT_NAME = 'figure_whitelist_audit.csv'
WHITELIST_COVERAGE_NAME = 'figure_whitelist_coverage.csv'

EXCLUDED = {
    'R000024': {'doi': '10.56294/gr2025113', 'title': 'Artificial Intelligence in Nursing: applications, challenges and future directions'},
    'R000169': {'doi': '10.1093/acamed/wvaf006', 'title': 'Artificial intelligence-assisted shared decision-making training'},
    'R000648': {'doi': '10.3390/ijerph20126176', 'title': 'Medical Interview-Assistance System Using Artificial Intelligence'},
    'R000678': {'doi': '10.1136/bmjopen-2022-065477', 'title': 'Multimodal communication skills training with video analysis'},
    'R000711': {'doi': '10.1016/j.cptl.2022.06.021', 'title': 'Communication training for pharmacy students with standard patients'},
    'R000916': {'doi': '10.58600/eurjther1995', 'title': 'AI in Medical Education Curriculum'},
    'R001245': {'doi': '10.36074/logos-06.02.2026.053', 'title': 'AI and simulation technologies in obstetrics/gynecology training'},
    'R000397': {'doi': '10.3233/SHTI250193', 'title': 'Virtual Reality with Moodle for Training in Telemedicine'},
    'R001044': {'doi': '10.51847/kNshKQSf5t', 'title': 'Enhancing Virtual Medical History Taking'},
    'R001201': {'doi': '10.1186/s12909-026-09327-z', 'title': 'Multi-branch virtual patient system in orthopedic education'},
}


def norm_doi(value: Any) -> str:
    s = str(value or '').strip().lower()
    return re.sub(r'^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)', '', s).rstrip('/. ')


def norm_title(value: Any) -> str:
    value = html.unescape(str(value or '')).casefold()
    value = unicodedata.normalize('NFKD', value)
    value = ''.join(c for c in value if not unicodedata.combining(c))
    return re.sub(r'[^a-z0-9]+', ' ', value).strip()


class CorpusWhitelist:

    def __init__(self, path: Path):
        if not path.is_file():
            raise FileNotFoundError(
                f'Authoritative generativity classification CSV not found: {path}. '
                'Figure generation stopped rather than using a stale or incomplete corpus. '
                'Use --corpus-csv or AIPATIENT_CORPUS_CSV to choose the correct CSV.'
            )
        self.path = path
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        self.rows = []
        self.doi_index = {}
        self.title_index = {}
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'Article', 'DOI'}.issubset(reader.fieldnames or []):
                raise ValueError(f'{path}: CSV must have Article and DOI columns')
            for source_lineno, row in enumerate(reader, 2):
                doi = norm_doi(row.get('DOI'))
                title = norm_title(row.get('Article'))
                if not doi and not title:
                    raise ValueError(f'{path}:{source_lineno}: both DOI and Article empty')
                idx = len(self.rows)
                self.rows.append({
                    'csv_row': source_lineno,
                    'article': (row.get('Article') or '').strip(),
                    'doi': (row.get('DOI') or '').strip(),
                    'reference': (row.get('Reference') or '').strip(),
                    'class': (row.get('Generativity Class') or '').strip(),
                    'title_key': title, 'doi_key': doi,
                })
                for kind, key, index in (('DOI', doi, self.doi_index), ('title', title, self.title_index)):
                    if not key:
                        continue
                    if key in index:
                        raise ValueError(
                            f'{path}: duplicate normalized {kind} at CSV rows '
                            f'{self.rows[index[key]]["csv_row"]} and {source_lineno}; '
                            'ambiguous whitelist would cause double-counting.'
                        )
                    index[key] = idx
        if not self.rows:
            raise ValueError(f'{path}: no usable whitelist articles found')

    def match(self, doi_values: set[str], title_values: set[str]):
        doi_hits = {self.doi_index[d] for d in doi_values if d in self.doi_index}
        title_hits = {self.title_index[t] for t in title_values if t in self.title_index}
        hits = doi_hits | title_hits
        if len(hits) > 1:
            raise ValueError(
                f'Conflicting CSV whitelist identities: DOIs={sorted(doi_values)}, '
                f'titles={sorted(title_values)}, CSV rows='
                f'{sorted(self.rows[i]["csv_row"] for i in hits)}. Manually reconcile before plotting.'
            )
        if not hits:
            return None, 'no_doi_or_title_match', ''
        idx = next(iter(hits))
        entry = self.rows[idx]
        method = 'doi_and_title' if idx in doi_hits and idx in title_hits else (
            'doi' if idx in doi_hits else 'title'
        )
        warning = 'title_match_doi_disagreement' if (
            method == 'title' and doi_values and entry['doi_key'] and
            entry['doi_key'] not in doi_values
        ) else ''
        return idx, method, warning


def payload_of(record: dict[str, Any]) -> dict[str, Any]:
    return record.get('payload') if isinstance(record.get('payload'), dict) else record


def get_info(record: dict[str, Any]) -> tuple[str, str, str]:
    p = payload_of(record)
    article = p.get('article') if isinstance(p.get('article'), dict) else {}
    pid = str(record.get('merge_record_id') or p.get('paper_id') or record.get('paper_id') or '').strip()
    doi = norm_doi(article.get('doi') or p.get('doi'))
    title = norm_title(article.get('title') or p.get('title'))
    return pid, doi, title


def read_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding='utf-8-sig') as inp:
        for line_no, line in enumerate(inp, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Bad JSON in {path}:{line_no}: {exc}') from exc
            if not isinstance(item, dict):
                raise ValueError(f'Expected JSON object in {path}:{line_no}')
            if not get_info(item)[0]:
                raise ValueError(f'Missing paper ID in {path}:{line_no}')
            rows.append(item)
    return rows


def compatible(a: tuple[str, str, str], b: tuple[str, str, str]) -> bool:
    if a[1] and b[1] and a[1] != b[1]:
        return False
    if a[2] and b[2] and a[2] != b[2] and not (a[1] and b[1] and a[1] == b[1]):
        return False
    return True


class IdentityRegistry:

    def __init__(self) -> None:
        self.items: dict[str, tuple[str, str, str]] = {}
        self.dois: dict[str, str] = {}
        self.titles: dict[str, set[str]] = {}
        self.source_ids: dict[tuple[str, str], str] = {}
        self.used_ids: set[str] = set()
        self.all_dois: dict[str, set[str]] = {}
        self.all_titles: dict[str, set[str]] = {}

    def resolve(self, record: dict[str, Any], source: str) -> str:
        info = get_info(record)
        pid, doi, title = info
        matches: list[str] = []
        if doi and doi in self.dois:
            matches.append(self.dois[doi])
        if title:
            for candidate in self.titles.get(title, set()):
                if compatible(info, self.items[candidate]):
                    matches.append(candidate)
        scoped = self.source_ids.get((source, pid))
        if scoped and compatible(info, self.items[scoped]):
            matches.append(scoped)
        if pid in self.items and compatible(info, self.items[pid]):
            matches.append(pid)
        unique = set(matches)
        if len(unique) > 1:
            raise ValueError(f'Ambiguous identity for {pid} DOI={doi} title={title}: {sorted(unique)}')
        if unique:
            canonical = unique.pop()
        elif pid not in self.used_ids:
            canonical = pid
        else:
            sig = '|'.join((pid, doi, title))
            canonical = 'ADD_' + hashlib.sha256(sig.encode()).hexdigest()[:12].upper()
            if canonical in self.used_ids and not compatible(info, self.items[canonical]):
                raise ValueError(f'Hash collision while remapping {pid}')

        if canonical not in self.items:
            self.items[canonical] = info
            self.used_ids.add(canonical)
        else:
            old = self.items[canonical]
            self.items[canonical] = (
                old[0] or pid,
                old[1] or doi,
                old[2] or title,
            )
        if doi:
            old_id = self.dois.get(doi)
            if old_id is not None and old_id != canonical:
                raise ValueError(f'DOI {doi} assigned to multiple papers: {old_id}, {canonical}')
            self.dois[doi] = canonical
        if title:
            self.titles.setdefault(title, set()).add(canonical)
        old_src_id = self.source_ids.get((source, pid))
        if old_src_id is not None and old_src_id != canonical:
            raise ValueError(f'The same source uses {pid} for different papers ({old_src_id}, {canonical})')
        self.source_ids[(source, pid)] = canonical
        if doi:
            self.all_dois.setdefault(canonical, set()).add(doi)
        if title:
            self.all_titles.setdefault(canonical, set()).add(title)
        return canonical


def rewrite_id(record: dict[str, Any], canonical: str) -> dict[str, Any]:
    result = copy.deepcopy(record)
    if 'merge_record_id' in result:
        result['merge_record_id'] = canonical
    if 'paper_id' in result:
        result['paper_id'] = canonical
    p = payload_of(result)
    p['paper_id'] = canonical
    return result


def exclusion_reason(canonical: str, record: dict[str, Any]) -> str:
    pid, doi, title = get_info(record)
    excluded_dois = {norm_doi(v['doi']) for v in EXCLUDED.values()}
    excluded_titles = {norm_title(v['title']) for v in EXCLUDED.values()}
    if canonical in EXCLUDED or pid in EXCLUDED:
        row = EXCLUDED.get(canonical, EXCLUDED.get(pid, {}))
        if not doi or doi == norm_doi(row.get('doi')) or (title and title == norm_title(row.get('title'))):
            return 'original_excluded_id'
    if doi and doi in excluded_dois:
        return 'excluded_doi'
    if title and title in excluded_titles:
        return 'excluded_title'
    return ''


def excluded_article_key(canonical: str, record: dict[str, Any]) -> str:
    pid, doi, title = get_info(record)
    if doi:
        for key, meta in EXCLUDED.items():
            if doi == norm_doi(meta['doi']):
                return key
    if title:
        for key, meta in EXCLUDED.items():
            if title == norm_title(meta['title']):
                return key
    for key in (canonical, pid):
        if key in EXCLUDED and exclusion_reason(canonical, record):
            return key
    return ''


def verify_original_exclusions(data: dict[tuple[str, str], list[dict[str, Any]]]) -> None:
    expected = set(EXCLUDED)
    for filename in FILES:
        seen = {}
        for record in data['primary', filename]:
            pid, doi, _ = get_info(record)
            if pid in EXCLUDED:
                if pid in seen:
                    raise ValueError(f'{filename}: duplicate excluded primary ID {pid}')
                original_doi = norm_doi(EXCLUDED[pid]['doi'])
                if doi and doi != original_doi:
                    raise ValueError(
                        f'{filename}: excluded primary ID {pid} now has DOI {doi}, '
                        f'expected {original_doi}; manual review required'
                    )
                seen[pid] = record
        missing = expected - set(seen)
        if missing:
            raise ValueError(
                f'{filename}: original exclusion validation failed: '
                f'missing {len(missing)} expected IDs {sorted(missing)}. '
                'Source records have changed; review before generating figures.'
            )
        print(f'{filename}: all {len(expected)} original excluded IDs verified in primary source')


def get_paths(root: Path | None = None, additional_dir: Path | None = None) -> tuple[Path, Path, Path]:
    root = Path(root or os.environ.get('AIPATIENT_FULL_ROOT', DEFAULT_ROOT)).expanduser()
    primary = root / PRIMARY_REL
    explicit = additional_dir or os.environ.get('AIPATIENT_ADDITIONAL_JSONL_DIR')
    additional = Path(explicit).expanduser() if explicit else root / ADDITIONAL_REL
    return primary, additional, primary / 'figure_filtered'


def get_corpus_path(root: Path | None = None, corpus_csv: Path | None = None) -> Path:
    chosen = corpus_csv or os.environ.get('AIPATIENT_CORPUS_CSV')
    if chosen:
        return Path(chosen).expanduser().resolve()
    root = Path(root or os.environ.get('AIPATIENT_FULL_ROOT', DEFAULT_ROOT)).expanduser()
    return (root / WHITELIST_REL).resolve()


def prepare(root: Path | None = None, additional_dir: Path | None = None, *,
            allow_missing_additional: bool = False, corpus_csv: Path | None = None) -> Path:
    primary, additional, output = get_paths(root, additional_dir)
    whitelist = CorpusWhitelist(get_corpus_path(root, corpus_csv))
    if not primary.is_dir():
        raise FileNotFoundError(f'Primary JSONL folder not found: {primary}')
    if not additional.is_dir() and not allow_missing_additional:
        raise FileNotFoundError(
            f'Additional JSONL folder not found: {additional}\n'
            'To use another folder, set AIPATIENT_ADDITIONAL_JSONL_DIR or pass '
            '--additional-jsonl-dir to run_all_available.py. '
            'Use --allow-missing-additional ONLY to intentionally use the original data alone.'
        )
    if not all((primary / name).is_file() for name in FILES):
        missing = [name for name in FILES if not (primary / name).is_file()]
        raise FileNotFoundError(f'Primary combined JSONLs missing: {missing} in {primary}')
    additional_files = [name for name in FILES if (additional / name).is_file()]
    if additional.is_dir() and not additional_files:
        raise FileNotFoundError(f'No recognized combined JSONL files found in additional directory: {additional}')
    unexpected = sorted(p.name for p in additional.glob('*.jsonl') if p.name not in (*FILES, DATED)) if additional.is_dir() else []
    if unexpected:
        print(f'NOTE: additional unrecognized JSONLs (not assigned to a figure RQ): {unexpected}')
    print(f'Primary JSONLs:    {primary}')
    print(f'Additional JSONLs: {additional} ({len(additional_files)} recognized RQ files)')
    print(f'Whitelist CSV:     {whitelist.path} ({len(whitelist.rows)} unique articles; SHA256 {whitelist.sha256[:16]}...)')

    data: dict[tuple[str, str], list[dict[str, Any]]] = {}
    registry = IdentityRegistry()
    for source, folder in (('primary', primary), ('additional', additional)):
        for filename in (*FILES, DATED):
            rows = read_lines(folder / filename)
            data[source, filename] = rows
            for row in rows:
                registry.resolve(row, source)

    verify_original_exclusions(data)
    output.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    exclusion_audit: list[dict[str, Any]] = []
    whitelist_audit: list[dict[str, Any]] = []
    corpus_identities: dict[int, str] = {}
    covered_corpus: set[int] = set()
    resolved = {name: [] for name in (*FILES, DATED)}
    for filename in FILES:
        entries: OrderedDict[str, tuple[dict[str, Any], str, str]] = OrderedDict()
        primary_count = len(data['primary', filename])
        additional_count = len(data['additional', filename])
        for source in ('primary', 'additional'):
            seen_in_source = set()
            for original in data[source, filename]:
                canonical = registry.resolve(original, source)
                if canonical in seen_in_source:
                    raise ValueError(f'Duplicate article {canonical} in {source}/{filename}')
                seen_in_source.add(canonical)
                entries[canonical] = (rewrite_id(original, canonical), source, get_info(original)[0])
        retained = 0
        exclusions = []
        source_stats = Counter()
        new_additions = 0
        replaced = 0
        not_in_corpus = 0
        matched_by_title = 0
        matched_by_doi = 0
        primary_ids = {registry.resolve(r, 'primary') for r in data['primary', filename]}
        lines = []
        for canonical, (record, source, original_id) in entries.items():
            doi_values = set(registry.all_dois.get(canonical, set()))
            title_values = set(registry.all_titles.get(canonical, set()))
            row_doi, row_title = get_info(record)[1:]
            if row_doi:
                doi_values.add(row_doi)
            if row_title:
                title_values.add(row_title)
            csv_idx, match_method, match_warning = whitelist.match(doi_values, title_values)
            old_exclusion = exclusion_reason(canonical, record)
            why = old_exclusion or ('' if csv_idx is not None else 'not_in_generativity_classification_corpus')
            if why:
                exclusions.append(canonical)
                if not old_exclusion:
                    not_in_corpus += 1
            else:
                if csv_idx in corpus_identities and corpus_identities[csv_idx] != canonical:
                    raise ValueError(
                        f'Duplicate extracted articles match whitelist CSV row '
                        f'{whitelist.rows[csv_idx]["csv_row"]}: '
                        f'{corpus_identities[csv_idx]} and {canonical}'
                    )
                corpus_identities[csv_idx] = canonical
                covered_corpus.add(csv_idx)
                matched_by_title += int(match_method == 'title')
                matched_by_doi += int(match_method in ('doi', 'doi_and_title'))
                retained += 1
                source_stats[source] += 1
                if source == 'additional':
                    if canonical in primary_ids:
                        replaced += 1
                    else:
                        new_additions += 1
                lines.append(json.dumps(record, ensure_ascii=False))
            csv_entry = whitelist.rows[csv_idx] if csv_idx is not None else None
            suggested_csv = None
            suggested_score = 0.0
            if csv_idx is None and title_values:
                for alt in whitelist.rows:
                    score = max(
                        difflib.SequenceMatcher(None, title, alt['title_key']).ratio()
                        for title in title_values
                    )
                    if score > suggested_score:
                        suggested_csv, suggested_score = alt, score
            whitelist_audit.append({
                'filename': filename, 'canonical_paper_id': canonical,
                'original_paper_id': original_id, 'selected_source': source,
                'status': 'EXCLUDED' if why else 'INCLUDED',
                'reason': why or 'listed_in_corpus',
                'match_method': match_method,
                'match_warning': match_warning,
                'jsonl_doi': row_doi, 'jsonl_title_normalized': row_title,
                'whitelist_csv_row': csv_entry['csv_row'] if csv_entry else '',
                'whitelist_reference': csv_entry['reference'] if csv_entry else '',
                'whitelist_article': csv_entry['article'] if csv_entry else '',
                'whitelist_doi': csv_entry['doi'] if csv_entry else '',
                'whitelist_class': csv_entry['class'] if csv_entry else '',
                'closest_title_candidate': (suggested_csv['article'] if suggested_csv and suggested_score >= 0.75 else ''),
                'closest_title_similarity': (f'{suggested_score:.3f}' if suggested_csv and suggested_score >= 0.75 else ''),
            })
            provenance.append({
                'filename': filename, 'canonical_paper_id': canonical,
                'original_paper_id': original_id, 'selected_source': source,
                'appeared_in_primary': int(canonical in primary_ids),
                'status': 'excluded' if why else 'retained',
                'exclusion_reason': why,
                'doi': get_info(record)[1],
                'title_normalized': get_info(record)[2],
                'whitelist_match_method': match_method,
                'whitelist_reference': csv_entry['reference'] if csv_entry else '',
                'whitelist_class': csv_entry['class'] if csv_entry else '',
                'whitelist_csv_row': csv_entry['csv_row'] if csv_entry else '',
            })
        (output / filename).write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
        resolved[filename] = [json.loads(x) for x in lines]
        leaked = [get_info(r)[0] for r in resolved[filename]
                  if exclusion_reason(get_info(r)[0], r)]
        if leaked:
            raise ValueError(f'{filename}: excluded articles survived filtering: {leaked}')
        for rec in resolved[filename]:
            cid = get_info(rec)[0]
            csv_idx, _, _ = whitelist.match(
                registry.all_dois.get(cid, set()), registry.all_titles.get(cid, set())
            )
            if csv_idx is None:
                raise AssertionError(f'{filename}: non-whitelisted article leaked: {cid}')
        for excluded_id in EXCLUDED:
            source_matches = {}
            for source in ('primary', 'additional'):
                source_matches[source] = sum(
                    excluded_article_key(registry.resolve(r, source), r) == excluded_id
                    for r in data[source, filename]
                )
            removed_matches = sum(
                excluded_article_key(cid, r) == excluded_id
                for cid, (r, _, _) in entries.items()
            )
            survived_matches = sum(
                excluded_article_key(get_info(r)[0], r) == excluded_id
                for r in resolved[filename]
            )
            if source_matches['primary'] != 1 or removed_matches != 1 or survived_matches:
                raise ValueError(
                    f'{filename}: exclusion audit failed for {excluded_id}: '
                    f'primary={source_matches["primary"]}, '
                    f'merged_excluded={removed_matches}, filtered={survived_matches}'
                )
            exclusion_audit.append({
                'filename': filename,
                'excluded_original_id': excluded_id,
                'excluded_doi': EXCLUDED[excluded_id]['doi'],
                'primary_source_matches': source_matches['primary'],
                'additional_source_matches': source_matches['additional'],
                'removed_from_merged_input': removed_matches,
                'retained_in_figure_input': survived_matches,
                'status': 'PASS',
            })
        summaries.append({
            'filename': filename,
            'primary_records': primary_count,
            'additional_records': additional_count,
            'additional_only_included': new_additions,
            'additional_replaced_primary': replaced,
            'before': len(entries), 'excluded': len(exclusions),
            'not_in_corpus_removed': not_in_corpus,
            'matched_by_title_only': matched_by_title,
            'matched_by_doi': matched_by_doi,
            'after': retained, 'retained_from_primary': source_stats['primary'],
            'retained_from_additional': source_stats['additional'],
            'excluded_ids': ';'.join(sorted(exclusions)),
            'sha256_filtered': hashlib.sha256((output / filename).read_bytes()).hexdigest(),
        })
        print(f'{filename}: primary={primary_count}, additional={additional_count}, '
              f'replaced={replaced}, new={new_additions}, excluded={len(exclusions)} '
              f'(not_in_CSV={not_in_corpus}), retained={retained}')

    if data['primary', DATED] or data['additional', DATED]:
        dated_by_id = {}
        for source in ('primary', 'additional'):
            for row in data[source, DATED]:
                cid = registry.resolve(row, source)
                dated_by_id[cid] = rewrite_id(row, cid)
        output_rows = []
        for base in resolved['combined_rq4.jsonl']:
            cid = get_info(base)[0]
            enriched = dated_by_id.get(cid)
            if enriched:
                bp = payload_of(base)
                ep = payload_of(enriched)
                ba = bp.setdefault('article', {})
                ea = ep.get('article') if isinstance(ep.get('article'), dict) else {}
                for field in ('publication_year_exact', 'publication_year', 'publication_date', 'publication_date_exact'):
                    if ba.get(field) in (None, '') and ea.get(field) not in (None, ''):
                        ba[field] = ea[field]
            output_rows.append(json.dumps(base, ensure_ascii=False))
        (output / DATED).write_text('\n'.join(output_rows) + ('\n' if output_rows else ''), encoding='utf-8')
        print(f'{DATED}: {len(output_rows)} retained (preserved publication-date enrichment)')
    else:
        (output / DATED).unlink(missing_ok=True)

    with (output / WHITELIST_COVERAGE_NAME).open('w', newline='', encoding='utf-8') as f:
        fields = ['csv_row', 'reference', 'article', 'doi', 'class', 'found_in_figure_inputs', 'canonical_paper_id']
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for i, row in enumerate(whitelist.rows):
            w.writerow({k: row[k] for k in ('csv_row', 'reference', 'article', 'doi', 'class')} | {
                'found_in_figure_inputs': int(i in covered_corpus),
                'canonical_paper_id': corpus_identities.get(i, ''),
            })
    with (output / WHITELIST_AUDIT_NAME).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(whitelist_audit[0])); w.writeheader(); w.writerows(whitelist_audit)
    if summaries:
        with (output / AUDIT_NAME).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(summaries[0])); w.writeheader(); w.writerows(summaries)
    with (output / PROVENANCE_NAME).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(provenance[0])); w.writeheader(); w.writerows(provenance)
    with (output / EXCLUSION_AUDIT_NAME).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(exclusion_audit[0])); w.writeheader(); w.writerows(exclusion_audit)
    (output / SOURCE_MANIFEST_NAME).write_text(json.dumps({
        'primary_jsonl_directory': str(primary.resolve()),
        'additional_jsonl_directory': str(additional.resolve()),
        'allow_missing_additional': bool(allow_missing_additional),
        'recognized_additional_files': additional_files,
        'exclusion_ids': sorted(EXCLUDED),
        'whitelist_csv': str(whitelist.path.resolve()),
        'whitelist_sha256': whitelist.sha256,
        'whitelist_article_count': len(whitelist.rows),
        'whitelist_articles_found': len(covered_corpus),
    }, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'Figure input audit: {output / AUDIT_NAME}')
    print(f'Article provenance:  {output / PROVENANCE_NAME}')
    print(f'Exclusion audit:     {output / EXCLUSION_AUDIT_NAME} (10 required exclusions verified per RQ)')
    print(f'Whitelist audit:     {output / WHITELIST_AUDIT_NAME}')
    print(f'Whitelist coverage:  {output / WHITELIST_COVERAGE_NAME} ({len(covered_corpus)}/{len(whitelist.rows)} found in JSONLs)')
    return output


def ensure_prepared(root: Path | None = None) -> Path:
    primary, additional, output = get_paths(root)
    audit = output / AUDIT_NAME
    corpus_path = get_corpus_path(root)
    whitelist = CorpusWhitelist(corpus_path)
    manifest = output / SOURCE_MANIFEST_NAME
    allow_missing = os.environ.get('AIPATIENT_ALLOW_MISSING_ADDITIONAL') == '1'
    same_sources = False
    if manifest.is_file():
        try:
            old = json.loads(manifest.read_text(encoding='utf-8'))
            same_sources = (
                old.get('primary_jsonl_directory') == str(primary.resolve())
                and old.get('additional_jsonl_directory') == str(additional.resolve())
                and old.get('allow_missing_additional') == allow_missing
                and old.get('whitelist_csv') == str(corpus_path.resolve())
                and old.get('whitelist_sha256') == whitelist.sha256
            )
        except (ValueError, OSError):
            pass
    sources = [primary / name for name in (*FILES, DATED)] + [additional / name for name in (*FILES, DATED)]
    if not audit.is_file() or not (output / EXCLUSION_AUDIT_NAME).is_file() or not (output / WHITELIST_AUDIT_NAME).is_file() or not same_sources or any(
        src.is_file() and src.stat().st_mtime_ns > audit.stat().st_mtime_ns
        for src in sources
    ) or not all((output / name).is_file() for name in FILES):
        return prepare(root, allow_missing_additional=allow_missing)
    if not additional.is_dir() and not allow_missing:
        raise FileNotFoundError(f'Additional JSONL folder not found: {additional}')
    return output


def main() -> None:
    import argparse
    p = argparse.ArgumentParser(description="Prepare all figure JSONLs from BOTH extraction runs, without editing raw data.\n\nSource priority:\n    1. combined_automatic_manual_extractions/latest/jsonl (primary)\n    2. combined_additional_published_replacement_extractions/\n       combined_20260901_121413/jsonl (additional/replacement; takes precedence\n       if the same article is extracted by both runs)\n\nMatches articles by DOI, then compatible exact normalized title, then paper ID.\nAn article receives one stable paper ID across the five RQ files. Paper-ID\ncollisions between *different* articles are assigned a distinct ADD_ ID rather\nthan erroneously merging unrelated papers. Exclusions are applied to both\nsources. Outputs, an article-level provenance audit, and a summary CSV are\nwritten ONLY to the primary folder's jsonl/figure_filtered directory.\n")
    p.add_argument('--root', type=Path, default=None)
    p.add_argument('--additional-jsonl-dir', type=Path, default=None)
    p.add_argument('--corpus-csv', type=Path, default=None, help='Authoritative 147-article classification CSV (default: manual_label_generativity/generativity_classification_corpus.csv)')
    p.add_argument('--allow-missing-additional', action='store_true')
    opts = p.parse_args()
    prepare(opts.root, opts.additional_jsonl_dir, allow_missing_additional=opts.allow_missing_additional, corpus_csv=opts.corpus_csv)


if __name__ == '__main__':
    main()
