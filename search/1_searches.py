from __future__ import annotations
from workflow_paths import SEARCH_DIR
import argparse
import csv
import json
import os
import re
import time
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote
import requests
try:
    import feedparser
except ImportError:
    feedparser = None
try:
    import pandas as pd
except ImportError:
    pd = None
try:
    from Bio import Entrez
except ImportError:
    Entrez = None
try:
    from springernature_api_client.openaccess import OpenAccessAPI
except ImportError:
    OpenAccessAPI = None
try:
    import clarivate.wos_starter.client
    from clarivate.wos_starter.client.rest import ApiException
except ImportError:
    clarivate = None
    ApiException = Exception
START_DATE = '2016-01-01'
END_DATE = '2026-06-01'
PATIENT_TERMS = ['simulated patient', 'simulated patients', 'virtual patient', 'virtual patients', 'standardized patient', 'standardized patients', 'standardised patient', 'standardised patients', 'synthetic patient', 'synthetic patients', 'digital patient', 'digital patients', 'AI patient', 'AI patients', 'patient simulation', 'clinical simulation', 'medical simulation', 'virtual clinical encounter', 'simulated clinical encounter', 'role-play patient', 'role play patient', 'patient roleplay', 'patient role-play', 'patient chatbot', 'patient chatbots', 'conversational patient agent', 'virtual patient agent', 'patient avatar', 'patient avatars']
AI_TERMS = ['artificial intelligence', 'AI', 'machine learning', 'deep learning', 'natural language processing', 'NLP', 'chatbot', 'chatbots', 'conversational agent', 'conversational agents', 'dialogue system', 'dialogue systems', 'dialog system', 'dialog systems', 'large language model', 'large language models', 'LLM', 'LLMs', 'generative AI', 'generative artificial intelligence', 'ChatGPT', 'GPT', 'GPT-3', 'GPT-4', 'GPT-4o', 'Claude', 'Gemini', 'Llama', 'Mistral', 'Qwen', 'DeepSeek', 'Med-PaLM']
CONTEXT_TERMS = ['medical education', 'clinical education', 'health professions education', 'nursing education', 'medical training', 'clinical training', 'communication skills', 'diagnostic reasoning', 'clinical reasoning', 'history taking', 'patient interview', 'consultation skills', 'empathy', 'feedback', 'assessment', 'evaluation', 'healthcare', 'health care', 'clinical', 'medicine', 'biomedical']
HIGH_YIELD_PATIENT_TERMS = ['simulated patient', 'virtual patient', 'standardized patient', 'standardised patient', 'patient chatbot', 'patient avatar', 'patient simulation', 'clinical simulation', 'medical simulation', 'AI patient']
HIGH_YIELD_AI_TERMS = ['large language model', 'LLM', 'generative AI', 'ChatGPT', 'artificial intelligence', 'machine learning', 'chatbot', 'conversational agent']
HIGH_YIELD_CONTEXT_TERMS = ['medical education', 'clinical education', 'clinical training', 'healthcare', 'medicine']
KNOWN_ARXIV_IDS = ['2409.18924']
KNOWN_TITLES = ['Simulated patient systems powered by large language model-based AI agents offer potential for transforming medical education']

def clean_text(x: Any) -> str:
    if x is None:
        return ''
    if isinstance(x, list):
        return ' '.join((clean_text(v) for v in x))
    return re.sub('\\s+', ' ', str(x)).strip()

def lower_text(x: Any) -> str:
    return clean_text(x).lower()

def in_date_range(date_value: Any, start_date: str=START_DATE, end_date: str=END_DATE) -> bool:
    if not date_value:
        return True
    s = str(date_value).strip()[:10]
    if not s:
        return True
    try:
        d = datetime.strptime(s, '%Y-%m-%d')
        start = datetime.strptime(start_date, '%Y-%m-%d')
        end = datetime.strptime(end_date, '%Y-%m-%d')
        return start <= d <= end
    except Exception:
        return True

def contains_any(text: str, terms: Iterable[str]) -> bool:
    t = lower_text(text)
    return any((term.lower() in t for term in terms))

def passes_three_group_filter(title: Any, abstract: Any='', extra: Any='') -> bool:
    text = f'{clean_text(title)} {clean_text(abstract)} {clean_text(extra)}'
    return contains_any(text, PATIENT_TERMS) and contains_any(text, AI_TERMS) and contains_any(text, CONTEXT_TERMS)

def quote_term_for_query(term: str) -> str:
    term = term.strip()
    if ' ' in term or '-' in term:
        return f'"{term}"'
    return term

def boolean_group(terms: List[str]) -> str:
    return '(' + ' OR '.join((quote_term_for_query(t) for t in terms)) + ')'

def pubmed_group(terms: List[str], field: str='All Fields') -> str:
    parts = []
    for t in terms:
        if ' ' in t or '-' in t:
            parts.append(f'"{t}"[{field}]')
        else:
            parts.append(f'{t}[{field}]')
    return '(' + ' OR '.join(parts) + ')'

def normalize_doi(doi: Any) -> str:
    s = lower_text(doi)
    s = s.replace('https://doi.org/', '').replace('http://doi.org/', '')
    return s.strip()

def result_record(source: str, title: Any='', authors: Any='', published: Any='', summary: Any='', link: Any='', doi: Any='', **extra) -> Dict[str, Any]:
    rec = {'source': source, 'title': clean_text(title), 'authors': authors, 'published': clean_text(published), 'summary': clean_text(summary), 'doi': clean_text(doi), 'link': clean_text(link)}
    rec.update(extra)
    return rec

def deduplicate(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    unique = []
    for item in results:
        doi = normalize_doi(item.get('doi', ''))
        link = lower_text(item.get('link', ''))
        title = lower_text(item.get('title', ''))
        if doi:
            key = ('doi', doi)
        elif link:
            key = ('link', link)
        else:
            key = ('title', title)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique

def save_results(filename: str | Path, results: Any) -> None:
    if results is None:
        results = []
    if hasattr(results, 'to_dict'):
        results = results.to_dict(orient='records')
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

def save_results_csv(filename: str | Path, results: Any) -> None:
    if results is None:
        results = []
    if hasattr(results, 'empty'):
        if results.empty:
            Path(filename).write_text('', encoding='utf-8')
            return
        results = results.to_dict(orient='records')
    if not results:
        Path(filename).write_text('', encoding='utf-8')
        return
    keys = sorted(set().union(*(r.keys() for r in results)))
    preferred = ['source', 'title', 'authors', 'published', 'summary', 'doi', 'link']
    keys = preferred + [k for k in keys if k not in preferred]
    with open(filename, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

def _arxiv_entry_to_record(entry) -> Dict[str, Any]:
    authors = [a.name for a in getattr(entry, 'authors', [])] if getattr(entry, 'authors', None) else []
    return result_record('arXiv', title=getattr(entry, 'title', ''), authors=authors, published=getattr(entry, 'published', ''), summary=getattr(entry, 'summary', ''), link=getattr(entry, 'link', ''), arxiv_id=getattr(entry, 'id', ''))

def _fetch_arxiv_query(query: str, start_date: str, end_date: str, max_total: int=10000, max_per_request: int=2000) -> List[Dict[str, Any]]:
    if feedparser is None:
        print('⚠️ feedparser not installed; skipping arXiv query.')
        return []
    base_url = 'http://export.arxiv.org/api/query?'
    query_encoded = quote(query)
    results = []
    start = 0
    while start < max_total:
        url = f'{base_url}search_query={query_encoded}&start={start}&max_results={max_per_request}&sortBy=submittedDate&sortOrder=descending'
        print(f'🔍 Fetching arXiv records {start} to {start + max_per_request} ...')
        print(f"   query={query[:220]}{('...' if len(query) > 220 else '')}")
        feed = feedparser.parse(url)
        entries = feed.entries
        print(f'   Fetched {len(entries)} entries')
        if not entries:
            break
        for entry in entries:
            try:
                rec = _arxiv_entry_to_record(entry)
                if not in_date_range(rec.get('published', '')[:10], start_date, end_date):
                    continue
                if passes_three_group_filter(rec['title'], rec['summary']):
                    results.append(rec)
            except Exception as e:
                print(f'⚠️ Error processing arXiv entry: {e}')
        if len(entries) < max_per_request:
            break
        start += max_per_request
        time.sleep(3)
    return results

def _fetch_arxiv_by_id(arxiv_id: str, start_date: str, end_date: str) -> List[Dict[str, Any]]:
    if feedparser is None:
        return []
    base_url = 'http://export.arxiv.org/api/query?'
    url = f'{base_url}id_list={quote(arxiv_id)}&max_results=1'
    print(f'🔎 Direct arXiv ID check: {arxiv_id}')
    feed = feedparser.parse(url)
    out = []
    for entry in feed.entries:
        rec = _arxiv_entry_to_record(entry)
        if in_date_range(rec.get('published', '')[:10], start_date, end_date):
            out.append(rec)
    return out

def search_arxiv(start_date: str=START_DATE, end_date: str=END_DATE) -> List[Dict[str, Any]]:
    if feedparser is None:
        print('⚠️ feedparser not installed; skipping arXiv.')
        return []
    all_results: List[Dict[str, Any]] = []
    for arxiv_id in KNOWN_ARXIV_IDS:
        all_results.extend(_fetch_arxiv_by_id(arxiv_id, start_date, end_date))
        time.sleep(1)
    for title in KNOWN_TITLES:
        query = f'all:"{title}"'
        all_results.extend(_fetch_arxiv_query(query, start_date, end_date, max_total=2000, max_per_request=2000))
        time.sleep(1)
    query = f'all:({boolean_group(HIGH_YIELD_PATIENT_TERMS)} AND {boolean_group(HIGH_YIELD_AI_TERMS)} AND {boolean_group(HIGH_YIELD_CONTEXT_TERMS)})'
    all_results.extend(_fetch_arxiv_query(query, start_date, end_date))
    pair_queries = [('"simulated patient"', '"large language model"'), ('"virtual patient"', '"large language model"'), ('"simulated patient"', 'ChatGPT'), ('"virtual patient"', 'ChatGPT'), ('"patient simulation"', '"generative AI"'), ('"standardized patient"', '"large language model"'), ('"patient chatbot"', '"medical education"')]
    for patient_q, ai_q in pair_queries:
        query = f'all:({patient_q} AND {ai_q})'
        all_results.extend(_fetch_arxiv_query(query, start_date, end_date, max_total=4000, max_per_request=2000))
        time.sleep(1)
    all_results = deduplicate(all_results)
    print(f'✅ Total filtered arXiv results: {len(all_results)}')
    return all_results

def search_medrxiv(start_date: str=START_DATE, end_date: str=END_DATE, max_records: Optional[int]=None) -> List[Dict[str, Any]]:
    url = f'https://api.biorxiv.org/details/medrxiv/{start_date}/{end_date}'
    results = []
    cursor = 0
    while True:
        if max_records is not None and cursor >= max_records:
            print(f'⚠️ Reached medRxiv scan cap: {max_records}. Stopping early.')
            break
        paged_url = f'{url}/{cursor}'
        try:
            response = requests.get(paged_url, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print(f'❌ medRxiv request error at cursor={cursor}: {e}')
            break
        except ValueError:
            print('❌ Failed to decode medRxiv JSON response.')
            break
        entries = data.get('collection', [])
        print(f'🔍 Fetching medRxiv records from index {cursor}... Found {len(entries)} new entries.')
        if not entries:
            print('No more results from medRxiv API. Stopping.')
            break
        for item in entries:
            title = item.get('title', '')
            abstract = item.get('abstract', '')
            date_value = item.get('date', '')
            if in_date_range(date_value, start_date, end_date) and passes_three_group_filter(title, abstract):
                results.append(result_record('medRxiv', title=title, authors=item.get('authors', ''), published=date_value, summary=abstract, doi=item.get('doi', ''), link=f"https://doi.org/{item.get('doi')}" if item.get('doi') else ''))
        cursor += len(entries)
        time.sleep(0.2)
    results = deduplicate(results)
    print(f'✅ Total filtered medRxiv results: {len(results)}')
    return results

def search_osf_preprints_single_query(query: str, max_results: int=100) -> List[Dict[str, Any]]:
    url = 'https://api.osf.io/v2/preprints/'
    params = {'q': query, 'size': min(max_results, 100)}
    try:
        response = requests.get(url, params=params, timeout=30)
        if response.status_code != 200:
            print(f'❌ OSF status code: {response.status_code}, message: {response.text[:200]}')
            return []
        data = response.json()
    except Exception as e:
        print(f'❌ OSF query failed for {query!r}: {e}')
        return []
    results = []
    for item in data.get('data', []):
        attributes = item.get('attributes', {})
        results.append(result_record('OSF', title=attributes.get('title', ''), summary=attributes.get('description', ''), published=(attributes.get('date_published') or attributes.get('date_created') or '')[:10], link=item.get('links', {}).get('html', ''), osf_id=item.get('id', '')))
    return results

def search_osf(start_date: str=START_DATE, end_date: str=END_DATE) -> List[Dict[str, Any]]:
    all_results = []
    for patient_kw, ai_kw, context_kw in product(HIGH_YIELD_PATIENT_TERMS, HIGH_YIELD_AI_TERMS, HIGH_YIELD_CONTEXT_TERMS):
        query = f'"{patient_kw}" "{ai_kw}" "{context_kw}"'
        print(f'🔍 Searching OSF: {query}')
        all_results.extend(search_osf_preprints_single_query(query))
        time.sleep(0.5)
    filtered = [r for r in all_results if in_date_range(r.get('published', ''), start_date, end_date) and passes_three_group_filter(r.get('title', ''), r.get('summary', ''))]
    filtered = deduplicate(filtered)
    print(f'✅ Total unique filtered OSF preprints: {len(filtered)}')
    return filtered

def search_pubmed(email: str='your_email@example.com', start_date: str=START_DATE, end_date: str=END_DATE) -> List[Dict[str, Any]]:
    if Entrez is None:
        print('⚠️ biopython not installed; skipping PubMed.')
        return []
    Entrez.email = email
    g1 = pubmed_group(PATIENT_TERMS, field='Title/Abstract')
    g2 = pubmed_group(AI_TERMS, field='Title/Abstract')
    g3 = pubmed_group(CONTEXT_TERMS, field='Title/Abstract')
    query = f'''({g1} AND {g2} AND {g3}) AND ("{start_date.replace('-', '/')}"[Date - Publication] : "{end_date.replace('-', '/')}"[Date - Publication])'''
    print('🔍 Searching PubMed...')
    print(f"   Query: {query[:500]}{('...' if len(query) > 500 else '')}")
    try:
        handle = Entrez.esearch(db='pubmed', term=query, retmax=10000, sort='pub+date')
        record = Entrez.read(handle)
        ids = record.get('IdList', [])
    except Exception as e:
        print(f'❌ PubMed search failed: {e}')
        return []
    if not ids:
        print('⛔ No PubMed results found.')
        return []
    print(f'✅ Retrieved {len(ids)} PubMed article IDs')
    results = []
    batch_size = 200
    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i:i + batch_size]
        time.sleep(0.4)
        try:
            handle = Entrez.efetch(db='pubmed', id=batch_ids, rettype='medline', retmode='xml')
            records = Entrez.read(handle)
        except Exception as e:
            print(f'⚠️ PubMed efetch failed for batch starting {i}: {e}')
            continue
        for article in records.get('PubmedArticle', []):
            try:
                citation = article['MedlineCitation']
                art = citation['Article']
                title = art.get('ArticleTitle', '')
                abstract_list = art.get('Abstract', {}).get('AbstractText', [])
                abstract = ' '.join((clean_text(x) for x in abstract_list))
                pub_date = art.get('Journal', {}).get('JournalIssue', {}).get('PubDate', {})
                year = str(pub_date.get('Year', ''))
                month = str(pub_date.get('Month', '01'))
                day = str(pub_date.get('Day', '01'))
                month_map = {'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04', 'May': '05', 'Jun': '06', 'Jul': '07', 'Aug': '08', 'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'}
                month = month_map.get(month, month).zfill(2)
                day = day.zfill(2)
                published = f'{year}-{month}-{day}' if year else ''
                pmid = clean_text(citation.get('PMID', ''))
                doi = ''
                for aid in art.get('ELocationID', []):
                    if str(aid.attributes.get('EIdType', '')).lower() == 'doi':
                        doi = clean_text(aid)
                        break
                results.append(result_record('PubMed', title=title, summary=abstract, published=published, doi=doi, link=f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/' if pmid else ''))
            except Exception as e:
                print(f'⚠️ Skipped a PubMed entry due to error: {e}')
    results = deduplicate(results)
    print(f'✅ Total PubMed results: {len(results)}')
    return results

def decode_openalex_abstract(inv: Any) -> str:
    if not inv:
        return ''
    buf = {}
    for word, positions in inv.items():
        for p in positions:
            buf[p] = word
    return ' '.join((buf[i] for i in sorted(buf)))

def search_openalex(start_date: str=START_DATE, end_date: str=END_DATE, mailto: str='your_email@example.com') -> List[Dict[str, Any]]:
    base_url = 'https://api.openalex.org/works'
    per_page = 200
    cursor = '*'
    headers = {'User-Agent': f'SimulatedPatientReview/0.1 (mailto:{mailto})'}
    g1 = boolean_group(HIGH_YIELD_PATIENT_TERMS)
    g2 = boolean_group(HIGH_YIELD_AI_TERMS)
    g3 = boolean_group(HIGH_YIELD_CONTEXT_TERMS)
    results = []
    while True:
        params = {'filter': f'title_and_abstract.search:{g1},title_and_abstract.search:{g2},title_and_abstract.search:{g3},from_publication_date:{start_date},to_publication_date:{end_date}', 'per_page': per_page, 'cursor': cursor, 'select': 'id,doi,display_name,abstract_inverted_index,publication_date,authorships', 'sort': 'relevance_score:desc'}
        print(f'🔍 Fetching OpenAlex cursor: {cursor}')
        try:
            response = requests.get(base_url, params=params, headers=headers, timeout=60)
            if response.status_code != 200:
                print(f'❌ OpenAlex request failed with status {response.status_code}: {response.text[:300]}')
                break
            data = response.json()
        except Exception as e:
            print(f'❌ OpenAlex request failed: {e}')
            break
        works = data.get('results', [])
        print(f'✅ Fetched {len(works)} OpenAlex items')
        if not works:
            break
        for item in works:
            authors = []
            for au in item.get('authorships', []) or []:
                name = au.get('author', {}).get('display_name')
                if name:
                    authors.append(name)
            title = item.get('display_name', '')
            abstract = decode_openalex_abstract(item.get('abstract_inverted_index'))
            rec = result_record('OpenAlex', title=title, authors=authors, summary=abstract, published=item.get('publication_date', ''), doi=item.get('doi', ''), link=item.get('id', ''))
            if passes_three_group_filter(title, abstract):
                results.append(rec)
        next_cursor = data.get('meta', {}).get('next_cursor')
        if not next_cursor or next_cursor == cursor:
            print('🎯 Last OpenAlex page reached.')
            break
        cursor = next_cursor
        time.sleep(0.5)
    results = deduplicate(results)
    print(f'🎯 Total filtered OpenAlex results: {len(results)}')
    return results

def get_abstract_by_eid(eid: str, api_key: str) -> str:
    url = f'https://api.elsevier.com/content/abstract/eid/{eid}'
    headers = {'X-ELS-APIKey': api_key, 'Accept': 'application/json'}
    try:
        response = requests.get(url, headers=headers, timeout=30)
        if response.status_code == 200:
            data = response.json()
            coredata = data.get('abstracts-retrieval-response', {}).get('coredata', {})
            return clean_text(coredata.get('dc:description', ''))
        print(f'⚠️ Failed to fetch Scopus abstract for EID {eid}: status {response.status_code}')
    except Exception as e:
        print(f'⚠️ Failed to fetch Scopus abstract for EID {eid}: {e}')
    return ''

def search_scopus(api_key: str, start_date: str=START_DATE, end_date: str=END_DATE) -> List[Dict[str, Any]]:
    if not api_key:
        print('⚠️ ELSEVIER_API_KEY missing; skipping Scopus.')
        return []
    headers = {'X-ELS-APIKey': api_key, 'Accept': 'application/json'}
    title_query = f'TITLE-ABS-KEY({boolean_group(HIGH_YIELD_PATIENT_TERMS)} AND {boolean_group(HIGH_YIELD_AI_TERMS)} AND {boolean_group(HIGH_YIELD_CONTEXT_TERMS)})'
    year_filter = f'PUBYEAR > {int(start_date[:4]) - 1} AND PUBYEAR < {int(end_date[:4]) + 1}'
    full_query = f'{title_query} AND {year_filter}'
    count = 25
    start = 0
    results = []
    max_requests = 5000
    request_count = 0
    while request_count < max_requests:
        url = f'https://api.elsevier.com/content/search/scopus?query={quote(full_query)}&count={count}&start={start}'
        print(f'🔍 Fetching Scopus records {start} to {start + count} ...')
        try:
            response = requests.get(url, headers=headers, timeout=60)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print('❌ Scopus API request error:', e)
            break
        entries = data.get('search-results', {}).get('entry', [])
        if not entries:
            print('⚠️ No more Scopus entries found.')
            break
        for entry in entries:
            eid = entry.get('eid', '')
            published = entry.get('prism:coverDate', '')
            if not in_date_range(published, start_date, end_date):
                continue
            summary = get_abstract_by_eid(eid, api_key) if eid else ''
            title = entry.get('dc:title', '')
            rec = result_record('Scopus', title=title, published=published, summary=summary, doi=entry.get('prism:doi', ''), link=entry.get('prism:url', ''), eid=eid)
            if passes_three_group_filter(title, summary):
                results.append(rec)
        if len(entries) < count:
            break
        start += count
        request_count += 1
        time.sleep(1)
    results = deduplicate(results)
    print(f'✅ Total filtered Scopus results: {len(results)}')
    return results

def search_wos(api_key: str, start_date: str=START_DATE, end_date: str=END_DATE, max_pages: int=100) -> List[Dict[str, Any]]:
    if not api_key:
        print('⚠️ WOS_API_KEY missing; skipping Web of Science.')
        return []
    if clarivate is None:
        print('⚠️ clarivate client not installed; skipping Web of Science.')
        return []
    all_results = []
    db = 'WOS'
    limit = 50
    page = 1
    sort_field = 'LD+D'
    years = ' OR '.join((str(y) for y in range(int(start_date[:4]), int(end_date[:4]) + 1)))
    q = f'TS=({boolean_group(HIGH_YIELD_PATIENT_TERMS)} AND {boolean_group(HIGH_YIELD_AI_TERMS)} AND {boolean_group(HIGH_YIELD_CONTEXT_TERMS)}) AND PY=({years})'
    configuration = clarivate.wos_starter.client.Configuration(host='https://api.clarivate.com/apis/wos-starter/v1')
    configuration.api_key['ClarivateApiKeyAuth'] = api_key
    while page <= max_pages:
        with clarivate.wos_starter.client.ApiClient(configuration) as api_client:
            api_instance = clarivate.wos_starter.client.DocumentsApi(api_client)
            try:
                print(f'🔍 Fetching WOS page {page} ...')
                api_response = api_instance.documents_get(q, db=db, limit=limit, page=page, sort_field=sort_field)
                data = api_response.model_dump()
                docs = data.get('hits', [])
                print(f'文献数量: {len(docs)}')
            except ApiException as e:
                print(f'❌ WOS API error: {e}')
                break
            except Exception as e:
                print(f'❌ WOS request failed: {e}')
                break
        if not docs:
            print('⛔ No more WOS results.')
            break
        for doc in docs:
            title = doc.get('title', '') or ''
            abstract_field = doc.get('abstract')
            if isinstance(abstract_field, dict):
                abstract = abstract_field.get('value', '')
            elif isinstance(abstract_field, str):
                abstract = abstract_field
            else:
                abstract = ''
            identifiers = doc.get('identifiers', {}) or {}
            doi = identifiers.get('doi', '') or ''
            source_info = doc.get('source', {}) or {}
            raw_date = source_info.get('publish_date') or source_info.get('cover_date') or ''
            if raw_date and (not in_date_range(raw_date, start_date, end_date)):
                continue
            authors = []
            for au in doc.get('names', {}).get('authors', []) or []:
                if isinstance(au, dict) and au.get('display_name'):
                    authors.append(au.get('display_name'))
            all_results.append(result_record('Web of Science', title=title, authors=authors, summary=abstract, published=raw_date, doi=doi, link=f'https://doi.org/{doi}' if doi else ''))
        if len(docs) < limit:
            break
        page += 1
        time.sleep(1)
    all_results = deduplicate(all_results)
    print(f'✅ Total filtered WOS results: {len(all_results)}')
    return all_results

def search_springer(api_key: str, start_date: str=START_DATE, end_date: str=END_DATE):
    if not api_key:
        print('⚠️ SPRINGER_API_KEY missing; skipping Springer.')
        return []
    if OpenAccessAPI is None:
        print('⚠️ springernature_api_client not installed; skipping Springer.')
        return []
    query = f'({boolean_group(HIGH_YIELD_PATIENT_TERMS)} AND {boolean_group(HIGH_YIELD_AI_TERMS)} AND {boolean_group(HIGH_YIELD_CONTEXT_TERMS)})'
    oa_client = OpenAccessAPI(api_key=api_key)
    all_records = []
    s = 1
    p = 20
    page_count = 0
    try:
        while True:
            print(f'🔍 Fetching Springer records starting at {s} ...')
            response = oa_client.search(q=query, p=p, s=s, fetch_all=False, is_premium=False)
            records = response.get('records') if isinstance(response, dict) else None
            if not records:
                break
            all_records.extend(records)
            page_count += 1
            if len(records) < p or page_count >= 200:
                break
            s += p
            time.sleep(1)
    except Exception as e:
        print(f'❌ Springer API request failed: {e}')
        return []
    results = []
    for item in all_records:
        pub_date = item.get('publicationDate', '')
        if not in_date_range(pub_date[:10], start_date, end_date):
            continue
        abstract = item.get('abstract', '')
        if isinstance(abstract, dict):
            summary = abstract.get('p', '')
        elif isinstance(abstract, str):
            summary = abstract
        else:
            summary = ''
        title = item.get('title', '')
        if not passes_three_group_filter(title, summary):
            continue
        url_list = item.get('url', []) or []
        link = url_list[0].get('value', '') if url_list and isinstance(url_list[0], dict) else ''
        results.append(result_record('Springer', title=title, summary=summary, published=pub_date, doi=item.get('doi', ''), link=link, authors=item.get('creators', '')))
    results = deduplicate(results)
    print(f'✅ Total filtered Springer results: {len(results)}')
    return results

def run_selected_sources(args) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = [s.strip().lower() for s in args.sources.split(',')]
    if selected == ['all']:
        selected = ['arxiv', 'medrxiv', 'osf', 'pubmed', 'openalex', 'scopus', 'wos', 'springer']
    source_results: Dict[str, List[Dict[str, Any]]] = {}
    for source in selected:
        print('\n' + '=' * 90)
        print(f'Running source: {source}')
        print('=' * 90)
        if source == 'arxiv':
            results = search_arxiv(args.start_date, args.end_date)
        elif source == 'medrxiv':
            results = search_medrxiv(args.start_date, args.end_date, max_records=args.medrxiv_max_records)
        elif source == 'osf':
            results = search_osf(args.start_date, args.end_date)
        elif source == 'pubmed':
            results = search_pubmed(args.pubmed_email, args.start_date, args.end_date)
        elif source == 'openalex':
            results = search_openalex(args.start_date, args.end_date, mailto=args.pubmed_email)
        elif source == 'scopus':
            results = search_scopus(os.getenv('ELSEVIER_API_KEY', ''), args.start_date, args.end_date)
        elif source == 'wos':
            results = search_wos(os.getenv('WOS_API_KEY', ''), args.start_date, args.end_date, max_pages=args.wos_max_pages)
        elif source == 'springer':
            results = search_springer(os.getenv('SPRINGER_API_KEY', ''), args.start_date, args.end_date)
        else:
            print(f'⚠️ Unknown source {source!r}; skipping.')
            results = []
        source_results[source] = results
        save_results(output_dir / f'result_{source}.json', results)
        save_results_csv(output_dir / f'result_{source}.csv', results)
        print(f'💾 Saved {len(results)} records for {source}')
    combined = []
    for records in source_results.values():
        combined.extend(records)
    combined_dedup = deduplicate(combined)
    save_results(output_dir / 'combined_all_sources_raw.json', combined)
    save_results_csv(output_dir / 'combined_all_sources_raw.csv', combined)
    save_results(output_dir / 'combined_all_sources_deduplicated.json', combined_dedup)
    save_results_csv(output_dir / 'combined_all_sources_deduplicated.csv', combined_dedup)
    summary = []
    for source, records in source_results.items():
        summary.append({'source': source, 'n_records': len(records)})
    summary.append({'source': 'combined_raw', 'n_records': len(combined)})
    summary.append({'source': 'combined_deduplicated', 'n_records': len(combined_dedup)})
    save_results_csv(output_dir / 'search_summary_counts.csv', summary)
    print('\n' + '=' * 90)
    print('SEARCH COMPLETE')
    print('=' * 90)
    for row in summary:
        print(f"{row['source']}: {row['n_records']}")
    print(f'\nOutput directory: {output_dir.resolve()}')

def parse_args():
    parser = argparse.ArgumentParser(description='Original-style scoping-review search for simulated/virtual patient AI papers.')
    parser.add_argument('--start-date', default=START_DATE)
    parser.add_argument('--end-date', default=END_DATE)
    parser.add_argument('--output-dir', default=str(SEARCH_DIR))
    parser.add_argument('--sources', default='all', help='Comma-separated: all, arxiv, medrxiv, osf, pubmed, openalex, scopus, wos, springer')
    parser.add_argument('--pubmed-email', default=os.getenv('PUBMED_EMAIL', 'your_email@example.com'))
    parser.add_argument('--wos-max-pages', type=int, default=100)
    parser.add_argument('--medrxiv-max-records', type=int, default=None, help='Optional cap for testing medRxiv scans; omit for full date range.')
    return parser.parse_args()
if __name__ == '__main__':
    args = parse_args()
    run_selected_sources(args)
