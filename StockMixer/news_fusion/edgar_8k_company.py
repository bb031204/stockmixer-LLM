"""Direct EDGAR 8-K filings as verified, timestamped company-channel news inputs.

No LLM inference or ticker guessing: filings come from the offline EDGAR 8-K
collector (edgar_8k.py), which resolves CIKs against the frozen stock pool and
captures SEC index 'Accepted' timestamps (US/Eastern, second precision) and bounded
lead excerpts (EX-99 press release preferred, else main 8-K Item body).
"""
import json
import re
from collections import Counter
from pathlib import Path

from .inputs import normalize_article, text
from .io import (
    digest,
    digest_file,
    file_manifest,
    new_artifact,
    now,
    read_records,
    verify_files,
    write_json,
    write_records,
)
from .time_axis import timestamp

SOURCE_KIND = 'edgar_8k_company_source_v1'
SOURCE_TYPE = 'sec_edgar_8k'
LINK_METHOD = 'edgar_8k_cik_verified_pool_v1'


def validate_settings(settings):
    from .configuration import mapping, nonempty
    mapping(settings, ('company_features', 'source_filings'), 'edgar_8k_company')
    nonempty(settings['company_features'], 'edgar_8k_company.company_features', True)
    nonempty(settings['source_filings'], 'edgar_8k_company.source_filings', True)


def resolve_filings_file(path):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / 'filings_8k.jsonl'
    if not path.is_file():
        raise FileNotFoundError('8-K filings file not found: ' + str(path))
    return path


def _normalized_cik(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{1,10}', value.strip()):
        raise ValueError('Invalid 8-K CIK: ' + str(value))
    return '%010d' % int(value.strip())


def _ny_stamp(accepted_at):
    if not isinstance(accepted_at, str) or len(accepted_at.strip()) <= 10:
        raise ValueError('8-K filing requires exact accepted_at timestamp with timezone')
    stamp = timestamp(accepted_at)
    if stamp > timestamp(now()):
        raise ValueError('8-K filing has future accepted_at timestamp: ' + accepted_at)
    return stamp, stamp.tz_convert('America/New_York').strftime('%Y-%m-%d')


def _article_title(record):
    company = text(record.get('company')) or ('CIK ' + str(record.get('cik') or ''))
    form = text(record.get('form')) or '8-K'
    items = [text(x) for x in (record.get('items') or []) if text(x)]
    if items:
        return f'{company} Form {form} (Items {", ".join(items)})'
    return f'{company} Form {form}'


def parse_filings(filings_path, axis):
    """Parse filings_8k.jsonl into axis-verified encoding-ready articles and company links."""
    filings_file = resolve_filings_file(filings_path)
    stock_index = {uid: i for i, uid in enumerate(axis.stock_uids)}
    tickers = axis.source.get('tickers', [u.split(':', 1)[1] for u in axis.stock_uids])
    seen_accessions = set()
    articles = []
    links = []
    skipped = Counter()
    raw_filings = 0

    with filings_file.open('r', encoding='utf-8') as stream:
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    'Malformed JSON in %s at line %d (collection may still be writing): %s'
                    % (filings_file, line_no, error)
                ) from error
            if not isinstance(record, dict) or record.get('schema') != 'edgar_8k_v1':
                raise ValueError('Unsupported 8-K record schema at line %d' % line_no)
            raw_filings += 1
            if record.get('acceptance_consistent') is not True:
                skipped['inconsistent_acceptance'] += 1
                continue
            excerpt = text(record.get('lead_excerpt'))
            if record.get('excerpt_status') != 'ok' or len(excerpt) < 40:
                skipped['missing_or_short_excerpt'] += 1
                continue
            accession = record.get('accession')
            index_page = record.get('index_page') or record.get('url')
            if not isinstance(accession, str) or not accession.strip() or not isinstance(index_page, str) or not index_page.strip():
                raise ValueError('8-K record lacks accession/index_page at line %d' % line_no)
            if accession in seen_accessions:
                skipped['duplicate_accession'] += 1
                continue
            cik = _normalized_cik(record.get('cik'))
            _, ny_day = _ny_stamp(record.get('accepted_at'))
            fetched_at = record.get('fetched_at')
            if not isinstance(fetched_at, str) or not fetched_at.strip():
                raise ValueError('8-K record lacks fetched_at at line %d' % line_no)
            timestamp(fetched_at)
            stocks = record.get('stocks') or []
            if not isinstance(stocks, list):
                raise ValueError('8-K stocks field must be a list at line %d' % line_no)

            matched_stocks = []
            for stock in stocks:
                if not isinstance(stock, dict):
                    raise ValueError('8-K stock entry must be a mapping at line %d' % line_no)
                if stock.get('dataset') != axis.dataset:
                    continue
                uid = stock.get('stock_uid')
                idx = stock.get('array_index')
                ticker = stock.get('ticker')
                if uid not in stock_index or type(idx) is not int or idx != stock_index[uid] or ticker != tickers[idx]:
                    raise ValueError('8-K stock identity differs from frozen %s axis: %r' % (axis.dataset, stock))
                matched_stocks.append((uid, idx, ticker))
            if not matched_stocks:
                skipped['other_dataset'] += 1
                continue

            seen_accessions.add(accession)
            sid = 'edgar8k:' + accession
            items = [text(x) for x in (record.get('items') or []) if text(x)]
            raw_article = {
                'source_id': sid,
                'title': _article_title(record),
                'summary': excerpt,
                'language': 'en',
                'market': 'US',
                'impact_scope': ['company'],
                'published_at': record['accepted_at'],
                'publication_precision': 'second',
                'first_seen_at': fetched_at,
                'fetched_at': fetched_at,
                'feature_available_at': None,
                'availability_basis': 'retrospective_sec_edgar_8k',
                'summary_origin': 'source_excerpt',
                'source_type': SOURCE_TYPE,
                'source_url': index_page,
                'event_type': ','.join(items) if items else (record.get('form') or '8-K'),
            }
            article = normalize_article(raw_article)
            if article['input_status'] != 'ready':
                skipped['encoder_' + article['input_status']] += 1
                seen_accessions.discard(accession)
                continue
            article.update(
                cik=cik,
                accession=accession,
                filing_date=record.get('filing_date'),
                upstream_source_id=record.get('source_id'),
                items=items,
                index_sic=record.get('index_sic'),
            )
            articles.append(article)
            for uid, idx, ticker in matched_stocks:
                links.append({
                    'dataset': axis.dataset,
                    'stock_uid': uid,
                    'array_index': idx,
                    'ticker': ticker,
                    'cik': cik,
                    'accession': accession,
                    'source_id': sid,
                    'channel': 'company',
                    'evidence_type': 'explicit',
                    'valid_from': ny_day,
                    'valid_to': None,
                    'known_from': record['accepted_at'],
                    'mapping_source': index_page,
                    'mapping_method': LINK_METHOD,
                    'verification_status': 'verified',
                    'article_record_version': None,
                    'article_input_text_hash': article['input_text_hash'],
                })

    articles.sort(key=lambda a: (a['published_at'], a['source_id']))
    links.sort(key=lambda l: (l['array_index'], l['valid_from'], l['source_id']))
    stats = {
        'raw_filings': raw_filings,
        'accepted_filings': len(articles),
        'company_links': len(links),
        'unique_stocks': len({l['stock_uid'] for l in links}),
        'unique_ciks': len({a['cik'] for a in articles}),
        'skipped': dict(skipped),
    }
    return articles, links, stats


def build_source_artifact(filings_path, axis, output):
    """Freeze filings_8k.jsonl into an immutable, axis-verified article/link source artifact."""
    filings_file = resolve_filings_file(filings_path)
    before_sha = digest_file(filings_file)
    articles, links, stats = parse_filings(filings_file, axis)
    after_sha = digest_file(filings_file)
    if after_sha != before_sha:
        raise ValueError(
            'filings_8k.jsonl changed while building 8-K company artifact; '
            'wait until collection pauses or copy a frozen snapshot first'
        )
    if not articles or not links:
        raise ValueError('No eligible 8-K company filings for ' + axis.dataset)

    with new_artifact(output) as directory:
        write_records(directory / 'articles.jsonl', articles)
        write_records(directory / 'company_links.jsonl', links)
        manifest = {
            'schema_version': 'edgar_8k_company_source_v1',
            'kind': SOURCE_KIND,
            'created_at': now(),
            'dataset': axis.dataset,
            'stock_axis_hash': axis.stock_hash,
            'trading_dates_hash': axis.date_hash,
            'link_method': LINK_METHOD,
            'time_basis': 'sec_index_accepted_us_eastern',
            'retrospective_only': True,
            'historical_observed_pit_ready': False,
            'source_filings': str(filings_file),
            'source_filings_sha256': before_sha,
            'source_filings_bytes': filings_file.stat().st_size,
            'articles': len(articles),
            'company_links': len(links),
            'stats': stats,
            'publication_range': [articles[0]['published_at'], articles[-1]['published_at']],
            'source_code_sha256': digest_file(Path(__file__)),
            'files': file_manifest(directory),
        }
        write_json(directory / 'manifest.json', manifest)
    return validate_source_artifact(output, axis)


def validate_source_artifact(directory, axis=None):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('kind') != SOURCE_KIND or manifest.get('link_method') != LINK_METHOD:
        raise ValueError('Unsupported 8-K company source artifact')
    verify_files(directory, manifest, required=('articles.jsonl', 'company_links.jsonl'))
    if axis is not None:
        if (
            manifest.get('dataset') != axis.dataset
            or manifest.get('stock_axis_hash') != axis.stock_hash
            or manifest.get('trading_dates_hash') != axis.date_hash
        ):
            raise ValueError('8-K company artifact dataset/axis mismatch')
    articles = read_records(directory / 'articles.jsonl')
    links = read_records(directory / 'company_links.jsonl')
    if len(articles) != manifest.get('articles') or len(links) != manifest.get('company_links'):
        raise ValueError('8-K company artifact record count mismatch')
    by_id = {a['source_id']: a for a in articles}
    if len(by_id) != len(articles):
        raise ValueError('Duplicate source_id in 8-K company artifact')
    for link in links:
        article = by_id.get(link.get('source_id'))
        if article is None or link.get('article_input_text_hash') != article.get('input_text_hash'):
            raise ValueError('8-K company link differs from its pinned article')
        if axis is not None:
            from .relations import axis_identity
            if not axis_identity(axis, link):
                raise ValueError('8-K company link belongs to another dataset')
    return manifest


def encode_company_filings(source_directory, backend, output, cache, batch_size=32, progress=None):
    """Run offline FinBERT encoding on a verified 8-K company source artifact."""
    from .encoder import encode_articles
    manifest = validate_source_artifact(source_directory)
    articles = read_records(Path(source_directory) / 'articles.jsonl')
    provenance = {
        'mode': 'edgar_8k_company',
        'source_directory': str(Path(source_directory).resolve()),
        'source_manifest_sha256': digest_file(Path(source_directory) / 'manifest.json'),
        'dataset': manifest['dataset'],
        'stock_axis_hash': manifest['stock_axis_hash'],
        'articles': len(articles),
    }
    result = encode_articles(
        articles,
        backend,
        output,
        cache,
        batch_size=batch_size,
        table_format='jsonl',
        input_provenance=provenance,
        progress=progress,
    )
    if result['successful'] != manifest['articles']:
        raise ValueError('8-K company FinBERT encoding incomplete; inspect feature manifest')
    return result


def load_encoded(features_dir, axis):
    """Load verified FinBERT-encoded 8-K company features, vectors, and company links."""
    from .panel import load_features
    features_dir = Path(features_dir).resolve()
    records, vectors, feature_manifest = load_features(features_dir)
    provenance = feature_manifest.get('input_provenance') or {}
    if provenance.get('mode') != 'edgar_8k_company':
        raise ValueError('edgar_8k_company.features must point to encoded 8-K company features')
    source_dir = Path(provenance['source_directory'])
    if digest_file(source_dir / 'manifest.json') != provenance['source_manifest_sha256']:
        raise ValueError('8-K company source artifact changed after FinBERT encoding')
    source_manifest = validate_source_artifact(source_dir, axis)
    articles = {a['source_id']: a for a in read_records(source_dir / 'articles.jsonl')}
    if {r['source_id'] for r in records} != set(articles):
        raise ValueError('Encoded 8-K features and source articles differ')
    enriched = []
    for record in records:
        article = articles[record['source_id']]
        if record['input_text_hash'] != article['input_text_hash'] or record['published_at'] != article['published_at']:
            raise ValueError('Encoded 8-K feature record differs from its source article')
        if record['finbert_status'] != 'success':
            raise ValueError('8-K company features contain non-success FinBERT row: ' + record['source_id'])
        row = dict(record)
        row['items'] = list(article.get('items') or [])
        enriched.append(row)
    links = read_records(source_dir / 'company_links.jsonl')
    info = {
        'features_directory': str(features_dir),
        'features_manifest_sha256': digest_file(features_dir / 'manifest.json'),
        'encoder': feature_manifest['encoder'],
        'source_directory': str(source_dir),
        'source_manifest_sha256': provenance['source_manifest_sha256'],
        'source_filings_sha256': source_manifest['source_filings_sha256'],
        'link_method': LINK_METHOD,
        'articles': len(enriched),
        'company_links': len(links),
        'links_sha256': digest(links),
    }
    return enriched, vectors, links, info
