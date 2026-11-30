"""Evidence-backed display identities; reference names never grant historical routing approval."""
import csv
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

from .io import digest_file, file_manifest, new_artifact, now, read_records, verify_files, write_json, write_records
from .time_axis import Axis


def clean(value):
    return ' '.join(html.unescape(unicodedata.normalize('NFKC', str(value or ''))).split())


def symbol(value):
    value = clean(value)
    if not re.fullmatch(r'[A-Z0-9][A-Z0-9.\-^]*', value):
        return None
    return value.replace('^', '-')


class TableReader(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.cells, self.parts = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self.cells = []
        elif tag in ('td', 'th'):
            self.parts = []
        elif tag == 'br' and self.parts is not None:
            self.parts.append('\n')

    def handle_data(self, data):
        if self.parts is not None:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self.parts is not None:
            if self.cells is not None:
                self.cells.append(''.join(self.parts))
            self.parts = None
        elif tag == 'tr' and self.cells is not None:
            self.rows.append(self.cells)
            self.cells = None


def validate_sources(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('kind') != 'security_name_source_bundle_v1':
        raise ValueError('Unsupported security-name source bundle')
    verify_files(directory, manifest, required=('sources.json',))
    sources = json.loads((directory / 'sources.json').read_text(encoding='utf-8'))
    if len({item['id'] for item in sources}) != len(sources):
        raise ValueError('Duplicate security-name source identifier')
    for item in sources:
        name = item['file']
        if Path(name).name != name or name not in manifest['files']:
            raise ValueError('Source file must be pinned inside its bundle')
        if item['sha256'] != manifest['files'][name]:
            raise ValueError('Source declaration hash differs from manifest')
        if not item['url'].startswith('https://') and not item['url'].startswith('local:'):
            raise ValueError('Source requires a specific HTTPS or local provenance URL')
    return sources, manifest


def source_candidates(directory):
    directory = Path(directory)
    sources, manifest = validate_sources(directory)
    output = []

    def add(source, raw_ticker, name, locator, **extra):
        ticker = symbol(raw_ticker)
        if not ticker or not clean(name):
            return
        output.append({'ticker': ticker, 'name': clean(name), 'raw_source_symbol': clean(raw_ticker),
            'source_id': source['id'], 'source_file': source['file'], 'source_url': source['url'],
            'source_sha256': source['sha256'], 'source_locator': locator,
            'source_date': source.get('reference_date'), 'source_date_basis': source.get('date_basis'),
            'retrieved_at': source['retrieved_at'], 'base_priority': source['priority'],
            'source_market': source.get('market'), **extra})

    for source in sources:
        path = directory / source['file']
        kind = source['parser']
        if kind in ('nasdaq_company_csv', 'sp500_local_csv', 'nasdaq_current'):
            with path.open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream, delimiter='|' if kind == 'nasdaq_current' else ','))
            for index, row in enumerate(rows, 2):
                if kind == 'nasdaq_company_csv':
                    raw = clean(row.get('Symbol'))
                    preferred = '^' in raw
                    add(source, raw, row.get('Name'), 'CSV record line ' + str(index),
                        instrument_hint='preferred_stock_reference' if preferred else 'unspecified',
                        sector_reference=clean(row.get('Sector')), industry_reference=clean(row.get('industry')))
                elif kind == 'sp500_local_csv':
                    add(source, row.get('Symbol'), row.get('Name'), 'CSV record line ' + str(index),
                        instrument_hint='unspecified', sector_reference=clean(row.get('Sector')))
                elif row.get('Test Issue') == 'N':
                    add(source, row.get('Symbol'), row.get('Security Name'), 'pipe record line ' + str(index),
                        instrument_hint='etf' if row.get('ETF') == 'Y' else 'unspecified',
                        observed_listing_exchange=row.get('Listing Exchange'))
        elif kind == 'reference_tsv':
            for index, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
                values = line.split('\t', 1)
                if len(values) == 2 and values[0] != 'Symbol':
                    add(source, values[0], values[1], 'TSV line ' + str(index), instrument_hint='unspecified')
        elif kind == 'nasdaq_etf_html':
            reader = TableReader()
            reader.feed(path.read_text(encoding='utf-8-sig'))
            for index, row in enumerate(reader.rows, 1):
                if len(row) != 5 or not re.fullmatch(r'\d{2}\.\d{2}\.\d{2}', clean(row[0])):
                    continue
                tickers = [clean(value) for value in row[1].splitlines() if clean(value)]
                names = [clean(value) for value in row[3].splitlines() if clean(value)]
                if len(tickers) != len(names):
                    raise ValueError('ETF table does not have one name per symbol, row ' + str(index))
                date = datetime.strptime(clean(row[0]), '%m.%d.%y').date().isoformat()
                for raw, name in zip(tickers, names):
                    add(source, raw, name, 'HTML table row ' + str(index), instrument_hint='etf_or_etp',
                        dated_name_observation=date, issuer_reference=clean(row[2]))
        elif kind == 'ishares_pdf_text':
            for index, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
                matched = re.match(r'^\s*(iShares.+?)\s{2,}([A-Z]+)\s+([A-Z0-9]{9})\s*$', line)
                if matched:
                    add(source, matched[2], matched[1], 'PDF extracted line ' + str(index),
                        instrument_hint='etf', cusip=matched[3], dated_name_observation='2017-08-02')
        elif kind == 'powershares_pdf_text':
            for index, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
                matched = re.match(r'^\s*([A-Z]{2,5})\s{2,}(PowerShares.+?)\s{2,}\S', line)
                if matched:
                    add(source, matched[1], matched[2], 'PDF fund/index table line ' + str(index),
                        instrument_hint='etf', dated_name_observation='2016-12-07')
        elif kind == 'reviewed_primary_links':
            for item in json.loads(path.read_text(encoding='utf-8')):
                if item.get('training_identity_verified') is not False or item.get('historical_period_verified') is not False:
                    raise ValueError('A display-name exception cannot self-approve full historical identity')
                if not item.get('evidence') or item.get('reviewed_by') != 'Codex':
                    raise ValueError('Primary-document link lacks its explicit review provenance')
                add(source, item['ticker'], item['name'], 'reviewed ticker ' + item['ticker'],
                    instrument_hint=item['instrument_type'], primary_document_url=item['source_url'],
                    primary_quotes=item['evidence'], cik_reference=item.get('cik'),
                    source_security_symbol=item.get('source_ticker'), note=item.get('security_class_note'))
        else:
            raise ValueError('Unknown security-name parser: ' + kind)
    if not output:
        raise ValueError('No valid source-backed names')
    return output, manifest


def select_name(identity, candidates):
    available = [item for item in candidates if item['ticker'] == identity['ticker']]
    if not available:
        return None, []
    def priority(item):
        matching_market = item.get('source_market') == identity['dataset']
        reference_date = item.get('dated_name_observation') or item.get('source_date')
        outside = bool(reference_date and len(reference_date) == 10 and
                       not identity['date_start'] <= reference_date <= identity['date_end'])
        return outside, item['base_priority'], not matching_market
    available.sort(key=lambda item: (*priority(item), item['source_id'], item['source_locator']))
    selected = available[0]
    tied = [item for item in available if priority(item) == priority(selected)]
    if len({clean(item['name']).casefold() for item in tied}) > 1:
        raise ValueError('Ambiguous equal-priority name candidates for ' + identity['stock_uid'])
    return selected, available


def build_catalog(project, source_directory, output):
    project = Path(project).resolve()
    sources = Path(source_directory).resolve()
    candidates, source_manifest = source_candidates(sources)
    identity_path = project / 'docs/stock_identity_mapping.csv'
    identity_sha = digest_file(identity_path)
    with identity_path.open(encoding='utf-8-sig', newline='') as stream:
        identities = list(csv.DictReader(stream))
    axes = {dataset: Axis.load(project / 'news_assets/axes' / (dataset + '.json'))
            for dataset in ('NASDAQ', 'NYSE', 'SP500')}
    axis_pins = {dataset: digest_file(project / 'news_assets/axes' / (dataset + '.json')) for dataset in axes}
    rows, unresolved, evidence, summaries = [], [], [], {}
    for dataset, axis in axes.items():
        group = [item for item in identities if item['dataset'] == dataset]
        if [int(item['array_index']) for item in group] != list(range(len(axis.stock_uids))):
            raise ValueError('Non-contiguous original stock indices: ' + dataset)
        if [item['stock_uid'] for item in group] != axis.stock_uids or [item['ticker'] for item in group] != axis.source['tickers']:
            raise ValueError('Stock identity does not match the frozen axis: ' + dataset)
        for identity in group:
            selected, matches = select_name(identity, candidates)
            row = {'dataset': dataset, 'array_index': int(identity['array_index']),
                'stock_uid': identity['stock_uid'], 'ticker': identity['ticker'],
                'security_name': None, 'issuer_or_fund_name': None, 'company_name': None,
                'instrument_type': 'unresolved', 'name_status': 'unresolved',
                'source_id': None, 'source_url': None, 'source_file_sha256': None, 'source_locator': None,
                'name_reference_date': None, 'sample_start': axis.dates[0], 'sample_end': axis.dates[-1],
                'dataset_wikidata_id': identity.get('wikidata_id') or None,
                'cik_reference': None, 'candidate_name_count': len({item['name'] for item in matches}),
                'verification_status': 'reference_only', 'historical_period_verified': False,
                'company_news_auto_approved': False}
            if selected is None:
                unresolved.append(dict(row, reason='No source-backed name; ticker is not used as a fake company name'))
            else:
                name = selected['name']
                kind = selected.get('instrument_hint', 'unspecified')
                if kind == 'unspecified':
                    if re.search(r'\bETF\b|Exchange.Traded|Ishares.*\bETF\b', name, re.I):
                        kind = 'etf_name_reference'
                    elif re.search(r'\bfund\b', name, re.I):
                        kind = 'fund_name_reference'
                    else:
                        kind = 'equity_or_other_security_reference'
                fund = kind.startswith(('etf', 'fund'))
                row.update(security_name=name + (' [' + identity['ticker'] + ']' if 'preferred' in kind else ''),
                    issuer_or_fund_name=name, company_name=None if fund else name, instrument_type=kind,
                    name_status='source_backed_name_reference', source_id=selected['source_id'],
                    source_url=selected.get('primary_document_url') or selected['source_url'],
                    source_file_sha256=selected['source_sha256'], source_locator=selected['source_locator'],
                    name_reference_date=selected.get('dated_name_observation') or selected.get('source_date'),
                    cik_reference=selected.get('cik_reference'))
                evidence.append({'dataset': dataset, 'stock_uid': identity['stock_uid'], 'selected': selected,
                    'candidate_names': matches, 'aliases_automatically_approved': False,
                    'note': 'Different current/historical names may be renames or ticker reuse; no automatic entity merge.'})
            rows.append(row)
        selected_rows = [row for row in rows if row['dataset'] == dataset]
        summaries[dataset] = {'stocks': len(group), 'named_securities': sum(bool(row['issuer_or_fund_name']) for row in selected_rows),
            'unresolved_name_rows': sum(not row['issuer_or_fund_name'] for row in selected_rows),
            'original_basic_names_present': sum(bool(item['company_name']) for item in group),
            'array_index_mismatches': 0, 'instrument_types': dict(Counter(row['instrument_type'] for row in selected_rows)),
            'selected_sources': dict(Counter(row['source_id'] for row in selected_rows)),
            'full_historical_identity_claimed': False}
    if len(rows) != len(identities) or len({row['stock_uid'] for row in rows}) != len(rows):
        raise ValueError('Catalog must have exactly one row per original stock UID')
    if digest_file(identity_path) != identity_sha:
        raise ValueError('Original identity mapping changed while constructing catalog')
    with new_artifact(output) as directory:
        write_records(directory / 'stock_company_mapping.jsonl', rows)
        write_records(directory / 'name_evidence.jsonl', evidence)
        write_records(directory / 'unresolved_names.jsonl', unresolved)
        write_records(directory / 'name_candidates.jsonl', candidates)
        for dataset in axes:
            selected_rows = [row for row in rows if row['dataset'] == dataset]
            with (directory / (dataset + '_stock_company.csv')).open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(selected_rows)
        with (directory / 'stock_company_mapping.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        write_json(directory / 'coverage.json', summaries)
        write_json(directory / 'manifest.json', {'kind': 'source_backed_security_name_catalog_v1', 'created_at': now(),
            'stocks': len(rows), 'all_names_resolved': not unresolved, 'datasets': summaries,
            'source_directory': str(sources), 'source_manifest_sha256': digest_file(sources / 'manifest.json'),
            'identity_mapping_sha256': identity_sha, 'axis_sha256': axis_pins,
            'no_training_identity_promotion': True, 'full_historical_identity_verified': False,
            'model_modified': False, 'files': file_manifest(directory)})
    return summaries


def load_catalog(directory, project=None):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('kind') != 'source_backed_security_name_catalog_v1' or manifest.get('no_training_identity_promotion') is not True:
        raise ValueError('Unsupported or improperly promoted display catalog')
    verify_files(directory, manifest, required=('stock_company_mapping.jsonl', 'name_evidence.jsonl', 'coverage.json'))
    sources = Path(manifest['source_directory'])
    if digest_file(sources / 'manifest.json') != manifest['source_manifest_sha256']:
        raise ValueError('Catalog source bundle manifest changed')
    validate_sources(sources)
    rows = read_records(directory / 'stock_company_mapping.jsonl')
    if len(rows) != manifest['stocks'] or len({row['stock_uid'] for row in rows}) != len(rows):
        raise ValueError('Catalog stock IDs are incomplete or duplicated')
    for row in rows:
        if row['historical_period_verified'] or row['company_news_auto_approved'] or row['verification_status'] != 'reference_only':
            raise ValueError('Reference catalog cannot self-approve company-news identity')
        if bool(row['issuer_or_fund_name']) != (row['name_status'] == 'source_backed_name_reference'):
            raise ValueError('Catalog name status does not match its actual data')
    if project:
        project = Path(project)
        if digest_file(project / 'docs/stock_identity_mapping.csv') != manifest['identity_mapping_sha256']:
            raise ValueError('Catalog no longer matches original identity mapping')
        for dataset, expected in manifest['axis_sha256'].items():
            path = project / 'news_assets/axes' / (dataset + '.json')
            if digest_file(path) != expected:
                raise ValueError('Catalog stock/date axis changed: ' + dataset)
            axis = Axis.load(path)
            group = [row for row in rows if row['dataset'] == dataset]
            if [row['array_index'] for row in group] != list(range(len(axis.stock_uids))) or [row['stock_uid'] for row in group] != axis.stock_uids:
                raise ValueError('Catalog stock order changed: ' + dataset)
    return rows, manifest


def lookup(directory, dataset, ticker, project=None):
    rows, manifest = load_catalog(directory, project)
    selected = [row for row in rows if row['dataset'] == dataset and row['ticker'] == ticker]
    if len(selected) != 1:
        raise ValueError('Expected one catalog security for the supplied dataset and exact ticker')
    return selected[0]
