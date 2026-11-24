"""Pinned supplemental industry references; never infer an industry from a ticker."""
import csv
import html
import io
import json
import re
from pathlib import Path
from .io import digest_file

FILE='reference_supplement.jsonl'


def bundle_path(dictionary,filename):
    expected=dictionary.manifest.get('files',{}).get(filename)
    if expected is None:raise ValueError('Supplement file is not declared in dictionary manifest')
    direct=dictionary.directory/filename
    if direct.is_file() and digest_file(direct)==expected:return direct
    matches=[p for p in dictionary.directory.glob('*'+filename) if p.is_file() and digest_file(p)==expected]
    if len(matches)!=1:raise ValueError('Embedded industry supplement is missing or ambiguous')
    return matches[0]


def normalized_name(value):
    return re.sub(r'[^a-z0-9]','',html.unescape(str(value)).casefold())


def reference_catalog(dictionary):
    filename='reference_security_catalog.csv'
    if filename not in dictionary.manifest.get('files',{}):return {}
    with bundle_path(dictionary,filename).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    result={}
    for row in rows:
        uid=row['stock_uid'];dataset=row['dataset'];ticker=row['ticker']
        if uid in result or dataset not in ('NASDAQ','NYSE','SP500') or uid!=dataset+':'+ticker:
            raise ValueError('Duplicate or conflicting reference catalog identity')
        if not str(row['array_index']).isdigit() or not row.get('security_name'):
            raise ValueError('Reference catalog lacks a stock index or name')
        result[uid]=row
    return result


def load_supplement(dictionary):
    if not hasattr(dictionary,'directory') or not hasattr(dictionary,'manifest'):return []
    if FILE not in dictionary.manifest.get('files',{}):
        if (dictionary.directory/FILE).exists():raise ValueError('Unpinned industry supplement')
        return []
    path=bundle_path(dictionary,FILE)
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]
    if len({row['stock_uid'] for row in rows})!=len(rows):raise ValueError('Duplicate supplemental security')
    sources={};catalog=reference_catalog(dictionary)
    for row in rows:
        if type(row.get('array_index')) is not int or row['array_index']<0 or row.get('dataset') not in ('NASDAQ','NYSE','SP500') or row['stock_uid']!=row['dataset']+':'+row['dataset_ticker']:
            raise ValueError('Supplement has an invalid stock identity or array index')
        if row.get('valid_from') is not None or row.get('valid_to') is not None:
            raise ValueError('Supplement cannot invent historical dates')
        if catalog:
            target=catalog.get(row['stock_uid'])
            if (target is None or target['dataset']!=row['dataset'] or int(target['array_index'])!=row['array_index']
                    or target['ticker']!=row['dataset_ticker']):raise ValueError('Supplement target stock axis is not source supported')
            # Catalog display annotations preserve the specific preferred share.
            name=re.sub(r'\s+\['+re.escape(row['dataset_ticker'])+r'\]$','',target['security_name'])
            if normalized_name(name)!=normalized_name(row['reference_security_name']):
                raise ValueError('Supplement target issuer name differs from pinned catalog')
        if row['industry_key'] not in dictionary.by_key:raise ValueError('Supplement selected unknown dictionary key')
        entry=dictionary.by_key[row['industry_key']]
        if row['dictionary_sha256']!=dictionary.sha256 or any(row[k]!=entry[k] for k in ('industry_standard','industry_version','industry_code')):
            raise ValueError('Supplement changed dictionary identity')
        if row.get('historical_validity_verified') is not False or row.get('verification_status')!='reference_only':
            raise ValueError('Supplement cannot self-approve historical membership')
        filename=row['source_file']
        if Path(filename).name!=filename or filename not in dictionary.manifest.get('files',{}):
            raise ValueError('Supplement source must be embedded and pinned')
        if dictionary.manifest['files'][filename]!=row['source_sha256']:
            raise ValueError('Supplement source hash changed')
        if filename not in sources:
            source_path=bundle_path(dictionary,filename)
            sources[filename]=list(csv.DictReader(io.StringIO(source_path.read_text(encoding='utf-8-sig'))))
        candidates=sources[filename]
        method=row['match_method'];name=row['reference_security_name']
        if method=='exact_ticker_industry':
            matches=[x for x in candidates if x.get('Symbol','').replace('^','-')==row['dataset_ticker'] and x.get('industry')==entry['name']
                     and normalized_name(x.get('Name'))==normalized_name(name)]
        elif method=='same_issuer_industry':
            matches=[x for x in candidates if normalized_name(x.get('Name'))==normalized_name(name) and x.get('industry')==entry['name']]
        elif method=='same_issuer_sector':
            matches=[x for x in candidates if normalized_name(x.get('Name'))==normalized_name(name) and x.get('Sector')==entry['name']]
        else:raise ValueError('Unsupported supplemental matching method')
        if not matches:raise ValueError('Supplemental classification lacks its declared source row')
        if row['source_symbol'] not in {x['Symbol'] for x in matches}:
            raise ValueError('Supplement source symbol does not match its evidence')
    return rows


def supplemental_pin(dictionary):
    return digest_file(bundle_path(dictionary,FILE)) if FILE in dictionary.manifest.get('files',{}) else None
