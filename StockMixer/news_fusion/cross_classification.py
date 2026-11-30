"""Additional reference taxonomies with exact source security and issuer evidence."""
import csv,json,re
from collections import defaultdict
from .reference_supplement import bundle_path,normalized_name
from .io import digest_file

FILE='cross_classification_memberships.jsonl'

def legal_name(value):
    # Only legal suffixes; do not erase business words, parent/subsidiary identity or fund names.
    value=re.sub(r'\b(?:incorporated|inc|corporation|corp|limited|ltd|plc|company|co)\b',' ',str(value).casefold())
    return normalized_name(value)

def load_cross(dictionary):
    if not hasattr(dictionary,'manifest') or FILE not in dictionary.manifest.get('files',{}):return []
    rows=[json.loads(s) for s in bundle_path(dictionary,FILE).read_text(encoding='utf-8').splitlines() if s]
    sources={};seen=set();by_stock=defaultdict(set)
    def table(filename):
        if filename not in sources:
            with bundle_path(dictionary,filename).open(encoding='utf-8-sig',newline='') as f:sources[filename]=list(csv.DictReader(f))
        return sources[filename]
    for row in rows:
        if type(row.get('array_index')) is not int or row['array_index']<0:raise ValueError('Invalid cross-reference array index')
        key=row['industry_key'];entry=dictionary.by_key.get(key)
        if entry is None or row['dictionary_sha256']!=dictionary.sha256:raise ValueError('Cross-reference dictionary changed')
        expected_field={'SP500-SECTOR':'Sector','TRSR-INDUSTRY':'industry'}.get(entry['industry_standard'])
        if expected_field is None or row['source_classification_field']!=expected_field:
            raise ValueError('Cross-reference source column does not match its classification standard')
        if row.get('verification_status')!='reference_only' or row.get('historical_validity_verified') is not False or row.get('valid_from') is not None or row.get('valid_to') is not None:
            raise ValueError('Cross-reference cannot self-approve historical validity')
        if row['match_method']!='exact_ticker_and_issuer_name':raise ValueError('Unknown cross-reference identity method')
        identity=(row['stock_uid'],key)
        if identity in seen:raise ValueError('Duplicate cross-classification membership')
        seen.add(identity)
        target=[x for x in table(row['target_source_file']) if x['dataset']==row['dataset'] and x['stock_uid']==row['stock_uid']
                and int(x['array_index'])==row['array_index'] and x['ticker']==row['dataset_ticker']]
        if len(target)!=1 or target[0]['security_name']!=row['target_security_name'] or any(k in target[0]['instrument_type'].lower() for k in ('fund','etf')):
            raise ValueError('Cross-reference target security evidence missing or fund exposure unknown')
        if dictionary.manifest.get('files',{}).get(row['source_file'])!=row['reference_source_sha256']:raise ValueError('Cross-reference source changed')
        matches=[x for x in table(row['source_file']) if x['Symbol'].replace('^','-')==row['dataset_ticker']
                and legal_name(x['Name'])==legal_name(row['target_security_name'])
                and x[row['source_classification_field']]==entry['name']]
        if len(matches)!=1 or matches[0]['Name']!=row['source_security_name'] or matches[0]['Symbol']!=row['source_symbol']:raise ValueError('Cross-reference issuer/classification is not source supported')
        if any(row[k]!=entry[k] for k in ('industry_standard','industry_version','industry_code')) or row['industry_name']!=entry['name']:
            raise ValueError('Cross-reference classification identity mismatch')
        by_stock[(row['stock_uid'],row['industry_standard'],row['industry_version'])].add(row['industry_code'])
    if any(len(v)>1 for v in by_stock.values()):raise ValueError('Conflicting cross-classification source codes')
    return rows
