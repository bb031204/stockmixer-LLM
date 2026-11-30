"""Replay exact source-backed supplementary classifications; no historical promotion."""
import csv,json,re
from html.parser import HTMLParser
from datetime import datetime,timezone
from .reference_supplement import bundle_path,reference_catalog
from .cross_classification import legal_name
from .io import digest_file

FILE='additional_reference_memberships.jsonl'


def ticker_key(value):
    # Preserve the class letter. This is not stripping all ticker punctuation.
    return re.sub(r'^([A-Z]+)\.([AB])$',r'\1-\2',value)


def index_issuer_sic(source,cik,name=None):
    class Companies(HTMLParser):
        def __init__(self):super().__init__();self.depth=0;self.parts=[];self.blocks=[]
        def handle_starttag(self,tag,attrs):
            attrs=dict(attrs)
            if tag=='div':
                if self.depth:self.depth+=1
                elif 'companyInfo' in attrs.get('class','').split():self.depth=1;self.parts=[]
        def handle_endtag(self,tag):
            if tag=='div' and self.depth:
                self.depth-=1
                if not self.depth:self.blocks.append(' '.join(' '.join(self.parts).split()))
        def handle_data(self,value):
            if self.depth:self.parts.append(value)
    parser=Companies();parser.feed(source);codes=set()
    for block in parser.blocks:
        identity=re.match(r'(.+?)\s*\((?:Filer|Subject|Reporting)\)\s+CIK\s*:\s*0*(\d+)\b',block)
        if not identity or int(identity[2])!=int(cik) or (name is not None and legal_name(identity[1])!=legal_name(name)):continue
        matches=re.findall(r'\bSIC\s*:\s*(\d{4})\b',block)
        codes.update(matches)
    return next(iter(codes)) if len(codes)==1 else None


def load_additional(dictionary):
    if not hasattr(dictionary,'manifest') or FILE not in dictionary.manifest.get('files',{}):return []
    rows=[json.loads(s) for s in bundle_path(dictionary,FILE).read_text(encoding='utf-8').splitlines() if s]
    catalog=reference_catalog(dictionary);tables={};seen=set()
    def table(filename):
        if filename not in tables:
            path=bundle_path(dictionary,filename)
            if filename.endswith('.json'):tables[filename]=json.loads(path.read_text(encoding='utf-8-sig'))
            else:
                with path.open(encoding='utf-8-sig',newline='') as f:tables[filename]=list(csv.DictReader(f))
        return tables[filename]
    for row in rows:
        target=catalog.get(row['stock_uid']);entry=dictionary.by_key.get(row['industry_key'])
        if (target is None or type(row.get('array_index')) is not int or row['array_index']!=int(target['array_index'])
                or row['dataset']!=target['dataset'] or row['dataset_ticker']!=target['ticker']
                or row['target_security_name']!=target['security_name']):raise ValueError('Additional reference target identity mismatch')
        if entry is None or row['dictionary_sha256']!=dictionary.sha256 or any(row[k]!=entry[k] for k in ('industry_standard','industry_version','industry_code')) or row['industry_name']!=entry['name']:
            raise ValueError('Additional reference dictionary identity mismatch')
        if row.get('verification_status')!='reference_only' or row.get('historical_validity_verified') is not False or row.get('valid_from') is not None or row.get('valid_to') is not None:
            raise ValueError('Additional reference cannot self-approve historical validity')
        stamp=datetime.fromisoformat(row['known_from'].replace('Z','+00:00'))
        if stamp.tzinfo is None or stamp>datetime.now(timezone.utc):raise ValueError('Invalid additional reference observation time')
        if row.get('reference_date')!=stamp.date().isoformat():raise ValueError('Reference date must be its measured observation date')
        identity=(row['stock_uid'],row['industry_standard'],row['industry_version'])
        if identity in seen:raise ValueError('Duplicate additional reference classification')
        seen.add(identity)
        if 'fund' in target['instrument_type'].lower() or 'etf' in target['instrument_type'].lower():
            raise ValueError('Fund portfolio exposure cannot be inferred from issuer classification')
        filename=row['source_file']
        if dictionary.manifest.get('files',{}).get(filename)!=row['reference_source_sha256']:raise ValueError('Additional reference source changed')
        method=row['match_method'];source=table(filename)
        if method=='sec_current_ticker_issuer_sic':
            listed=table(row['listing_source_file'])
            listings=[dict(zip(listed['fields'],r)) for r in listed['data']]
            cik=int(row['cik']);symbol=ticker_key(row['dataset_ticker'])
            matches=[r for r in listings if int(r['cik'])==cik and r['ticker']==symbol
                     and legal_name(r['name'])==legal_name(target['security_name'])]
            expected_url='https://data.sec.gov/submissions/CIK'+str(cik).zfill(10)+'.json'
            if (len(matches)!=1 or int(source.get('cik',-1))!=cik or symbol not in source.get('tickers',[])
                    or legal_name(source.get('name',''))!=legal_name(target['security_name'])
                    or source['name']!=row['source_security_name'] or row['source_symbol']!=symbol
                    or row['industry_standard']!='SEC-SIC'
                    or row['source_url']!=expected_url):raise ValueError('SEC issuer/ticker/SIC source does not support reference')
            code=str(source.get('sic'))
            if row.get('sic_index_file'):
                index=bundle_path(dictionary,row['sic_index_file'])
                if digest_file(index)!=row['sic_index_sha256']:raise ValueError('SEC SIC index changed')
                code=index_issuer_sic(index.read_text(encoding='utf-8',errors='replace'),cik,source['name'])
            if code!=row['industry_code']:raise ValueError('SEC SIC is missing or belongs to another filing participant')
        elif method=='exact_share_class_ticker_and_issuer_sector':
            matches=[r for r in source if ticker_key(r['Symbol'])==ticker_key(target['ticker'])
                     and legal_name(r['Name'])==legal_name(target['security_name'])
                     and r['Sector']==entry['name']]
            if (len(matches)!=1 or row['industry_standard']!='SP500-SECTOR'
                    or matches[0]['Symbol']!=row['source_symbol'] or matches[0]['Name']!=row['source_security_name']):
                raise ValueError('Share-class sector reference lacks exact source support')
        else:raise ValueError('Unknown additional reference method')
    return rows
