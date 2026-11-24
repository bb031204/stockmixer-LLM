import copy,csv,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from news_fusion.io import digest_file
from news_fusion.additional_reference import load_additional,index_issuer_sic,FILE,ticker_key
from news_fusion.semantic_evidence import industry_selection
from news_fusion.industry_mapping import verify_reference_tables


class MappingEnrichmentTests(unittest.TestCase):
    def fixture(self,root):
        target={'dataset':'NASDAQ','stock_uid':'NASDAQ:ONE','array_index':0,'ticker':'ONE',
                'security_name':'Example Corporation','instrument_type':'equity_reference'}
        with (root/'reference_security_catalog.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(target));w.writeheader();w.writerow(target)
        (root/'source.json').write_text(json.dumps({'cik':'1','name':'Example Corp','tickers':['ONE'],'sic':'3674'}),encoding='utf-8')
        (root/'listing.json').write_text(json.dumps({'fields':['cik','name','ticker','exchange'],'data':[[1,'Example Corp','ONE','Nasdaq']]}),encoding='utf-8')
        entry={'key':'SEC-SIC:3674','industry_standard':'SEC-SIC','industry_version':'EDGAR-SIC','industry_code':'3674','name':'SEMICONDUCTORS'}
        row={'dataset':'NASDAQ','stock_uid':'NASDAQ:ONE','array_index':0,'dataset_ticker':'ONE','target_security_name':'Example Corporation',
             'industry_key':entry['key'],'dictionary_sha256':'dict',**{k:entry[k] for k in ('industry_standard','industry_version','industry_code')},
             'industry_name':entry['name'],'historical_validity_verified':False,'verification_status':'reference_only','valid_from':None,'valid_to':None,
             'known_from':'2026-01-01T00:00:00+00:00','reference_date':'2026-01-01','cik':'1','source_symbol':'ONE','source_security_name':'Example Corp',
             'source_file':'source.json','reference_source_sha256':digest_file(root/'source.json'),'listing_source_file':'listing.json',
             'source_url':'https://data.sec.gov/submissions/CIK0000000001.json','match_method':'sec_current_ticker_issuer_sic'}
        (root/FILE).write_text(json.dumps(row)+'\n',encoding='utf-8')
        d=SimpleNamespace(directory=root,sha256='dict',by_key={entry['key']:entry},manifest={'files':{p.name:digest_file(p) for p in root.iterdir()}})
        return d,row

    def change(self,root,d,row):
        (root/FILE).write_text(json.dumps(row)+'\n',encoding='utf-8');d.manifest['files'][FILE]=digest_file(root/FILE)

    def test_official_reference_replays_without_historical_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            d,r=self.fixture(Path(tmp));self.assertEqual(load_additional(d),[r])

    def test_rehashed_target_array_or_name_change_is_rejected(self):
        for key,value in [('array_index',True),('array_index',1),('target_security_name','Other Company'),('cik','2')]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);d,r=self.fixture(root);r[key]=value;self.change(root,d,r)
                with self.assertRaises(ValueError):load_additional(d)

    def test_rehashed_sic_change_cannot_create_classification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);d,r=self.fixture(root)
            source=json.loads((root/'source.json').read_text());source['sic']='9999';(root/'source.json').write_text(json.dumps(source))
            d.manifest['files']['source.json']=digest_file(root/'source.json');r['reference_source_sha256']=digest_file(root/'source.json');self.change(root,d,r)
            with self.assertRaisesRegex(ValueError,'SIC'):load_additional(d)

    def test_fund_or_historical_self_approval_is_rejected(self):
        for key,value in [('historical_validity_verified',True),('valid_from','2013-01-01')]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);d,r=self.fixture(root);r[key]=value;self.change(root,d,r)
                with self.assertRaisesRegex(ValueError,'historical'):load_additional(d)

    def test_exact_share_class_is_preserved(self):
        self.assertEqual(ticker_key('ONE.B'),'ONE-B')
        self.assertNotEqual(ticker_key('ONE.A'),ticker_key('ONE.B'))
        self.assertNotEqual(ticker_key('ONE'),ticker_key('ONE.B'))

    def test_sic_from_other_filer_is_not_assigned_to_subject(self):
        page='<div class="companyInfo">Unrelated Bank (Filer) CIK: 2 SIC: 6022</div><div class="companyInfo">Example Corp (Subject) CIK: 1</div>'
        self.assertIsNone(index_issuer_sic(page,1,'Example Corporation'))
        page=page.replace('CIK: 1</div>','CIK: 1 SIC: 3674</div>')
        self.assertEqual(index_issuer_sic(page,1,'Example Corporation'),'3674')

    def test_historical_master_rejects_other_filers_sic(self):
        from news_fusion.master_data import index_fields
        page='<div>Filing Date 2015-01-01</div><div class="companyInfo"><span>Other Corp (Filer) CIK: 2</span><p>SIC: 6022 State Commercial Banks</p></div><div class="companyInfo"><span>Example Corp (Filer) CIK: 1</span><p>SIC: 3674 Semiconductors</p></div>'
        with self.assertRaisesRegex(ValueError,'target CIK'):index_fields(page,'1')

    def test_source_column_and_etf_cannot_fake_industry_membership(self):
        from tests_news.test_cross_classification import CrossClassificationTests
        from news_fusion.cross_classification import load_cross
        for mode in ['column','etf']:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);d,row,path=CrossClassificationTests().fixture(root)
                if mode=='column':
                    row['source_classification_field']='Name';path.write_text(json.dumps(row)+'\n',encoding='utf-8')
                    d.manifest['files'][path.name]=digest_file(path)
                else:
                    target=root/'targets.csv';target.write_text(target.read_text().replace('equity_reference','etf'))
                    d.manifest['files']['targets.csv']=digest_file(target)
                with self.assertRaises(ValueError):load_cross(d)

    def test_semantic_claim_cannot_fall_back_to_keyword_overlap(self):
        d=SimpleNamespace(selection_valid=lambda *a:True,evidence_matches=lambda *a:True)
        self.assertFalse(industry_selection(d,{}, {'grounding_policy':'semantic_evidence_v2'},'key','quote','name'))
        self.assertTrue(industry_selection(d,{}, {},'key','quote','name'))

    def test_rehashed_reference_membership_is_independently_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'manifest.json').write_text(json.dumps({'mapping_schema_version':2}))
            (root/'NASDAQ_reference_experiment_memberships.jsonl').write_text(json.dumps({'stock_uid':'NASDAQ:WRONG'})+'\n')
            with patch('news_fusion.reference_membership.memberships',return_value=[{'stock_uid':'NASDAQ:ONE'}]):
                with self.assertRaisesRegex(ValueError,'independently replayed'):
                    verify_reference_tables(root,SimpleNamespace(manifest={'created_at':'2026-01-01'}),{'NASDAQ':object()},None,None)


if __name__=='__main__':unittest.main()
