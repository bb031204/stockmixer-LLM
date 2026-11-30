import copy,csv,json,pathlib,sys,tempfile,unittest
from types import SimpleNamespace
P=pathlib.Path(r'D:\finance\model\StockMixer+llm\StockMixer');sys.path.insert(0,str(P))
from news_fusion.io import digest_file
from news_fusion.reference_supplement import load_supplement


class ReferenceSupplementTests(unittest.TestCase):
    def fixture(self,root,prefix=''):
        source=root/(prefix+'source.csv');source.write_text('Symbol,Name,industry\nBANK,Example Bank,Banks\n',encoding='utf-8')
        entry={'industry_standard':'TRSR-INDUSTRY','industry_version':'v1','industry_code':'banks','name':'Banks'}
        row={'stock_uid':'NASDAQ:BANK-A','dataset':'NASDAQ','array_index':0,'dataset_ticker':'BANK-A',
             'industry_key':'TRSR:banks',**{k:entry[k] for k in ('industry_standard','industry_version','industry_code')},
             'dictionary_sha256':'dictionary','historical_validity_verified':False,'verification_status':'reference_only',
             'source_file':'source.csv','source_sha256':digest_file(source),'source_symbol':'BANK',
             'reference_security_name':'Example Bank','match_method':'same_issuer_industry'}
        path=root/(prefix+'reference_supplement.jsonl');path.write_text(json.dumps(row)+'\n',encoding='utf-8')
        d=SimpleNamespace(directory=root,sha256='dictionary',by_key={'TRSR:banks':entry},
            manifest={'files':{'source.csv':digest_file(source),'reference_supplement.jsonl':digest_file(path)}})
        return d,row,path,source

    def test_exact_source_backed_issuer_reference(self):
        with tempfile.TemporaryDirectory() as s:
            d,row,_,_=self.fixture(pathlib.Path(s).resolve());self.assertEqual(load_supplement(d),[row])

    def test_panel_embedded_prefix_is_replayed(self):
        with tempfile.TemporaryDirectory() as s:
            d,row,_,_=self.fixture(pathlib.Path(s).resolve(),'relation_');self.assertEqual(load_supplement(d),[row])

    def test_source_tampering_fails(self):
        with tempfile.TemporaryDirectory() as s:
            d,_,_,source=self.fixture(pathlib.Path(s).resolve());source.write_text('corrupted',encoding='utf-8')
            with self.assertRaises(ValueError):load_supplement(d)

    def test_historical_self_approval_fails_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as s:
            d,row,path,_=self.fixture(pathlib.Path(s).resolve());row['historical_validity_verified']=True
            path.write_text(json.dumps(row)+'\n',encoding='utf-8');d.manifest['files'][path.name]=digest_file(path)
            with self.assertRaisesRegex(ValueError,'self-approve'):load_supplement(d)

    def test_source_row_is_required_not_just_any_pinned_file(self):
        with tempfile.TemporaryDirectory() as s:
            d,row,path,_=self.fixture(pathlib.Path(s).resolve());row['industry_key']='TRSR:fake'
            path.write_text(json.dumps(row)+'\n',encoding='utf-8');d.manifest['files'][path.name]=digest_file(path)
            with self.assertRaisesRegex(ValueError,'unknown'):load_supplement(d)


if __name__=='__main__':unittest.main(verbosity=2)
