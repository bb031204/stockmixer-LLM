import json,pathlib,sys,tempfile,unittest
from types import SimpleNamespace
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from news_fusion.cross_classification import load_cross
from news_fusion.io import digest_file

class CrossClassificationTests(unittest.TestCase):
 def fixture(self,root,prefix=''):
  (root/(prefix+'source.csv')).write_text('Symbol,Name,Sector\nONE,Example Corporation,Technology\n',encoding='utf-8')
  (root/(prefix+'targets.csv')).write_text('dataset,array_index,stock_uid,ticker,security_name,instrument_type\nNASDAQ,0,NASDAQ:ONE,ONE,Example Inc.,equity_reference\n',encoding='utf-8')
  entry={'name':'Technology','industry_standard':'SP500-SECTOR','industry_version':'v1','industry_code':'tech'}
  row={'dataset':'NASDAQ','array_index':0,'stock_uid':'NASDAQ:ONE','dataset_ticker':'ONE','industry_key':'SP500-SECTOR:tech',
   **{k:entry[k] for k in ('industry_standard','industry_version','industry_code')},'industry_name':'Technology',
   'dictionary_sha256':'dict','verification_status':'reference_only','historical_validity_verified':False,'valid_from':None,'valid_to':None,
   'target_security_name':'Example Inc.','target_source_file':'targets.csv','source_file':'source.csv','source_classification_field':'Sector',
   'source_security_name':'Example Corporation','source_symbol':'ONE','reference_source_sha256':digest_file(root/(prefix+'source.csv')),
   'match_method':'exact_ticker_and_issuer_name'}
  f=root/(prefix+'cross_classification_memberships.jsonl');f.write_text(json.dumps(row)+'\n',encoding='utf-8')
  d=SimpleNamespace(directory=root,sha256='dict',by_key={'SP500-SECTOR:tech':entry},manifest={'files':{
   k:digest_file(root/(prefix+k)) for k in ('source.csv','targets.csv','cross_classification_memberships.jsonl')}})
  return d,row,f
 def test_source_identity_and_legal_suffix_equivalence(self):
  with tempfile.TemporaryDirectory() as s:
   d,row,_=self.fixture(pathlib.Path(s));self.assertEqual(load_cross(d),[row])
 def test_embedded_evidence_prefix_replays(self):
  with tempfile.TemporaryDirectory() as s:
   d,row,_=self.fixture(pathlib.Path(s),'relation_');self.assertEqual(load_cross(d),[row])
 def test_rehashed_claim_cannot_invent_source_classification(self):
  with tempfile.TemporaryDirectory() as s:
   d,row,f=self.fixture(pathlib.Path(s));row['source_security_name']='Other Company'
   f.write_text(json.dumps(row)+'\n',encoding='utf-8');d.manifest['files']['cross_classification_memberships.jsonl']=digest_file(f)
   with self.assertRaises(ValueError):load_cross(d)
 def test_self_approval_of_historical_validity_is_rejected(self):
  with tempfile.TemporaryDirectory() as s:
   d,row,f=self.fixture(pathlib.Path(s));row['historical_validity_verified']=True
   f.write_text(json.dumps(row)+'\n',encoding='utf-8');d.manifest['files']['cross_classification_memberships.jsonl']=digest_file(f)
   with self.assertRaises(ValueError):load_cross(d)
 def test_source_tampering_is_rejected(self):
  with tempfile.TemporaryDirectory() as s:
   root=pathlib.Path(s);d,_,_=self.fixture(root);(root/'source.csv').write_text('corrupt',encoding='utf-8')
   with self.assertRaises(ValueError):load_cross(d)

if __name__=='__main__':unittest.main()
