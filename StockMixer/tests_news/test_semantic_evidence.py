import copy,hashlib,json,pathlib,sys,unittest
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
from news_fusion.semantic_evidence import semantic_claim
from news_fusion.upstream import industry_impact

class SemanticEvidenceTests(unittest.TestCase):
    def fixture(self):
        quote='Chip demand weakened while prices declined.'
        claim={'scope':'industry','quote':quote,'rationale':'The change affects chip producers across this sector.','confidence':.9}
        impact={'industry_key':'SEC-SIC:3674','industry_name_original':'chips','quote':quote,'grounding_policy':'semantic_evidence_v2','scope_judgment':claim}
        audit={'source_id':'one','record_hash':'record','impact_scope':['industry'],'impact_scope_evidence':[claim],
            'industry_impacts':[impact],'industry_dictionary':{'grounding_policy':'semantic_evidence_v2','candidate_keys':['SEC-SIC:3674']}}
        raw=json.dumps(audit)
        a={'source_id':'one','source_record_hash':'record','impact_scope':['industry'],'title':'','summary':quote,
            'upstream_analysis':{'record_hash':'record','audit':{'record_hash_matches':True,'sha256':hashlib.sha256(raw.encode()).hexdigest()},
                'bound_source_evidence':{'audit_json':raw}}}
        return a,impact

    def test_bound_raw_and_adapted_claim_replay(self):
        a,item=self.fixture();self.assertTrue(semantic_claim(a,item,'industry'))
        self.assertTrue(semantic_claim(a,industry_impact(item),'industry'))

    def test_modified_source_or_judgment_rejected(self):
        a,item=self.fixture();a['summary']='Unrelated company announcement.'
        self.assertFalse(semantic_claim(a,item,'industry'))
        a,item=self.fixture();item=copy.deepcopy(item);item['scope_judgment']['confidence']=1
        self.assertFalse(semantic_claim(a,item,'industry'))

    def test_semantic_flag_without_pinned_audit_is_not_approval(self):
        a,item=self.fixture();a['upstream_analysis']['bound_source_evidence']={}
        self.assertFalse(semantic_claim(a,item,'industry'))

if __name__=='__main__':unittest.main()
