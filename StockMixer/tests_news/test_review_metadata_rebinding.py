import copy,importlib.util,pathlib,sys,unittest
P=pathlib.Path(r'D:\finance\model\StockMixer+llm\StockMixer');sys.path.insert(0,str(P))
spec=importlib.util.spec_from_file_location('rebinder',P/'scripts/23_rebind_news_reviews.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
from news_fusion.sample_review import claim_pin


class RebindingTests(unittest.TestCase):
    def test_metadata_hash_change_preserves_original_review_and_exclusions(self):
        before={'source_id':'one','source_record_hash':'old','input_text_hash':'text','impact_scope':['company'],
                'industry_impacts':[],'market_scope':[],'scope_evidence':[],'upstream_analysis':{'content_hash':'body'}}
        after=dict(before,source_record_hash='new');review={'source_id':'one','claim_pin':claim_pin(before),
            'exclude_channels':['industry'],'reviewed_at':'2026-11-18T00:00:00Z','reviewed_by':'Codex'}
        row=module.rebind_row(review,before,after)
        self.assertEqual(row['claim_pin'],claim_pin(after));self.assertEqual(row['exclude_channels'],['industry'])
        self.assertEqual(row['reviewed_at'],review['reviewed_at']);self.assertFalse(row['metadata_rebinding']['new_human_approval'])

    def test_changed_text_or_claims_require_re_review(self):
        before={'source_id':'one','source_record_hash':'old','input_text_hash':'text','industry_impacts':[]}
        review={'claim_pin':claim_pin(before)}
        for after in (dict(before,input_text_hash='different'),dict(before,industry_impacts=[{'industry_key':'new'}])):
            with self.assertRaisesRegex(ValueError,'re-review'):module.rebind_row(review,before,after)


if __name__=='__main__':unittest.main(verbosity=2)
