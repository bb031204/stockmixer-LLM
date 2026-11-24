import copy,unittest
from news_fusion.io import write_json,read_records
from news_fusion.source_adapter import producer_hash
import tests_news.test_source_adapter as adapter_tests


class InlineMappingContractTests(unittest.TestCase):
    def test_disagreement_or_self_approval_cannot_enter_downstream(self):
        for change in ['valid','scope','contract','identity','historical']:
            fixture=adapter_tests.SourceAdapterTests();fixture.setUp()
            try:
                row,audit,path=fixture.production()
                audit.update(impact_scope=['company'],classification_contract='dictionary-scope-replacement-1',source_body_hash='b'*64)
                lists={k:[] for k in ['industries','industry_impacts','events','entity_details','scope_evidence','market_scope','impact_scope_evidence']}
                audit.update(lists,industry_dictionary=None)
                details=dict(schema_version='market-information-json-1',canonical_market='US',impact_scope=['company'],
                    classification_contract=audit['classification_contract'],industry_dictionary=None,**lists,
                    historical_security_membership_verified=False,
                    provenance={'source_id':row['source_id'],'url':row['url'],'published_at':row['时间'],'source_body_hash':'b'*64})
                if change=='scope':audit['impact_scope']=['industry']
                if change=='contract':audit['classification_contract']='old'
                if change=='identity':details['provenance']['source_id']='other'
                if change=='historical':details['historical_security_membership_verified']=True
                details['payload_sha256']=producer_hash(details);row['market_information']=details
                audit['record_hash']=producer_hash(row);write_json(path,audit)
                write_json(fixture.source/'data/US/article.json',row)
                manifest=fixture.adapt()
                records=read_records(fixture.root/'adapted/articles.jsonl')
                if change=='valid':self.assertEqual(len(records),1)
                else:
                    self.assertEqual(len(records),0)
                    self.assertEqual(manifest['ready_articles'],0)
            finally:fixture.doCleanups()


if __name__=='__main__':unittest.main()
