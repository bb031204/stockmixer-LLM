import unittest
import test_source_adapter as fixture
from news_fusion.source_adapter import Snapshot,adapt_one


class ReadyJSONTests(fixture.SourceAdapterTests):
    def test_us_view_with_identical_canonical_global_mirror_is_accepted(self):
        row,_,_=self.production(market='GLOBAL')
        record,_,_=adapt_one(Snapshot(self.source,('US',)),row,{'US'})
        self.assertEqual(record['market'],'GLOBAL')
        self.assertNotIn('canonical_market_conflicts_with_views',record['adapter_errors'])

    def test_missing_canonical_global_mirror_still_requires_review(self):
        row,_,_=self.production(market='GLOBAL')
        (self.source/'data/GLOBAL'/(row['source_id']+'.json')).unlink()
        record,_,_=adapt_one(Snapshot(self.source,('US',)),row,{'US'})
        self.assertIn('canonical_market_conflicts_with_views',record['adapter_errors'])


if __name__=='__main__':unittest.main(verbosity=2)
