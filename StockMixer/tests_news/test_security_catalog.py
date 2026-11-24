import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

from news_fusion.io import digest_file, file_manifest, write_json
from news_fusion.security_catalog import build_catalog, load_catalog, lookup, select_name, source_candidates, symbol


class SecurityCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = self.root / 'sources'
        self.sources.mkdir()

    def fixture_source(self, rows=None):
        rows = rows or [{'Symbol': 'AAA', 'Name': 'Historical Alpha, Inc.'}, {'Symbol': 'AAA^B', 'Name': 'Historical Alpha, Inc.'}]
        path = self.sources / 'names.csv'
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['Symbol', 'Name'])
            writer.writeheader(); writer.writerows(rows)
        sources = [{'id': 'fixture', 'file': 'names.csv', 'parser': 'nasdaq_company_csv', 'sha256': digest_file(path),
            'url': 'https://example.test/archive/names.csv', 'retrieved_at': '2026-11-19T00:00:00Z',
            'priority': 20, 'market': 'NASDAQ', 'reference_date': '2016-11-15', 'date_basis': 'synthetic fixture date'}]
        write_json(self.sources / 'sources.json', sources)
        write_json(self.sources / 'manifest.json', {'kind': 'security_name_source_bundle_v1', 'files': file_manifest(self.sources)})

    def project_fixture(self, tickers=None):
        tickers = tickers or ['AAA', 'AAA-B']
        (self.root / 'docs').mkdir()
        (self.root / 'news_assets/axes').mkdir(parents=True)
        identities = []
        for dataset in ('NASDAQ', 'NYSE', 'SP500'):
            uids = [dataset + ':' + ticker for ticker in tickers]
            write_json(self.root / 'news_assets/axes' / (dataset + '.json'), {'dataset': dataset, 'stock_uids': uids,
                'tickers': tickers, 'trading_dates': ['2016-01-04', '2016-11-15', '2017-01-03'],
                'train_end_idx': 1, 'valid_end_idx': 2, 'source_sha256': {}})
            for index, ticker in enumerate(tickers):
                identities.append({'dataset': dataset, 'array_index': index, 'stock_uid': uids[index], 'ticker': ticker,
                    'company_name': '', 'wikidata_id': '', 'date_start': '2016-01-04', 'date_end': '2017-01-03'})
        with (self.root / 'docs/stock_identity_mapping.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(identities[0]))
            writer.writeheader(); writer.writerows(identities)

    def test_preferred_punctuation_does_not_collapse_share_classes(self):
        self.assertEqual(symbol('AAA^B'), 'AAA-B')
        self.assertEqual(symbol('AAA-B'), 'AAA-B')
        self.assertNotEqual(symbol('AAA.B'), symbol('AAA-B'))
        self.assertNotEqual(symbol('AAA'), symbol('AAA^B'))

    def test_source_hash_tampering_is_rejected(self):
        self.fixture_source()
        (self.sources / 'names.csv').write_text('invented', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            source_candidates(self.sources)

    def test_equal_priority_conflicting_companies_are_not_guessed(self):
        identity = {'ticker': 'AAA', 'stock_uid': 'NASDAQ:AAA', 'dataset': 'NASDAQ', 'date_start': '2013-01-01', 'date_end': '2017-12-31'}
        first = {'ticker': 'AAA', 'name': 'Alpha', 'source_id': 'one', 'source_locator': '1', 'base_priority': 20, 'source_market': 'NASDAQ'}
        second = dict(first, name='Different issuer', source_id='two')
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            select_name(identity, [first, second])

    def test_current_name_cannot_replace_a_higher_priority_historical_reference(self):
        identity = {'ticker': 'AAA', 'stock_uid': 'NASDAQ:AAA', 'dataset': 'NASDAQ', 'date_start': '2013-01-01', 'date_end': '2017-12-31'}
        old = {'ticker': 'AAA', 'name': 'Historical Alpha', 'source_id': 'old', 'source_locator': '1', 'base_priority': 20}
        current = dict(old, name='Potentially reused ticker issuer', source_id='new', base_priority=50)
        chosen, candidates = select_name(identity, [current, old])
        self.assertEqual(chosen['name'], 'Historical Alpha')
        self.assertEqual(len(candidates), 2)

    def test_out_of_sample_reused_ticker_cannot_override_in_sample_name(self):
        identity = {'ticker': 'AAA', 'stock_uid': 'NASDAQ:AAA', 'dataset': 'NASDAQ', 'date_start': '2013-01-01', 'date_end': '2017-12-31'}
        old = {'ticker': 'AAA', 'name': 'Historical Alpha', 'source_id': 'old', 'source_locator': '1', 'base_priority': 20, 'source_date': '2016-11-15'}
        future = dict(old, name='New ETF using same ticker', source_id='future', base_priority=5, source_date='2020-01-01')
        chosen, candidates = select_name(identity, [future, old])
        self.assertEqual(chosen['name'], 'Historical Alpha')

    def test_full_build_keeps_every_axis_and_never_auto_approves_company_news(self):
        self.fixture_source(); self.project_fixture()
        summaries = build_catalog(self.root, self.sources, self.root / 'catalog')
        rows, manifest = load_catalog(self.root / 'catalog', self.root)
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(summary['unresolved_name_rows'] == 0 for summary in summaries.values()))
        self.assertTrue(all(not row['company_news_auto_approved'] and not row['historical_period_verified'] for row in rows))
        self.assertEqual(lookup(self.root / 'catalog', 'NYSE', 'AAA-B', self.root)['array_index'], 1)
        self.assertEqual(lookup(self.root / 'catalog', 'NASDAQ', 'AAA', self.root)['issuer_or_fund_name'], 'Historical Alpha, Inc.')
        self.assertEqual(lookup(self.root / 'catalog', 'NYSE', 'AAA-B', self.root)['instrument_type'], 'preferred_stock_reference')

    def test_unresolved_name_stays_empty_and_is_reported(self):
        self.fixture_source(); self.project_fixture(['MISSING'])
        summaries = build_catalog(self.root, self.sources, self.root / 'catalog')
        rows, manifest = load_catalog(self.root / 'catalog', self.root)
        self.assertFalse(manifest['all_names_resolved'])
        self.assertTrue(all(row['issuer_or_fund_name'] is None for row in rows))
        self.assertEqual(summaries['NASDAQ']['unresolved_name_rows'], 1)

    def test_mutated_axis_invalidates_lookup(self):
        self.fixture_source(); self.project_fixture()
        build_catalog(self.root, self.sources, self.root / 'catalog')
        path = self.root / 'news_assets/axes/NASDAQ.json'
        raw = json.loads(path.read_text()); raw['stock_uids'].reverse(); write_json(path, raw)
        with self.assertRaisesRegex(ValueError, 'axis changed'):
            load_catalog(self.root / 'catalog', self.root)


if __name__ == '__main__':
    unittest.main()
