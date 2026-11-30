import gc
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from news_fusion.configuration import load_llm_config
from news_fusion.dataset import NewsPanel
from news_fusion.edgar_8k_company import (
    build_source_artifact,
    encode_company_filings,
    load_encoded,
    parse_filings,
    validate_settings,
    validate_source_artifact,
)
from news_fusion.encoder import encode_articles
from news_fusion.final_acceptance import audit_panel
from news_fusion.io import write_json
from news_fusion.pipeline import validate_panel_settings
from news_fusion.relations import build_relations, load_relations
from tests_news.test_pipeline import DATES, FakeBackend, article, build_panel, make_axis


def _filing(
    *,
    accession='0001144204-17-055967',
    cik='0000002034',
    company='ACME Corp',
    accepted_at='2020-03-04T07:30:07-05:00',
    filing_date='2020-03-04',
    items=('2.02', '9.01'),
    stocks=None,
    excerpt='ACME Corporation reported strong quarterly operating revenue and cash flow for the period.',
    excerpt_status='ok',
    acceptance_consistent=True,
    index_sic='5122',
):
    if stocks is None:
        stocks = [{'dataset': 'TEST', 'array_index': 0, 'stock_uid': 'TEST:A', 'ticker': 'A'}]
    return {
        'schema': 'edgar_8k_v1',
        'source_id': 'raw-' + accession,
        'url': 'https://www.sec.gov/Archives/edgar/data/2034/000114420417055967',
        'index_page': f'https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace("-", "")}/{accession}-index.htm',
        'cik': cik,
        'company': company,
        'stocks': stocks,
        'form': '8-K',
        'accession': accession,
        'filing_date': filing_date,
        'accepted_at': accepted_at,
        'accepted_basis': 'sec_index_accepted_us_eastern',
        'submissions_acceptance_raw': accepted_at,
        'acceptance_consistent': acceptance_consistent,
        'items': list(items),
        'index_sic': index_sic,
        'lead_excerpt': excerpt,
        'excerpt_status': excerpt_status,
        'fetched_at': '2026-11-24T14:46:40+00:00',
    }


class Edgar8kCompanyTests(unittest.TestCase):
    def test_validate_settings_accepts_null_and_paths_and_rejects_typos(self):
        validate_settings({'company_features': None, 'source_filings': None})
        validate_settings({'company_features': 'outputs/f', 'source_filings': 'filings_8k.jsonl'})
        with self.assertRaises(ValueError):
            validate_settings({'company_features': None})
        with self.assertRaises(ValueError):
            validate_settings({'company_features': '', 'source_filings': None})

    def test_parse_filings_builds_exact_timestamped_articles_and_company_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            axis, _ = make_axis(root)
            axis.source['tickers'] = ['A', 'B']
            filings_path = root / 'filings_8k.jsonl'
            rows = [
                _filing(accession='0001-17-000001', accepted_at='2020-03-04T07:30:07-05:00'),
                # Same-day after close keeps exact US/Eastern accepted_at
                _filing(accession='0001-17-000002', accepted_at='2020-03-04T17:15:00-05:00',
                        stocks=[{'dataset': 'TEST', 'array_index': 0, 'stock_uid': 'TEST:A', 'ticker': 'A'},
                                {'dataset': 'TEST', 'array_index': 1, 'stock_uid': 'TEST:B', 'ticker': 'B'}]),
                # Skipped: no excerpt
                _filing(accession='0001-17-000003', excerpt=None, excerpt_status='no_item_heading'),
                # Skipped: acceptance mismatch
                _filing(accession='0001-17-000004', acceptance_consistent=False),
                # Skipped: other dataset
                _filing(accession='0001-17-000005', stocks=[{'dataset': 'OTHER', 'array_index': 0, 'stock_uid': 'OTHER:X', 'ticker': 'X'}]),
            ]
            filings_path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            articles, links, stats = parse_filings(filings_path, axis)
            self.assertEqual(stats['raw_filings'], 5)
            self.assertEqual(stats['accepted_filings'], 2)
            self.assertEqual(stats['company_links'], 3)
            self.assertEqual(stats['unique_stocks'], 2)
            self.assertEqual(articles[0]['source_id'], 'edgar8k:0001-17-000001')
            self.assertEqual(articles[0]['publication_precision'], 'second')
            self.assertEqual(articles[0]['availability_basis'], 'retrospective_sec_edgar_8k')
            self.assertEqual(articles[0]['impact_scope'], ['company'])
            self.assertEqual(links[0]['valid_from'], '2020-03-04')
            self.assertEqual(links[0]['evidence_type'], 'explicit')

    def test_parse_filings_rejects_axis_identity_mismatch_and_future_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            axis, _ = make_axis(root)
            axis.source['tickers'] = ['A', 'B']
            bad_idx = root / 'bad_idx.jsonl'
            bad_idx.write_text(
                json.dumps(_filing(stocks=[{'dataset': 'TEST', 'array_index': 1, 'stock_uid': 'TEST:A', 'ticker': 'A'}])) + '\n',
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'axis'):
                parse_filings(bad_idx, axis)

            future = root / 'future.jsonl'
            future.write_text(json.dumps(_filing(accepted_at='2099-01-01T10:00:00-05:00')) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'future'):
                parse_filings(future, axis)

    def test_build_encode_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            axis, _ = make_axis(root)
            axis.source['tickers'] = ['A', 'B']
            filings_path = root / 'filings_8k.jsonl'
            filings_path.write_text(json.dumps(_filing()) + '\n', encoding='utf-8')
            source_dir = root / '8k_source'
            source_man = build_source_artifact(filings_path, axis, source_dir)
            self.assertEqual(source_man['articles'], 1)
            validate_source_artifact(source_dir, axis)
            feat_dir = root / '8k_features'
            encode_company_filings(source_dir, FakeBackend(), feat_dir, root / 'cache')
            records, vectors, links, info = load_encoded(feat_dir, axis)
            try:
                self.assertEqual(len(records), 1)
                self.assertEqual(vectors.shape, (1, 768))
                self.assertEqual(len(links), 1)
                self.assertEqual(info['articles'], 1)
            finally:
                del vectors
                gc.collect()

    def test_panel_build_audit_and_observed_pit_rejection(self):
        project_root = Path(__file__).resolve().parents[1]
        real_cfg = load_llm_config(project_root / 'configs/llm.yaml')
        self.assertIn('edgar_8k_company', real_cfg)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            axis, schedule = make_axis(root)
            axis.source['tickers'] = ['A', 'B']

            # Base article feature directory (minimal general news fixture)
            feat_dir = root / 'base_features'
            base_art = article('base1', publication='2020-03-05T18:00:00Z')
            provenance = {'mode': 'verified_snapshot', 'snapshot_manifest_sha256': 'd' * 64}
            encode_articles([base_art], FakeBackend(), feat_dir, root / 'base_cache', input_provenance=provenance)

            # Frozen historical relations fixture (empty links to verify relations_hash isn't mutated)
            rel_dir = root / 'relations'
            build_relations(
                axis, [base_art], [None, None, None], rel_dir, provenance,
                policy={'version': 'evidence_mapping_v3', 'industry_min_confidence': 0.75},
            )
            rel_links, rel_members, _ = load_relations(rel_dir, axis)

            # EDGAR 8-K company artifact covering train, valid, and test splits
            filings_path = root / 'filings_8k.jsonl'
            filings = [
                _filing(accession='0001-20-000001', accepted_at='2020-03-05T10:00:00-05:00'),
                _filing(accession='0001-20-000002', accepted_at='2020-03-11T10:00:00-04:00'),
                _filing(accession='0001-20-000003', accepted_at='2020-03-13T10:00:00-04:00'),
            ]
            filings_path.write_text(''.join(json.dumps(r) + '\n' for r in filings), encoding='utf-8')
            comp_src = root / '8k_source'
            comp_feat = root / '8k_features'
            build_source_artifact(filings_path, axis, comp_src)
            encode_company_filings(comp_src, FakeBackend(), comp_feat, root / '8k_cache')

            # observed_pit must reject retrospective EDGAR 8-K company features
            with self.assertRaisesRegex(ValueError, 'observed_pit'):
                build_panel(
                    axis, schedule, feat_dir, rel_links, rel_members, root / 'bad_pit_panel',
                    mode='observed_pit', projection='random_projection', components=8, edgar_8k_company=comp_feat,
                )

            panel_dir = root / 'panel'
            manifest = build_panel(
                axis, schedule, feat_dir, rel_links, rel_members, panel_dir,
                mode='retrospective', projection='random_projection', components=8, edgar_8k_company=comp_feat,
                relations_artifact=rel_dir,
            )
            self.assertEqual(manifest['edgar_8k_company']['articles'], 3)
            self.assertTrue((panel_dir / 'edgar_8k_company_links.jsonl').exists())

            panel = None
            try:
                panel = NewsPanel(panel_dir)
                self.assertTrue(panel.masks['company'][0].any())
                self.assertEqual(panel.masks['company'][1].sum(), 0)
                # Relations manifest hash must remain intact when EDGAR company links are added
                panel.assert_historical_relations()

                enc = panel.manifest['article_encoder']
                cfg = {
                    'pipeline': {'data_protocol': 'original', 'minimum_training_cells': 1, 'industry_membership_mode': 'verified_historical'},
                    'panel': {
                        'mode': 'retrospective', 'decision_lookback': 2, 'lookback_sessions': 5,
                        'simulated_latency_seconds': 0, 'decay_tau_sessions': 3.0,
                        'relation_time_basis': 'decision_and_event',
                        'projection': 'random_projection', 'projection_components': 8, 'projection_seed': 1234,
                    },
                    'fusion': {'enabled_channels': ['company'], 'news_dim': 16},
                    'finbert': {'model_id': enc.get('model_id'), 'max_length': enc.get('max_length'), 'pooling': enc.get('embedding_method')},
                    'edgar_8k_company': {'company_features': str(comp_feat), 'source_filings': str(filings_path)},
                }
                validate_panel_settings(panel, cfg, axis)

                bad_cfg = dict(cfg, edgar_8k_company={'company_features': None, 'source_filings': None})
                with self.assertRaisesRegex(ValueError, 'edgar_8k_company'):
                    validate_panel_settings(panel, bad_cfg, axis)

                data = SimpleNamespace(
                    axis=axis,
                    arrays={'mask': np.ones((2, len(DATES)), dtype=float)},
                    split=SimpleNamespace(lookback=2, steps=1, targets=lambda split: np.array({'train': [1, 2, 3], 'valid': [4, 5], 'test': [6]}[split])),
                )
                audit = audit_panel(panel, data, cfg, feat_dir)
                self.assertTrue(audit['ready'], audit['blockers'])
                self.assertEqual(audit['coverage']['company']['train']['valid_price_label_cells'], 2)
            finally:
                if panel is not None:
                    panel.features.clear()
                    panel.masks.clear()
                    del panel
                gc.collect()

    def test_build_script_source_only_cli(self):
        project_root = Path(__file__).resolve().parents[1]
        script_path = project_root / 'scripts/26_build_edgar_8k_company.py'
        spec = importlib.util.spec_from_file_location('build_edgar_8k_company_cli', script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            axis_dir = root / 'axes'
            axis_dir.mkdir()
            write_json(axis_dir / 'NASDAQ.json', {
                'dataset': 'NASDAQ', 'stock_uids': ['NASDAQ:A', 'NASDAQ:B'], 'trading_dates': DATES,
                'train_end_idx': 4, 'valid_end_idx': 6, 'source_sha256': {},
            })
            filings_path = root / 'filings_8k.jsonl'
            filings_path.write_text(
                json.dumps(_filing(stocks=[{'dataset': 'NASDAQ', 'array_index': 0, 'stock_uid': 'NASDAQ:A', 'ticker': 'A'}])) + '\n',
                encoding='utf-8',
            )
            llm_cfg_path = root / 'llm.yaml'
            llm_cfg_path.write_text((project_root / 'configs/llm.yaml').read_text(encoding='utf-8'), encoding='utf-8')
            base_cfg_path = root / 'stockmixer.yaml'
            base_cfg_path.write_text(json.dumps({
                'market_name': 'NASDAQ',
                'data': {'axis_dir': str(axis_dir)},
                'llm': {'config': str(llm_cfg_path)},
            }), encoding='utf-8')
            (root / 'outputs').mkdir(parents=True, exist_ok=True)
            src_out = root / 'outputs/cli_source'
            orig_load, orig_project = mod.Axis.load, mod.PROJECT
            try:
                def fake_load(p):
                    ax = orig_load(p)
                    ax.source['tickers'] = ['A', 'B']
                    return ax
                mod.Axis.load = staticmethod(fake_load)
                mod.PROJECT = root
                mod.main(['--config', str(base_cfg_path), '--dataset', 'NASDAQ', '--filings', str(filings_path), '--source-output', str(src_out), '--source-only'])
            finally:
                mod.Axis.load, mod.PROJECT = orig_load, orig_project
            self.assertTrue((src_out / 'manifest.json').exists())


if __name__ == '__main__':
    unittest.main()
