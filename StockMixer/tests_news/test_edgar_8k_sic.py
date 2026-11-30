import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from news_fusion.configuration import load_llm_config
from news_fusion.dataset import NewsPanel
from news_fusion.edgar_8k_sic import (
    VALIDITY_BASIS,
    build_artifact,
    derive_memberships,
    merge_memberships,
    parse_observations,
    validate_settings,
    verify_artifact,
)
from news_fusion.encoder import encode_articles
from news_fusion.industry_dictionary import IndustryDictionary
from news_fusion.io import digest, digest_file, file_manifest, write_json, write_records
from news_fusion.panel import build_panel, relationship_valid
from news_fusion.pipeline import validate_news_protocol, validate_panel_settings
from news_fusion.protocol import PROJECT
from news_fusion.relations import build_relations, load_relations
from news_fusion.time_axis import Axis, Schedule, timestamp
from tests_news.test_pipeline import FakeBackend, article as make_article, make_axis


def make_dictionary(root):
    directory = root / 'dict'
    directory.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            'key': 'SEC-SIC:3674',
            'industry_standard': 'SEC-SIC',
            'industry_version': 'EDGAR-SIC',
            'industry_code': '3674',
            'name': 'SEMICONDUCTORS & RELATED DEVICES',
            'aliases': [],
            'membership_basis': 'historical_verified_only',
            'source': 'https://www.sec.gov/sic-fixture',
            'source_sha256': 'a' * 64,
        },
        {
            'key': 'SEC-SIC:6022',
            'industry_standard': 'SEC-SIC',
            'industry_version': 'EDGAR-SIC',
            'industry_code': '6022',
            'name': 'STATE COMMERCIAL BANKS',
            'aliases': [],
            'membership_basis': 'historical_verified_only',
            'source': 'https://www.sec.gov/sic-fixture',
            'source_sha256': 'a' * 64,
        },
        {
            'key': 'SEC-SIC:2911',
            'industry_standard': 'SEC-SIC',
            'industry_version': 'EDGAR-SIC',
            'industry_code': '2911',
            'name': 'PETROLEUM REFINING',
            'aliases': [],
            'membership_basis': 'historical_verified_only',
            'source': 'https://www.sec.gov/sic-fixture',
            'source_sha256': 'a' * 64,
        },
    ]
    write_records(directory / 'industry_dictionary.jsonl', rows)
    dict_sha = digest_file(directory / 'industry_dictionary.jsonl')
    write_json(
        directory / 'manifest.json',
        {
            'schema_version': 'industry_dictionary_v1',
            'kind': 'industry_dictionary',
            'version': 'fixture_v1',
            'created_at': '2020-01-01T00:00:00Z',
            'entries': len(rows),
            'dictionary_sha256': dict_sha,
            'files': file_manifest(directory),
        },
    )
    return IndustryDictionary(directory)


def make_filing(
    stock_uid='TEST:A',
    array_index=0,
    ticker='A',
    dataset='TEST',
    cik='0000001234',
    accepted_at='2020-03-02T10:00:00-05:00',
    sic='3674',
    accession='0001234567-20-000001',
    **updates,
):
    row = {
        'schema': 'edgar_8k_v1',
        'source_id': digest([cik, accession, accepted_at])[:24],
        'url': 'https://www.sec.gov/Archives/edgar/data/%d/%s-index.html' % (int(cik), accession),
        'index_page': 'https://www.sec.gov/Archives/edgar/data/%d/%s/%s-index.htm'
        % (int(cik), accession.replace('-', ''), accession),
        'cik': cik,
        'company': 'CURRENT RENAMED CORP',
        'stocks': [{'dataset': dataset, 'array_index': array_index, 'stock_uid': stock_uid, 'ticker': ticker}],
        'form': '8-K',
        'accession': accession,
        'filing_date': accepted_at[:10],
        'accepted_at': accepted_at,
        'accepted_basis': 'sec_index_accepted_us_eastern',
        'submissions_acceptance_raw': accepted_at,
        'acceptance_consistent': True,
        'items': ['2.02'],
        'index_sic': sic,
        'index_sic_basis': 'filer SIC shown on this accession index page (dated observation)',
        'lead_excerpt': 'Sample 8-K text.',
    }
    row.update(updates)
    return row


class Edgar8kSicTests(unittest.TestCase):
    def test_bracketed_interpolation_rules_gap_cap_and_aba_flip(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            axis, _ = make_axis(root)
            dictionary = make_dictionary(root)
            filings = root / 'filings_8k.jsonl'
            rows = [
                # Stock A: 2014-01-10 (3674) -> 2014-06-01 (3674, gap=142d <= 400d) -> 2015-08-01 (3674, gap=426d > 400d)
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2014-01-10T10:00:00-05:00', sic='3674', accession='0000001001-14-000001'),
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2014-06-01T10:00:00-04:00', sic='3674', accession='0000001001-14-000002'),
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2015-08-01T10:00:00-04:00', sic='3674', accession='0000001001-15-000003'),
                # Stock B: A -> B -> A flip (3674 -> 2911 -> 3674); must never bridge across change
                make_filing(stock_uid='TEST:B', array_index=1, ticker='B', cik='0000002002',
                            accepted_at='2014-01-10T10:00:00-05:00', sic='3674', accession='0000002002-14-000001'),
                make_filing(stock_uid='TEST:B', array_index=1, ticker='B', cik='0000002002',
                            accepted_at='2014-02-10T10:00:00-05:00', sic='2911', accession='0000002002-14-000002'),
                make_filing(stock_uid='TEST:B', array_index=1, ticker='B', cik='0000002002',
                            accepted_at='2014-03-10T10:00:00-04:00', sic='3674', accession='0000002002-14-000003'),
            ]
            write_records(filings, rows)
            obs, _ = parse_observations(filings, axis, dictionary)
            members = derive_memberships(obs, axis, dictionary, 'bracketed_interpolation', max_gap_days=400)

            a_rows = [m for m in members if m['stock_uid'] == 'TEST:A']
            self.assertEqual(len(a_rows), 2)
            self.assertEqual((a_rows[0]['valid_from'], a_rows[0]['valid_to']), ('2014-01-10', '2014-06-02'))
            self.assertTrue(a_rows[0]['interval_interpolated'])
            self.assertEqual(a_rows[0]['observation_count'], 2)
            self.assertEqual(a_rows[0]['known_from'], '2014-06-01T10:00:00-04:00')
            self.assertEqual(a_rows[0]['validity_basis'], VALIDITY_BASIS['bracketed_interpolation'])
            self.assertTrue(a_rows[0]['retrospective_only'])
            # Gap > 400d stays a separate single-day interval; no extrapolation before/after
            self.assertEqual((a_rows[1]['valid_from'], a_rows[1]['valid_to']), ('2015-08-01', '2015-08-02'))
            self.assertFalse(a_rows[1]['interval_interpolated'])
            self.assertFalse(relationship_valid(a_rows[0], '2014-01-09', '2014-01-09', None, 'retrospective'))
            self.assertTrue(relationship_valid(a_rows[0], '2014-04-01', '2014-04-01', None, 'retrospective'))
            self.assertFalse(relationship_valid(a_rows[0], '2014-06-02', '2014-06-02', None, 'retrospective'))
            # Forbidden in observed_pit and simulated_pit
            self.assertFalse(relationship_valid(a_rows[0], '2014-04-01', '2014-04-01', timestamp('2015-01-01T16:00:00-05:00'), 'observed_pit'))
            self.assertFalse(relationship_valid(a_rows[0], '2014-04-01', '2014-04-01', timestamp('2015-01-01T16:00:00-05:00'), 'simulated_pit'))

            # A->B->A produces 3 isolated single-day intervals, never bridged
            b_rows = [m for m in members if m['stock_uid'] == 'TEST:B']
            self.assertEqual(
                [(r['valid_from'], r['valid_to'], r['industry_code']) for r in b_rows],
                [
                    ('2014-01-10', '2014-01-11', '3674'),
                    ('2014-02-10', '2014-02-11', '2911'),
                    ('2014-03-10', '2014-03-11', '3674'),
                ],
            )
            self.assertFalse(any(r['interval_interpolated'] for r in b_rows))

    def test_pit_locf_cap_next_observation_and_cutoff_strictness(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            axis, _ = make_axis(root)
            dictionary = make_dictionary(root)
            filings = root / 'filings_8k.jsonl'
            rows = [
                # Accepted AFTER 16:00 ET close on 2014-01-10
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2014-01-10T17:30:00-05:00', sic='3674', accession='0000001001-14-000001'),
                # Next observation 50 days later with a different SIC
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2014-03-01T10:00:00-05:00', sic='6022', accession='0000001001-14-000002'),
                # Next observation > 120 days later
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2014-09-01T10:00:00-04:00', sic='6022', accession='0000001001-14-000003'),
            ]
            write_records(filings, rows)
            obs, _ = parse_observations(filings, axis, dictionary)
            members = derive_memberships(obs, axis, dictionary, 'pit_locf', max_gap_days=120)
            self.assertEqual(
                [(m['valid_from'], m['valid_to'], m['industry_code']) for m in members],
                [
                    ('2014-01-10', '2014-03-01', '3674'),
                    ('2014-03-01', '2014-06-29', '6022'),
                    ('2014-09-01', '2014-12-30', '6022'),
                ],
            )
            self.assertEqual(members[0]['known_from'], '2014-01-10T17:30:00-05:00')
            self.assertEqual(members[0]['validity_basis'], VALIDITY_BASIS['pit_locf'])
            self.assertFalse(members[0]['retrospective_only'])
            # On 2014-01-10 at 16:00 ET, 17:30 ET acceptance is still in the future -> rejected in observed_pit
            self.assertFalse(relationship_valid(members[0], '2014-01-10', '2014-01-10', timestamp('2014-01-10T16:00:00-05:00'), 'observed_pit'))
            # Next trading day 2014-01-13 at 16:00 ET -> accepted_at < cutoff -> valid in observed_pit!
            self.assertTrue(relationship_valid(members[0], '2014-01-13', '2014-01-13', timestamp('2014-01-13T16:00:00-05:00'), 'observed_pit'))
            # Beyond 120d cap (2014-07-15) -> expired
            self.assertFalse(relationship_valid(members[1], '2014-07-15', '2014-07-15', timestamp('2014-07-15T16:00:00-04:00'), 'observed_pit'))

    def test_validation_rejects_bad_axis_unknown_sic_same_day_conflict_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            axis, _ = make_axis(root)
            dictionary = make_dictionary(root)

            # Unknown SIC
            bad_sic = root / 'bad_sic.jsonl'
            write_records(bad_sic, [make_filing(sic='9999')])
            with self.assertRaisesRegex(ValueError, 'absent from pinned dictionary'):
                parse_observations(bad_sic, axis, dictionary)

            # Axis index mismatch
            bad_axis = root / 'bad_axis.jsonl'
            write_records(bad_axis, [make_filing(stock_uid='TEST:A', array_index=1, ticker='A')])
            with self.assertRaisesRegex(ValueError, 'differs from frozen'):
                parse_observations(bad_axis, axis, dictionary)

            # Conflicting SIC on same NY date
            conflict = root / 'conflict.jsonl'
            write_records(conflict, [
                make_filing(accepted_at='2020-03-02T09:00:00-05:00', sic='3674', accession='0001234567-20-000001'),
                make_filing(accepted_at='2020-03-02T14:00:00-05:00', sic='6022', accession='0001234567-20-000002'),
            ])
            with self.assertRaisesRegex(ValueError, 'Conflicting 8-K index SIC'):
                parse_observations(conflict, axis, dictionary)

            # Same-day duplicate with same SIC keeps earliest acceptance; inconsistent acceptance is skipped
            ok = root / 'ok.jsonl'
            write_records(ok, [
                make_filing(accepted_at='2020-03-02T14:00:00-05:00', sic='3674', accession='0001234567-20-000002'),
                make_filing(accepted_at='2020-03-02T09:00:00-05:00', sic='3674', accession='0001234567-20-000001'),
                make_filing(accepted_at='2020-03-03T09:00:00-05:00', sic='3674', accession='0001234567-20-000003',
                            acceptance_consistent=False),
            ])
            obs, stats = parse_observations(ok, axis, dictionary)
            self.assertEqual(len(obs), 1)
            self.assertEqual(obs[0]['accepted_at'], '2020-03-02T09:00:00-05:00')
            self.assertEqual(stats['skipped'].get('same_day_duplicate'), 1)
            self.assertEqual(stats['skipped'].get('inconsistent_acceptance'), 1)

            # Build artifact & verify tamper detection
            art = root / 'artifact'
            build_artifact(ok, axis, dictionary, art, policy='bracketed_interpolation', max_gap_days=400)
            verify_artifact(art, axis=axis, dictionary=dictionary, expected_policy='bracketed_interpolation', expected_max_gap_days=400)
            with self.assertRaisesRegex(ValueError, 'policy differs'):
                verify_artifact(art, axis=axis, dictionary=dictionary, expected_policy='pit_locf')
            (art / 'industry_memberships.jsonl').write_text('{}\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                verify_artifact(art, axis=axis, dictionary=dictionary)

    def test_merge_rejects_conflicting_existing_verified_sic(self):
        existing = [{
            'stock_uid': 'TEST:A', 'industry_standard': 'SEC-SIC', 'industry_version': 'EDGAR-SIC',
            'industry_code': '6022', 'valid_from': '2020-03-04', 'valid_to': '2020-03-05',
        }]
        edgar = [{
            'stock_uid': 'TEST:A', 'industry_standard': 'SEC-SIC', 'industry_version': 'EDGAR-SIC',
            'industry_code': '3674', 'valid_from': '2020-03-02', 'valid_to': '2020-03-10',
        }]
        with self.assertRaisesRegex(ValueError, 'conflicts with existing verified membership'):
            merge_memberships(existing, edgar)

    def test_end_to_end_relations_panel_and_newspanel_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            axis, schedule = make_axis(root)
            dictionary = make_dictionary(root)
            # Filings for stock A (index 0) on 2020-03-02 and 2020-03-10 with SIC 3674; stock B has none
            filings = root / 'filings_8k.jsonl'
            write_records(filings, [
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2020-03-02T10:00:00-05:00', sic='3674', accession='0000001001-20-000001'),
                make_filing(stock_uid='TEST:A', array_index=0, ticker='A', cik='0000001001',
                            accepted_at='2020-03-10T10:00:00-04:00', sic='3674', accession='0000001001-20-000002'),
            ])
            sic_art = root / 'sic_bracketed'
            build_artifact(filings, axis, dictionary, sic_art, policy='bracketed_interpolation', max_gap_days=400)

            # Industry news article published on 2020-03-05 (inside bracketed interval, NOT an observation day!)
            quote = 'Semiconductor supply tightening raises chipmaker margins across the sector.'
            a = make_article(
                publication='2020-03-05T15:00:00Z',
                scopes=['industry'],
            )
            a['summary'] = quote
            a['industry_impacts'] = [{
                'industry_key': 'SEC-SIC:3674',
                'industry_standard': 'SEC-SIC',
                'industry_version': 'EDGAR-SIC',
                'industry_code': '3674',
                'industry_name': 'SEMICONDUCTORS & RELATED DEVICES',
                'dictionary_sha256': dictionary.sha256,
                'evidence_type': 'inferred',
                'evidence': quote,
                'mechanism': 'Tight chip supply lifts semiconductor gross margins.',
                'confidence': 0.9,
            }]
            a['input_text_hash'] = digest([a['title'], a['summary']])

            provenance = {'mode': 'verified_snapshot', 'snapshot_manifest_sha256': 'd' * 64}
            encode_articles([a], FakeBackend(), root / 'features', root / 'cache', input_provenance=provenance)

            rel_dir = root / 'relations'
            build_relations(
                axis, [a], [None, None, None], rel_dir, provenance,
                policy={'version': 'evidence_mapping_v3', 'industry_min_confidence': 0.75},
                dictionary=dictionary,
                edgar_8k_sic_artifact=sic_art,
            )
            links, members, rel_manifest = load_relations(rel_dir, axis)
            self.assertEqual(len(links), 1)
            self.assertEqual(len(members), 1)
            self.assertTrue(rel_manifest['edgar_8k_sic_enabled'])
            self.assertEqual(rel_manifest['edgar_8k_sic_policy'], 'bracketed_interpolation')

            # Build retrospective panel -> succeeds, activates stock A, keeps stock B masked to 0
            panel_dir = root / 'panel'
            panel_manifest = build_panel(
                axis, schedule, root / 'features', links, members, panel_dir,
                mode='retrospective', projection='random_projection', components=2,
                decision_lookback=2, relations_artifact=rel_dir,
            )
            self.assertEqual(panel_manifest['edgar_8k_sic_policy'], 'bracketed_interpolation')
            self.assertTrue(panel_manifest['edgar_8k_sic_retrospective_only'])
            panel = NewsPanel(panel_dir)
            try:
                self.assertTrue(panel.masks['industry'][0].any())
                self.assertFalse(panel.masks['industry'][1].any())

                # Validate panel settings detects config/panel policy mismatch
                llm = load_llm_config(PROJECT / 'configs/llm.yaml')
                llm['panel'].update(use_embedding=True, mode='retrospective', projection='random_projection', projection_components=2,
                                    decision_lookback=2, lookback_sessions=5, decay_tau_sessions=3.0,
                                    simulated_latency_seconds=0, relation_time_basis='decision_and_event')
                llm['fusion']['news_dim'] = 10
                enc = panel.manifest['article_encoder']
                llm['finbert'].update(model_id=enc.get('model_id'), max_length=enc.get('max_length'), pooling=enc.get('embedding_method'))
                llm['market_channel'] = None
                llm['edgar_8k_sic'] = {'artifact': str(sic_art), 'source_filings': str(filings),
                                       'policy': 'bracketed_interpolation', 'max_gap_days': 400}
                validate_panel_settings(panel, llm, axis)
                llm_mismatch = copy.deepcopy(llm)
                llm_mismatch['edgar_8k_sic']['artifact'] = None
                with self.assertRaisesRegex(ValueError, 'edgar_8k_sic policy differs'):
                    validate_panel_settings(panel, llm_mismatch, axis)
            finally:
                panel.features.clear()
                panel.masks.clear()
                del panel

            # Bracketed interpolation panel MUST be rejected in observed_pit mode
            with self.assertRaisesRegex(ValueError, 'retrospective-only'):
                build_panel(
                    axis, schedule, root / 'features', links, members, root / 'bad_pit_panel',
                    mode='observed_pit', projection='random_projection', components=2,
                    decision_lookback=2, relations_artifact=rel_dir,
                )

            # PIT LOCF policy works in observed_pit mode!
            pit_art = root / 'sic_pit'
            build_artifact(filings, axis, dictionary, pit_art, policy='pit_locf', max_gap_days=120)
            a_pit = copy.deepcopy(a)
            a_pit['first_seen_at'] = '2020-03-05T16:00:00Z'
            a_pit['fetched_at'] = '2020-03-05T16:00:00Z'
            a_pit['feature_available_at'] = '2020-03-05T16:00:00Z'
            a_pit['effective_feature_available_at'] = '2020-03-05T16:00:00Z'
            backend = FakeBackend()
            backend.model_available_at = '2020-01-01T00:00:00Z'
            with patch('news_fusion.encoder.now', return_value='2020-03-05T16:00:00Z'):
                encode_articles([a_pit], backend,
                                root / 'pit_features', root / 'pit_cache', input_provenance=provenance)
            pit_rel2 = root / 'pit_relations2'
            build_relations(
                axis, [a_pit], [None, None, None], pit_rel2, provenance,
                policy={'version': 'evidence_mapping_v3', 'industry_min_confidence': 0.75},
                dictionary=dictionary,
                edgar_8k_sic_artifact=pit_art,
            )
            pit_links2, pit_members2, _ = load_relations(pit_rel2, axis)
            self.assertEqual(len(pit_links2), 1)
            self.assertEqual(pit_members2[0]['validity_basis'], VALIDITY_BASIS['pit_locf'])
            self.assertFalse(pit_members2[0]['retrospective_only'])
            pit_panel_dir = root / 'pit_panel'
            pit_panel_manifest = build_panel(
                axis, schedule, root / 'pit_features', pit_links2, pit_members2, pit_panel_dir,
                mode='observed_pit', projection='random_projection', components=2,
                decision_lookback=2, relations_artifact=pit_rel2,
            )
            self.assertEqual(pit_panel_manifest['edgar_8k_sic_policy'], 'pit_locf')
            self.assertFalse(pit_panel_manifest['edgar_8k_sic_retrospective_only'])
            pit_panel = NewsPanel(pit_panel_dir)
            try:
                self.assertTrue(pit_panel.masks['industry'][0].any())
                self.assertFalse(pit_panel.masks['industry'][1].any())
            finally:
                pit_panel.features.clear()
                pit_panel.masks.clear()
                del pit_panel

    def test_config_and_protocol_validation_for_edgar_8k_sic(self):
        cfg = load_llm_config(PROJECT / 'configs/llm.yaml')
        self.assertIn('edgar_8k_sic', cfg)
        self.assertEqual(cfg['edgar_8k_sic']['policy'], 'bracketed_interpolation')
        self.assertEqual(cfg['edgar_8k_sic']['max_gap_days'], 400)

        with self.assertRaisesRegex(ValueError, 'policy'):
            validate_settings({'artifact': None, 'source_filings': None, 'policy': 'bad', 'max_gap_days': 400})
        with self.assertRaisesRegex(ValueError, 'max_gap_days'):
            validate_settings({'artifact': None, 'source_filings': None, 'policy': 'pit_locf', 'max_gap_days': None})
        validate_settings({'artifact': None, 'source_filings': None, 'policy': 'point_only', 'max_gap_days': None})

        pit_cfg = copy.deepcopy(cfg)
        pit_cfg['pipeline']['data_protocol'] = 'strict'
        pit_cfg['panel']['mode'] = 'observed_pit'
        pit_cfg['edgar_8k_sic'] = {'artifact': 'outputs/artifacts/news/sec_sic_8k/x',
                                   'source_filings': None, 'policy': 'bracketed_interpolation', 'max_gap_days': 400}
        with self.assertRaisesRegex(ValueError, 'retrospective-only'):
            validate_news_protocol(pit_cfg)
        pit_cfg['edgar_8k_sic']['policy'] = 'pit_locf'
        pit_cfg['edgar_8k_sic']['max_gap_days'] = 120
        validate_news_protocol(pit_cfg)


if __name__ == '__main__':
    unittest.main()
