import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from news_fusion.io import file_manifest, write_json
from news_fusion.negative_control import (
    build_control_panel,
    derangement,
    permute_sentiment,
    permute_stocks,
    shift_dates,
    split_of_decisions,
)


def synthetic(n=6, t=40, seed=0):
    rng = np.random.default_rng(seed)
    mask = (rng.random((n, t)) < 0.3).astype(np.uint8)
    features = np.zeros((n, t, 8), dtype=np.float32)
    active = mask == 1
    sent = rng.dirichlet([1, 1, 1], size=int(active.sum())).astype(np.float32)
    features[active, :3] = sent
    features[active, 3] = np.log1p(rng.integers(1, 4, size=int(active.sum())))
    features[active, 4] = rng.integers(0, 5, size=int(active.sum()))
    return features, mask


def write_panel(directory, features, mask, train_end=20, valid_end=30):
    directory.mkdir()
    np.save(directory / 'company_news_daily.npy', features)
    np.save(directory / 'company_news_mask.npy', mask)
    np.save(directory / 'other.npy', np.arange(3))
    write_json(directory / 'axis.json', {'train_end_idx': train_end, 'valid_end_idx': valid_end})
    manifest = {'kind': 'daily_news_panel', 'feature_dim': 8, 'transform': {'components': 0},
                'coverage': {'company': {'active_cells': int(mask.sum()), 'total_cells': int(mask.size)}}}
    manifest['files'] = file_manifest(directory)
    write_json(directory / 'manifest.json', manifest)


class NegativeControlTest(unittest.TestCase):
    def test_splits_follow_decision_index(self):
        labels = split_of_decisions(10, 4, 7)
        self.assertEqual(labels.tolist(), [0, 0, 0, 1, 1, 1, 2, 2, 2, 2])

    def test_sentiment_permutation_stays_within_split_and_keeps_stats(self):
        features, mask = synthetic()
        splits = split_of_decisions(features.shape[1], 20, 30)
        out, out_mask = permute_sentiment(features, mask, splits, np.random.default_rng(1))
        self.assertTrue(np.array_equal(out_mask, mask))
        self.assertTrue(np.array_equal(out[..., 3:], features[..., 3:]))
        self.assertFalse(np.array_equal(out[..., :3], features[..., :3]))
        for code in range(3):
            sel = (mask == 1) & (splits[None, :] == code)
            before = sorted(map(tuple, features[sel][:, :3].tolist()))
            after = sorted(map(tuple, out[sel][:, :3].tolist()))
            self.assertEqual(before, after)
        self.assertTrue(np.all(out[mask == 0] == 0))

    def test_stock_permutation_is_a_derangement(self):
        perm = derangement(50, np.random.default_rng(3))
        self.assertFalse(np.any(perm == np.arange(50)))
        self.assertEqual(sorted(perm.tolist()), list(range(50)))
        features, mask = synthetic()
        out, out_mask, perm = permute_stocks(features, mask, np.random.default_rng(2))
        self.assertTrue(np.array_equal(out[0], features[perm[0]]))
        self.assertTrue(np.array_equal(out_mask.sum(axis=0), mask.sum(axis=0)))

    def test_date_shift_uses_only_past_news(self):
        features, mask = synthetic()
        out, out_mask = shift_dates(features, mask, 5)
        self.assertTrue(np.all(out_mask[:, :5] == 0))
        self.assertTrue(np.array_equal(out[:, 5:], features[:, :-5]))
        self.assertTrue(np.array_equal(out_mask[:, 5:], mask[:, :-5]))
        with self.assertRaises(ValueError):
            shift_dates(features, mask, 0)

    def test_build_records_control_and_never_touches_source(self):
        features, mask = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'panel'
            write_panel(source, features, mask)
            before = file_manifest(source)
            for kind in ('sentiment_permuted', 'stock_permuted', 'date_shifted'):
                out, params = build_control_panel(source, Path(tmp) / kind, kind, seed=7, shift_sessions=3)
                manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
                self.assertEqual(manifest['negative_control']['kind'], kind)
                self.assertEqual(manifest['files'], file_manifest(out))
                self.assertTrue((out / 'other.npy').exists())
                with self.assertRaises(ValueError):
                    build_control_panel(out, Path(tmp) / (kind + '_again'), kind)
            self.assertEqual(file_manifest(source), before)

    def test_industry_channel_negative_controls_preserve_company(self):
        c_feat, c_mask = synthetic(seed=1)
        i_feat, i_mask = synthetic(seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'panel'
            write_panel(source, c_feat, c_mask)
            np.save(source / 'industry_news_daily.npy', i_feat)
            np.save(source / 'industry_news_mask.npy', i_mask)
            manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
            manifest['coverage']['industry'] = {'active_cells': int(i_mask.sum()), 'total_cells': int(i_mask.size)}
            manifest['files'] = file_manifest(source)
            write_json(source / 'manifest.json', manifest)
            for kind in ('sentiment_permuted', 'stock_permuted', 'date_shifted'):
                out, params = build_control_panel(source, Path(tmp) / ('ind_' + kind), kind, seed=9, shift_sessions=3, channel='industry')
                self.assertEqual(params['channel'], 'industry')
                # Company arrays must stay bit-for-bit identical!
                self.assertTrue(np.array_equal(np.load(out / 'company_news_daily.npy'), c_feat))
                self.assertTrue(np.array_equal(np.load(out / 'company_news_mask.npy'), c_mask))
                # Industry arrays are perturbed according to kind.
                new_i = np.load(out / 'industry_news_daily.npy')
                self.assertFalse(np.array_equal(new_i, i_feat))


if __name__ == '__main__':
    unittest.main()
