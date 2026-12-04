"""Negative-control panels derived from a published news panel (company channel only).

Each control destroys exactly one property of the company-channel signal while
keeping the rest, so a fusion run on the derived panel shows whether that
property is what produced the gain over E0:

- ``sentiment_permuted``: FinBERT sentiment triples are permuted among active
  cells *within the same split* (train / valid / test by decision index).
  Event timing, stock identity, count and age are kept. If the gain survives,
  it comes from "a filing happened" rather than from the text.
- ``stock_permuted``: a fixed seeded derangement of the stock axis; stock i
  receives stock pi(i)'s whole company time series (features and mask).
  Timing and content are kept, identity is broken.
- ``date_shifted``: every company cell is moved ``shift_sessions`` sessions
  later (only older news is used, never future news). Identity and content are
  kept, event timing is broken. Cells before ``shift_sessions`` become empty.

The source panel is never modified. Unchanged files are hard-linked (copied if
linking fails), the company arrays are rewritten and the manifest records the
control, its parameters and the source manifest hash. Not part of training
code: the derived panel is loaded by the unchanged NewsPanel/experiment path.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np

from .io import digest_file, file_manifest, new_artifact, now, write_json

KINDS = ('sentiment_permuted', 'stock_permuted', 'date_shifted')
CHANNEL = 'company'
SUPPORTED_CHANNELS = ('company', 'industry')
SENTIMENT = slice(0, 3)


def split_of_decisions(n_dates, train_end, valid_end):
    """Split label per decision index; decision t predicts target t+1 (steps=1)."""
    t = np.arange(n_dates)
    labels = np.full(n_dates, 2, dtype=np.int8)
    labels[t < valid_end - 1] = 1
    labels[t < train_end - 1] = 0
    return labels


def permute_sentiment(features, mask, splits, rng):
    out = np.array(features, dtype=np.float32, copy=True)
    for split in np.unique(splits):
        stocks, dates = np.nonzero((mask == 1) & (splits[None, :] == split))
        if len(stocks) < 2:
            continue
        order = rng.permutation(len(stocks))
        out[stocks, dates, SENTIMENT] = np.asarray(features)[stocks[order], dates[order], SENTIMENT]
    return out, np.array(mask, copy=True)


def derangement(n, rng):
    if n < 2:
        raise ValueError('A stock derangement needs at least two stocks')
    while True:
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm


def permute_stocks(features, mask, rng):
    perm = derangement(features.shape[0], rng)
    return np.array(features, dtype=np.float32)[perm], np.array(mask)[perm], perm


def shift_dates(features, mask, shift):
    if not isinstance(shift, int) or isinstance(shift, bool) or not 0 < shift < features.shape[1]:
        raise ValueError('shift_sessions must be a positive integer smaller than the date axis')
    out = np.zeros_like(np.asarray(features, dtype=np.float32))
    out_mask = np.zeros_like(np.asarray(mask))
    out[:, shift:] = np.asarray(features)[:, :-shift]
    out_mask[:, shift:] = np.asarray(mask)[:, :-shift]
    return out, out_mask


def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _counts(mask, splits):
    return {name: int(mask[:, splits == code].sum()) for code, name in enumerate(('train', 'valid', 'test'))}


def build_control_panel(source, output, kind, seed=20261128, shift_sessions=31, channel=CHANNEL):
    if kind not in KINDS:
        raise ValueError('Unknown negative control: ' + str(kind))
    if channel not in SUPPORTED_CHANNELS:
        raise ValueError('Unsupported negative control channel: ' + str(channel))
    source = Path(source).resolve()
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('kind') != 'daily_news_panel':
        raise ValueError('Source is not a daily news panel')
    if manifest.get('negative_control'):
        raise ValueError('Source panel is already a negative control')
    if manifest.get('transform', {}).get('components', manifest['feature_dim'] - 8) != 0:
        raise ValueError('Negative controls currently support the 8-dim panel (use_embedding=false) only')
    axis = json.loads((source / 'axis.json').read_text(encoding='utf-8'))
    features = np.load(source / (channel + '_news_daily.npy'), allow_pickle=False)
    mask = np.load(source / (channel + '_news_mask.npy'), allow_pickle=False)
    if features.ndim != 3 or mask.shape != features.shape[:2]:
        raise ValueError(f'Unexpected {channel} panel layout')
    if np.any(features[mask == 0] != 0):
        raise ValueError('Source panel has non-zero features in missing cells')
    splits = split_of_decisions(features.shape[1], int(axis['train_end_idx']), int(axis['valid_end_idx']))
    rng = np.random.default_rng(seed)
    params = {'kind': kind, 'channel': channel, 'seed': seed}
    if kind == 'sentiment_permuted':
        new_features, new_mask = permute_sentiment(features, mask, splits, rng)
        params['within'] = 'split_by_decision_index'
    elif kind == 'stock_permuted':
        new_features, new_mask, perm = permute_stocks(features, mask, rng)
        params['permutation_rule'] = 'stock i <- source stock permutation[i]'
        params['permutation'] = perm.tolist()
    else:
        new_features, new_mask = shift_dates(features, mask, shift_sessions)
        params['shift_sessions'] = shift_sessions
        params['direction'] = 'later_only_past_news'
    # Invariants: valid masks, exact zeros where missing, finite values, same shape.
    assert new_features.shape == features.shape and new_mask.shape == mask.shape
    assert np.isin(new_mask, [0, 1]).all() and np.isfinite(new_features).all()
    assert not np.any(new_features[new_mask == 0] != 0)
    if kind != 'date_shifted':
        assert int(new_mask.sum()) == int(mask.sum())
    if kind == 'sentiment_permuted':
        assert np.array_equal(new_mask, mask)
        assert np.array_equal(new_features[..., 3:], features[..., 3:])
    with new_artifact(output) as directory:
        for path in source.iterdir():
            if path.is_file() and path.name not in ('manifest.json', channel + '_news_daily.npy', channel + '_news_mask.npy'):
                _link_or_copy(path, directory / path.name)
        np.save(directory / (channel + '_news_daily.npy'), new_features.astype(np.float32))
        np.save(directory / (channel + '_news_mask.npy'), new_mask.astype(mask.dtype))
        derived = dict(manifest)
        derived['created_at'] = now()
        derived['coverage'] = dict(manifest['coverage'])
        derived['coverage'][channel] = {'active_cells': int(new_mask.sum()), 'total_cells': int(new_mask.size)}
        params.update(
            source_panel=str(source),
            source_manifest_sha256=digest_file(source / 'manifest.json'),
            source_active_cells_by_split=_counts(mask, splits),
            active_cells_by_split=_counts(new_mask, splits),
            provenance_note='provenance.jsonl and relation files describe the SOURCE panel, not the control',
            code_sha256=digest_file(Path(__file__)),
            created_at=now(),
        )
        derived['negative_control'] = params
        derived['files'] = file_manifest(directory)
        write_json(directory / 'manifest.json', derived)
    return Path(output).resolve(), params
