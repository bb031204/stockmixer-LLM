"""Causal SEC 10-K Directed Supply-Chain (customer -> supplier) industry channel builder.

Constructs an 8-dim NewsPanel-compatible `industry` tensor from historical SEC 10-K ASC 280
major-customer disclosures (>=10% revenue) and strictly causal cross-market customer excess
returns (u <= t), enforcing:
  - Strict causal edge activation: edge becomes active only at first_session(accepted_at) <= t,
    with bounded edge TTL (default 380 sessions, ~18 months) so superseded/stale links retire.
  - Self-link guard (supplier_cik != customer_cik) and zero-news=zero-delta invariant.
  - Natural-scale smooth-tanh outlier saturation into feature slots [0..2] (1d, 5d, 20d
    revenue-share-weighted customer excess returns) with exact zero padding in [3..7].
  - Bit-for-bit preservation of `company` and `market` tensors from `base_panel_dir`.
"""
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import digest_file, file_manifest, new_artifact, now, read_records, write_json
from .protocol import PROJECT, load_market
from .time_axis import Axis, Schedule
from .validation import integer

FEATURE_NAMES = (
    "cust_exret_1d_tanh05",
    "cust_exret_5d_tanh10",
    "cust_exret_20d_tanh20",
    "pad_3",
    "pad_4",
    "pad_5",
    "pad_6",
    "pad_7",
)
TANH_SCALES = (0.05, 0.10, 0.20)


def _normalize_cik(value):
    s = str(value or "").strip()
    if not s or not s.isdigit():
        return ""
    z = s.zfill(10)
    return "" if z == "0000000000" else z


def _load_market_excess_returns(market_dirs, project=PROJECT):
    """Load strictly causal daily cross-sectional excess returns indexed by (stock_uid, date)."""
    uid_date_ret = {}
    market_manifests = {}
    for raw_dir in market_dirs:
        mdir = Path(raw_dir).resolve()
        data = load_market(mdir, project)
        ds = data.axis.dataset
        market_manifests[ds] = {
            "directory": str(mdir),
            "manifest_sha256": digest_file(mdir / "manifest.json"),
        }
        rets = np.asarray(data.arrays["returns"], dtype=np.float64)
        rmsk = np.asarray(data.arrays["mask"], dtype=np.float64) > 0
        n_stocks, n_dates = rets.shape
        ex_ret = np.zeros_like(rets)
        for t in range(n_dates):
            v = rmsk[:, t]
            if v.any():
                ex_ret[v, t] = np.clip(rets[v, t] - float(np.median(rets[v, t])), -0.25, 0.25)
        dates = data.axis.dates
        uids = data.axis.stock_uids
        for si in range(n_stocks):
            uid = uids[si]
            valid_ts = np.flatnonzero(rmsk[si])
            for t in valid_ts:
                uid_date_ret[(uid, dates[int(t)])] = float(ex_ret[si, int(t)])
    return uid_date_ret, market_manifests


def build_supply_chain_10k_industry_panel(
    base_panel_dir,
    supply_chain_edges_path,
    market_dirs,
    output_dir,
    edge_ttl=380,
    project=PROJECT,
):
    """Derive a verified NewsPanel replacing `industry` with causal 10-K supply-chain features.

    Keeps `company` and `market` tensors bit-for-bit identical to `base_panel_dir`.
    Rejects `observed_pit` mode because historical SEC 10-K filings are retrospective replays.
    """
    integer(edge_ttl, "edge_ttl", 1)
    base_dir = Path(base_panel_dir).resolve()
    edges_path = Path(supply_chain_edges_path).resolve()
    if not edges_path.is_file():
        raise FileNotFoundError("Supply-chain edges file not found: " + str(edges_path))
    if not market_dirs:
        raise ValueError("At least one prepared market directory is required.")

    manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("feature_dim") != 8:
        raise ValueError("Supply-chain 10-K industry builder requires an 8-dim base panel (use_embedding=false).")
    mode = manifest["mode"]
    if mode == "observed_pit":
        raise ValueError("SEC 10-K supply-chain industry features are retrospective and forbidden in observed_pit.")

    axis = Axis.load(base_dir / "axis.json")
    schedule = Schedule(axis, read_records(base_dir / "decision_schedule.jsonl"))
    latency = float(manifest.get("simulated_latency_seconds", 0.0))
    n_stocks, n_dates = len(axis.stock_uids), len(axis.dates)
    dates = axis.dates
    uid_to_idx = {uid: i for i, uid in enumerate(axis.stock_uids)}

    # 1) Parse strictly causal directed edges (customer_cik -> supplier_idx)
    pair_obs = defaultdict(list)       # (supplier_idx, customer_cik) -> list[(start_sess, rev_w)]
    customer_uids = defaultdict(list)  # customer_cik -> ordered unique stock_uids
    raw_edges = 0
    self_links_skipped = 0
    matched_suppliers = set()
    matched_customers = set()

    with edges_path.open("r", encoding="utf-8") as stream:
        for line_no, raw_line in enumerate(stream, 1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_edges += 1
            ccik = _normalize_cik(row.get("customer_cik"))
            scik = _normalize_cik(row.get("supplier_cik"))
            if not ccik:
                continue
            acc_at = row.get("accepted_at") or row.get("filing_date")
            if not acc_at:
                continue
            article = {
                "published_at": acc_at,
                "publication_precision": row.get("publication_precision", "second"),
            }
            try:
                start_sess = schedule.first_session(article, mode, latency)
            except ValueError:
                continue
            if start_sess >= n_dates:
                continue
            rev_pct = float(row.get("revenue_share_pct") or 10.0)
            rev_w = float(np.clip(rev_pct / 100.0, 0.10, 1.0))
            cuids = [str(u) for u in (row.get("customer_stock_uids") or []) if isinstance(u, str) and u.strip()]
            for cu in cuids:
                if cu not in customer_uids[ccik]:
                    customer_uids[ccik].append(cu)
            for suid in row.get("supplier_stock_uids") or []:
                if suid not in uid_to_idx:
                    continue
                if scik and scik == ccik:
                    self_links_skipped += 1
                    continue
                si = uid_to_idx[suid]
                pair_obs[(si, ccik)].append((start_sess, rev_w))
                matched_suppliers.add(si)
                matched_customers.add(ccik)

    if not pair_obs:
        raise ValueError("No valid causal 10-K supply-chain edges matched the panel stock/date axis.")

    # 2) Expand active edge intervals with bounded TTL (each 10-K active on [st, min(next_st, st + edge_ttl)))
    cust_to_sup_intervals = defaultdict(list)
    for (si, ccik), obs in pair_obs.items():
        obs.sort(key=lambda x: x[0])
        for k, (st, rw) in enumerate(obs):
            nxt = obs[k + 1][0] if k + 1 < len(obs) else n_dates
            en = min(nxt, st + int(edge_ttl), n_dates)
            if st < en:
                cust_to_sup_intervals[ccik].append((si, st, en, rw))

    # 3) Load cross-market daily excess returns and compute strictly causal customer r1 / r5 / r20 (u <= t)
    uid_date_ret, market_manifests = _load_market_excess_returns(market_dirs, project=project)

    w_tot = np.zeros((n_stocks, n_dates), dtype=np.float64)
    sum_r1 = np.zeros((n_stocks, n_dates), dtype=np.float64)
    sum_r5 = np.zeros((n_stocks, n_dates), dtype=np.float64)
    sum_r20 = np.zeros((n_stocks, n_dates), dtype=np.float64)
    customers_with_returns = 0

    for ccik, intervals in cust_to_sup_intervals.items():
        cuids = sorted(customer_uids.get(ccik) or [])
        if not cuids:
            continue
        r1 = np.zeros(n_dates, dtype=np.float64)
        ok = np.zeros(n_dates, dtype=np.bool_)
        for t, day in enumerate(dates):
            for cu in cuids:
                val = uid_date_ret.get((cu, day))
                if val is not None:
                    r1[t] = val
                    ok[t] = True
                    break
        if not ok.any():
            continue
        customers_with_returns += 1
        cs = np.concatenate([[0.0], np.cumsum(r1)])
        r5 = np.array([cs[t + 1] - cs[max(0, t - 4)] for t in range(n_dates)], dtype=np.float64)
        r20 = np.array([cs[t + 1] - cs[max(0, t - 19)] for t in range(n_dates)], dtype=np.float64)
        for si, st, en, rw in intervals:
            v = ok[st:en]
            if not v.any():
                continue
            idx_t = np.flatnonzero(v) + st
            w_tot[si, idx_t] += rw
            sum_r1[si, idx_t] += rw * r1[idx_t]
            sum_r5[si, idx_t] += rw * r5[idx_t]
            sum_r20[si, idx_t] += rw * r20[idx_t]

    ind_features = np.zeros((n_stocks, n_dates, 8), dtype=np.float32)
    ind_mask = np.zeros((n_stocks, n_dates), dtype=np.uint8)
    si_a, t_a = np.nonzero(w_tot > 1e-8)
    if len(si_a):
        w = w_tot[si_a, t_a]
        s1, s5, s20 = TANH_SCALES
        ind_features[si_a, t_a, 0] = (s1 * np.tanh((sum_r1[si_a, t_a] / w) / s1)).astype(np.float32)
        ind_features[si_a, t_a, 1] = (s5 * np.tanh((sum_r5[si_a, t_a] / w) / s5)).astype(np.float32)
        ind_features[si_a, t_a, 2] = (s20 * np.tanh((sum_r20[si_a, t_a] / w) / s20)).astype(np.float32)
        ind_mask[si_a, t_a] = 1

    # 4) Publish derived verified panel artifact copying all non-industry files bit-for-bit intact
    with new_artifact(output_dir) as directory:
        for item in sorted(base_dir.iterdir()):
            if item.name in ("manifest.json", "industry_news_daily.npy", "industry_news_mask.npy"):
                continue
            if item.is_file():
                shutil.copy2(item, directory / item.name)
        np.save(directory / "industry_news_daily.npy", ind_features)
        np.save(directory / "industry_news_mask.npy", ind_mask)

        new_manifest = dict(manifest)
        new_manifest["created_at"] = now()
        new_manifest["coverage"] = dict(manifest["coverage"])
        new_manifest["coverage"]["industry"] = {
            "active_cells": int(ind_mask.sum()),
            "total_cells": int(ind_mask.size),
        }
        new_manifest["supply_chain_10k_industry"] = {
            "enabled": True,
            "schema_version": "supply_chain_10k_industry_v1",
            "edge_ttl_sessions": int(edge_ttl),
            "tanh_scales": list(TANH_SCALES),
            "feature_names": list(FEATURE_NAMES),
            "raw_edges_read": int(raw_edges),
            "self_links_skipped": int(self_links_skipped),
            "unique_directed_pairs": int(len(pair_obs)),
            "unique_suppliers": int(len(matched_suppliers)),
            "unique_customers_matched": int(len(matched_customers)),
            "unique_customers_with_returns": int(customers_with_returns),
            "base_panel_directory": str(base_dir),
            "base_panel_manifest_sha256": digest_file(base_dir / "manifest.json"),
            "supply_chain_edges_path": str(edges_path),
            "supply_chain_edges_sha256": digest_file(edges_path),
            "cross_market_return_sources": market_manifests,
        }
        new_manifest["files"] = file_manifest(directory)
        write_json(directory / "manifest.json", new_manifest)
    return new_manifest
