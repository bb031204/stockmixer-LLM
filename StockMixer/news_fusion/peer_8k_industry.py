"""Causal Leave-One-Out Peer-8K industry channel derived from verified EDGAR 8-K company filings."""
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from .edgar_8k_company import load_encoded as load_edgar_company
from .io import digest_file, file_manifest, new_artifact, now, read_records, write_json
from .panel import _entry_strength
from .time_axis import Axis, Schedule, timestamp


def build_peer_8k_industry_panel(base_panel_dir, edgar_features_dir, output_dir, sic_digits=2):
    """Derive a verified NewsPanel replacing `industry` with causal Leave-One-Out Peer-8K SIC features.

    Keeps `company` and `market` tensors bit-for-bit identical to `base_panel_dir`, enforces strict
    causal SIC forward-fill (only SIC observed from a stock's own 8-K filings with first_session <= t),
    and strictly excludes each stock's own 8-K filings (j != i) from its industry peer aggregation.
    """
    if sic_digits not in (2, 3, 4):
        raise ValueError("sic_digits must be 2, 3, or 4.")
    base_dir = Path(base_panel_dir).resolve()
    manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("feature_dim") != 8:
        raise ValueError("Peer-8K industry builder currently expects an 8-dim base panel (use_embedding=false).")
    mode = manifest["mode"]
    if mode == "observed_pit":
        raise ValueError("EDGAR 8-K peer industry features are retrospective and forbidden in observed_pit.")

    axis = Axis.load(base_dir / "axis.json")
    schedule = Schedule(axis, read_records(base_dir / "decision_schedule.jsonl"))
    lookback = int(manifest["lookback_sessions"])
    tau = float(manifest["decay_tau_sessions"])
    latency = float(manifest["simulated_latency_seconds"])
    n, total = len(axis.stock_uids), len(axis.dates)
    stock_index = {uid: i for i, uid in enumerate(axis.stock_uids)}

    records, _, links, comp_info = load_edgar_company(edgar_features_dir, axis)
    source_dir = Path(comp_info["source_directory"])
    sic_by_sid = {}
    for art in read_records(source_dir / "articles.jsonl"):
        sic = str(art.get("index_sic") or "").strip()
        if len(sic) == 4 and sic.isdigit():
            sic_by_sid[art["source_id"]] = sic[:sic_digits]

    by_sid = {r["source_id"]: r for r in records}
    links_by_sid = defaultdict(list)
    for lk in links:
        if lk.get("channel") == "company" and lk.get("dataset") == axis.dataset and lk.get("stock_uid") in stock_index:
            links_by_sid[lk["source_id"]].append(lk)

    # 1) Collect per-stock causal SIC observations and active 8-K entries matching panel.py's exact timing.
    sic_events = defaultdict(list)  # stock_idx -> list[(first_session, sic_code)]
    # Dedup per (stock, t) by input_text_hash, identical to panel.py.
    stock_day_entries = defaultdict(dict)  # (stock_idx, t) -> {content_hash: entry}

    ordered = []
    for a in records:
        if a.get("finbert_status") != "success":
            continue
        try:
            first = schedule.first_session(a, mode, latency)
            pub_sess = schedule.first_session(a, "retrospective")
        except ValueError:
            continue
        if first >= total:
            continue
        pub = a["published_at"]
        pub_date = pub[:10] if len(pub) == 10 else timestamp(pub).tz_convert("America/New_York").strftime("%Y-%m-%d")
        if pub_date < axis.dates[0] or first >= pub_sess + lookback:
            continue
        ordered.append((first, a["source_id"], pub_sess, a))

    for first, sid, pub_sess, a in sorted(ordered, key=lambda x: (x[0], x[1])):
        sic_code = sic_by_sid.get(sid)
        for lk in links_by_sid.get(sid, []):
            s_idx = stock_index[lk["stock_uid"]]
            if sic_code:
                sic_events[s_idx].append((first, sic_code))
            strength, _ = _entry_strength(a, lk)
            content_hash = a["input_text_hash"]
            for t in range(first, min(pub_sess + lookback, total)):
                key = (s_idx, t)
                existing = stock_day_entries[key].get(content_hash)
                if existing is not None:
                    if strength is not None and (existing["strength"] is None or strength > existing["strength"]):
                        existing["strength"] = strength
                    continue
                stock_day_entries[key][content_hash] = {
                    "p_pos": float(a["p_positive"]),
                    "p_neg": float(a["p_negative"]),
                    "p_neu": float(a["p_neutral"]),
                    "age": float(t - pub_sess),
                    "strength": strength,
                }

    # 2) Build strictly causal per-stock SIC table: stock_sic[s, t] = latest sic observed with first_session <= t.
    sic_to_id = {}
    stock_sic = np.full((n, total), -1, dtype=np.int32)
    for s_idx, evs in sic_events.items():
        evs.sort(key=lambda x: x[0])
        for k, (start_t, code) in enumerate(evs):
            gid = sic_to_id.setdefault(code, len(sic_to_id))
            end_t = evs[k + 1][0] if k + 1 < len(evs) else total
            if start_t < end_t:
                stock_sic[s_idx, start_t:end_t] = gid

    num_groups = len(sic_to_id)
    if num_groups == 0:
        raise ValueError("No valid 4-digit index_sic observations found in 8-K filings.")

    # 3) Accumulate per-stock unnormalized sums on each active (s, t) and group totals for exact Leave-One-Out.
    s_w = np.zeros((n, total), dtype=np.float64)
    s_p = np.zeros((n, total, 3), dtype=np.float64)
    s_cnt = np.zeros((n, total), dtype=np.float64)
    s_age = np.zeros((n, total), dtype=np.float64)
    s_str = np.zeros((n, total), dtype=np.float64)
    s_str_cnt = np.zeros((n, total), dtype=np.float64)

    for (s_idx, t), unique in stock_day_entries.items():
        if stock_sic[s_idx, t] < 0:
            continue
        w_sum = 0.0
        p0 = p1 = p2 = 0.0
        age_sum = 0.0
        str_sum = 0.0
        str_c = 0.0
        cnt = float(len(unique))
        for e in unique.values():
            w = float(np.exp(-e["age"] / tau))
            w_sum += w
            p0 += w * e["p_pos"]
            p1 += w * e["p_neg"]
            p2 += w * e["p_neu"]
            age_sum += e["age"]
            if e["strength"] is not None:
                str_sum += float(e["strength"])
                str_c += 1.0
        s_w[s_idx, t] = w_sum
        s_p[s_idx, t, 0] = p0
        s_p[s_idx, t, 1] = p1
        s_p[s_idx, t, 2] = p2
        s_cnt[s_idx, t] = cnt
        s_age[s_idx, t] = age_sum
        s_str[s_idx, t] = str_sum
        s_str_cnt[s_idx, t] = str_c

    # Group totals per (gid, t), then exact Leave-One-Out subtraction per stock i in gid.
    ind_features = np.zeros((n, total, 8), dtype=np.float32)
    ind_mask = np.zeros((n, total), dtype=np.uint8)

    for t in range(total):
        gids = stock_sic[:, t]
        valid_s = np.flatnonzero(gids >= 0)
        if not len(valid_s):
            continue
        g_valid = gids[valid_s]
        g_w = np.bincount(g_valid, weights=s_w[valid_s, t], minlength=num_groups)
        g_p0 = np.bincount(g_valid, weights=s_p[valid_s, t, 0], minlength=num_groups)
        g_p1 = np.bincount(g_valid, weights=s_p[valid_s, t, 1], minlength=num_groups)
        g_p2 = np.bincount(g_valid, weights=s_p[valid_s, t, 2], minlength=num_groups)
        g_cnt = np.bincount(g_valid, weights=s_cnt[valid_s, t], minlength=num_groups)
        g_age = np.bincount(g_valid, weights=s_age[valid_s, t], minlength=num_groups)
        g_str = np.bincount(g_valid, weights=s_str[valid_s, t], minlength=num_groups)
        g_sc = np.bincount(g_valid, weights=s_str_cnt[valid_s, t], minlength=num_groups)

        # Leave-one-out: strictly subtract stock i's own contribution!
        p_w = g_w[g_valid] - s_w[valid_s, t]
        p_cnt = g_cnt[g_valid] - s_cnt[valid_s, t]
        active_loc = (p_cnt > 0.5) & (p_w > 1e-12)
        if not np.any(active_loc):
            continue
        act_s = valid_s[active_loc]
        act_g = g_valid[active_loc]
        w_a = p_w[active_loc]
        c_a = p_cnt[active_loc]

        p0_a = (g_p0[act_g] - s_p[act_s, t, 0]) / w_a
        p1_a = (g_p1[act_g] - s_p[act_s, t, 1]) / w_a
        p2_a = (g_p2[act_g] - s_p[act_s, t, 2]) / w_a
        age_a = (g_age[act_g] - s_age[act_s, t]) / c_a
        sc_a = g_sc[act_g] - s_str_cnt[act_s, t]
        str_a = np.where(sc_a > 0.5, (g_str[act_g] - s_str[act_s, t]) / np.maximum(sc_a, 1.0), 0.0)

        ind_features[act_s, t, 0] = p0_a.astype(np.float32)
        ind_features[act_s, t, 1] = p1_a.astype(np.float32)
        ind_features[act_s, t, 2] = p2_a.astype(np.float32)
        ind_features[act_s, t, 3] = np.log1p(c_a).astype(np.float32)
        ind_features[act_s, t, 4] = age_a.astype(np.float32)
        ind_features[act_s, t, 5] = 0.0
        ind_features[act_s, t, 6] = str_a.astype(np.float32)
        ind_features[act_s, t, 7] = (sc_a / c_a).astype(np.float32)
        ind_mask[act_s, t] = 1

    # 4) Publish derived verified panel artifact copying all non-industry files intact.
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
        new_manifest["peer_8k_industry"] = {
            "enabled": True,
            "sic_digits": int(sic_digits),
            "leave_one_out": True,
            "causal_sic_forward_fill": True,
            "num_sic_groups": int(num_groups),
            "stocks_with_causal_sic": int(np.any(stock_sic >= 0, axis=1).sum()),
            "base_panel_directory": str(base_dir),
            "base_panel_manifest_sha256": digest_file(base_dir / "manifest.json"),
            "edgar_features_directory": str(Path(edgar_features_dir).resolve()),
            "edgar_features_manifest_sha256": comp_info["features_manifest_sha256"],
        }
        new_manifest["files"] = file_manifest(directory)
        write_json(directory / "manifest.json", new_manifest)
    return new_manifest
