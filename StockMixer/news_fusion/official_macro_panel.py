"""Derived official-macro market channel panel overlaid onto a verified 8-dim Peer-8K panel.

Replaces ONLY the `market` channel with strictly causal official agency first releases
(FOMC / BLS / BEA via news_fusion/official_events.py, news_routes=False), keeping `company`
and `industry` tensors bit-for-bit identical to `base_panel_dir`.
"""
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import market_quality as mq
from .io import digest_file, file_manifest, new_artifact, now, read_records, write_json, write_records
from .official_events import load_encoded as load_official_encoded
from .panel import _entry_strength, relationship_valid
from .time_axis import Axis, Schedule, timestamp


def build_official_macro_panel(base_panel_dir, official_features_dir, output_dir,
                               dedup_window_sessions=1, dedup_cosine_threshold=0.92):
    """Overlay FinBERT-encoded official macro releases onto an 8-dim base panel."""
    base_dir = Path(base_panel_dir).resolve()
    manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("feature_dim") != 8:
        raise ValueError("Official macro overlay currently expects an 8-dim base panel (use_embedding=false).")
    mode = manifest["mode"]
    if mode == "observed_pit":
        raise ValueError("Retrospective official macro releases are forbidden in observed_pit mode.")

    axis = Axis.load(base_dir / "axis.json")
    schedule = Schedule(axis, read_records(base_dir / "decision_schedule.jsonl"))
    lookback = int(manifest["lookback_sessions"])
    tau = float(manifest["decay_tau_sessions"])
    latency = float(manifest["simulated_latency_seconds"])
    relation_time_basis = manifest.get("relation_time_basis", "decision_and_event")
    decision_lookback = int(manifest.get("transform", {}).get("training_decision_start_inclusive", 15)) + 1
    total = len(axis.dates)

    records, vectors, official_routes, official_info = load_official_encoded(official_features_dir, axis.dataset)
    encoder, other = manifest["article_encoder"], official_info["encoder"]
    if any(encoder.get(k) != other.get(k) for k in ("model_id", "model_revision", "max_length", "embedding_method", "preprocessing_version")):
        raise ValueError("Official events were encoded with a different FinBERT configuration.")

    route_by_sid = {r["source_id"]: r for r in official_routes}
    groups = defaultdict(dict)  # t -> {content_hash: entry}
    ordered = []
    for a in records:
        if a.get("finbert_status") != "success":
            continue
        if a["source_id"] not in route_by_sid:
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
        lk = route_by_sid[sid]
        strength, _ = _entry_strength(a, lk)
        pub = a["published_at"]
        pub_date = pub[:10] if len(pub) == 10 else timestamp(pub).tz_convert("America/New_York").strftime("%Y-%m-%d")
        content_hash = a["input_text_hash"]
        for t in range(first, min(pub_sess + lookback, total)):
            if not relationship_valid(lk, axis.dates[t], pub_date, schedule.cutoffs[t], mode, relation_time_basis):
                continue
            existing = groups[t].get(content_hash)
            if existing is not None:
                if strength is not None and (existing["strength"] is None or strength > existing["strength"]):
                    existing["strength"] = strength
                continue
            groups[t][content_hash] = {
                "article": a,
                "age": t - pub_sess,
                "first_session": first,
                "strength": strength,
            }

    if not groups:
        raise ValueError("No eligible official macro releases fell inside the dataset trading axis.")

    # Independent event clustering (exact same logic as panel.py).
    market_entries = {}
    market_days = defaultdict(set)
    for t, unique in groups.items():
        for e in unique.values():
            a = e["article"]
            market_days[t].add(a["source_id"])
            market_entries.setdefault(a["source_id"], {
                "source_id": a["source_id"],
                "session": t - e["age"],
                "event_type": a.get("event_type"),
                "embedding_row": a["embedding_row"],
            })
    event_of = mq.cluster_events(list(market_entries.values()), vectors, dedup_window_sessions, dedup_cosine_threshold)
    event_types = {sid: entry["event_type"] for sid, entry in market_entries.items()}

    mkt_features = np.zeros((total, 8), dtype=np.float32)
    mkt_mask = np.zeros((total,), dtype=np.uint8)
    new_market_prov = []

    for t, unique in sorted(groups.items()):
        entries = list(unique.values())
        weights = np.exp(-np.array([e["age"] for e in entries], dtype=np.float64) / tau)
        events = [event_of[e["article"]["source_id"]] for e in entries]
        totals = defaultdict(float)
        for ev_id, w in zip(events, weights):
            totals[ev_id] += float(w)
        weights = np.array([w / totals[ev_id] for ev_id, w in zip(events, weights)], dtype=np.float64)
        weights /= weights.sum()

        arows = [e["article"] for e in entries]
        row = np.zeros(8, dtype=np.float32)
        row[:3] = (weights @ np.array([[a["p_positive"], a["p_negative"], a["p_neutral"]] for a in arows], dtype=np.float64)).astype(np.float32)
        row[3] = np.float32(np.log1p(len(set(events))))
        row[4] = np.float32(np.mean([e["age"] for e in entries]))
        row[5] = np.float32(0.0)
        strengths = [e["strength"] for e in entries if e["strength"] is not None]
        row[6] = np.float32(np.mean(strengths)) if strengths else np.float32(0.0)
        row[7] = np.float32(len(strengths) / len(entries))
        mkt_features[t] = row
        mkt_mask[t] = 1

        for e, w in zip(entries, weights):
            new_market_prov.append({
                "source_id": e["article"]["source_id"],
                "channel": "market",
                "stock_uid": None,
                "decision_idx": int(t),
                "first_available_session": int(e["first_session"]),
                "weight": float(w),
                "exposure_weight": 1.0,
                "inferred": False,
                "market_event_id": event_of[e["article"]["source_id"]],
            })

    policy = {
        "news_routes": False,
        "evidence_basis": ["source_text"],
        "official_events": str(Path(official_features_dir).resolve()),
        "event_dedup": {"window_sessions": int(dedup_window_sessions), "cosine_threshold": float(dedup_cosine_threshold)},
        "gates": {
            "min_events": {"train": 15, "valid": 5, "test": 3},
            "min_active_days": {"train": 30, "valid": 10, "test": 10},
            "max_event_type_share": None,
        },
        "evaluation": None,
    }
    quality = {
        "policy": policy,
        "news_routes_total": (manifest.get("market_quality") or {}).get("news_routes_total", 0),
        "news_routes_kept": 0,
        "news_route_evidence_basis": {},
        "official": official_info,
        "market_articles": len(market_entries),
        "market_events": len(set(event_of.values())),
        "speculative_summary_articles": 0,
        "count_feature_basis": "independent_events",
        "splits": mq.coverage(sorted((t, sorted(ids)) for t, ids in market_days.items()), event_of, event_types, axis, decision_lookback),
    }

    skip_files = {
        "manifest.json",
        "market_news_daily.npy",
        "market_news_mask.npy",
        "official_market_routes.jsonl",
        "provenance.jsonl",
    }
    with new_artifact(output_dir) as directory:
        for item in sorted(base_dir.iterdir()):
            if item.name in skip_files:
                continue
            if item.is_file():
                shutil.copy2(item, directory / item.name)
        np.save(directory / "market_news_daily.npy", mkt_features)
        np.save(directory / "market_news_mask.npy", mkt_mask)
        write_records(directory / "official_market_routes.jsonl", official_routes)

        # Keep non-market provenance untouched and append exact official-macro market provenance.
        with (base_dir / "provenance.jsonl").open("r", encoding="utf-8") as src, \
             (directory / "provenance.jsonl").open("w", encoding="utf-8") as dst:
            for line in src:
                if '"channel": "market"' in line or '"channel":"market"' in line:
                    obj = json.loads(line)
                    if obj.get("channel") == "market":
                        continue
                dst.write(line)
            for rec in new_market_prov:
                dst.write(json.dumps(rec) + "\n")

        new_manifest = dict(manifest)
        new_manifest["created_at"] = now()
        new_manifest["market_layout"] = "shared_date"
        new_manifest["market_quality"] = quality
        new_manifest["coverage"] = dict(manifest["coverage"])
        new_manifest["coverage"]["market"] = {
            "active_cells": int(mkt_mask.sum()),
            "total_cells": int(mkt_mask.size),
        }
        new_manifest["official_macro_overlay"] = {
            "enabled": True,
            "base_panel_directory": str(base_dir),
            "base_panel_manifest_sha256": digest_file(base_dir / "manifest.json"),
            "official_features_directory": str(Path(official_features_dir).resolve()),
            "official_features_manifest_sha256": official_info["features_manifest_sha256"],
        }
        new_manifest["files"] = file_manifest(directory)
        write_json(directory / "manifest.json", new_manifest)
    return new_manifest
