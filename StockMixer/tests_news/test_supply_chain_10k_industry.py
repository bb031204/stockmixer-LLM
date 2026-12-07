import copy
import gc
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from model import StockMixer
from news_fusion.configuration import compile_config, load_llm_config, read_yaml
from news_fusion.dataset import NewsPanel
from news_fusion.fusion import LinearDemeanedBranch, StockMixerWithNews
from news_fusion.io import SCHEMA as IO_SCHEMA, digest, file_manifest, write_json, write_records
from news_fusion.negative_control import build_control_panel
from news_fusion.protocol import RELEASED_MODEL_SHA256, TargetSplit, backbone_contract, validate_config
from news_fusion.supply_chain_10k_industry import build_supply_chain_10k_industry_panel


class SupplyChain10KIndustryTests(unittest.TestCase):
    def _backbone(self, stocks=12, seed=7):
        torch.manual_seed(seed)
        return StockMixer(stocks=stocks, time_steps=16, channels=5, market=4, scale=3)

    def _inputs(self, stocks=12, seed=11):
        torch.manual_seed(seed)
        x = torch.rand(stocks, 16, 5) * 0.5 + 0.2
        price = x[:, -1, -1:]
        return x, price

    def test_backbone_contract_untouched(self):
        self.assertEqual(backbone_contract()["model_sha256"], RELEASED_MODEL_SHA256)

    def test_linear_demeaned_branch_invariants(self):
        x, price = self._inputs(stocks=16)
        base_model = self._backbone(stocks=16)
        stage1 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state", gate_bias_init=0.0, gate_use_base_return=True,
        )
        stage2 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company", "industry"),
            company_interaction="backbone_state", industry_interaction="linear_demeaned",
            gate_bias_init=0.0, gate_use_base_return=True, freeze_channels=("company",),
        )
        self.assertIsInstance(stage2.branches["industry"], LinearDemeanedBranch)
        self.assertTrue(stage2.industry_demean)
        self.assertIsNone(stage2.branches["industry"].stock_state_dim)
        # Stage-1 company branch loads strictly and remains frozen.
        stage2.branches["company"].load_state_dict(stage1.branches["company"].state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in stage2.branches["company"].parameters() if p.requires_grad), 0)
        self.assertEqual(sum(p.numel() for p in stage2.branches["industry"].parameters() if p.requires_grad), 8)

        # Zero-init starts bitwise identical to Stage-1 even with active industry features, and NaN inactive stays safe.
        c_news, c_mask = torch.rand(16, 8), torch.ones(16, 1)
        i_news = torch.zeros(16, 8)
        i_news[:10, :3] = torch.randn(10, 3) * 0.03
        i_mask = torch.zeros(16, 1)
        i_mask[:10] = 1.0
        stage1.eval(); stage2.eval()
        with torch.inference_mode():
            s1_out = stage1(x, price, company_news=c_news, company_mask=c_mask)
            s2_init = stage2(x, price, company_news=c_news, company_mask=c_mask,
                             industry_news=i_news, industry_mask=i_mask)
            self.assertTrue(torch.equal(s1_out, s2_init))
            nan_i = torch.full((16, 8), float("nan"))
            s2_inact = stage2(x, price, company_news=c_news, company_mask=c_mask,
                              industry_news=nan_i, industry_mask=torch.zeros(16, 1))
            self.assertTrue(torch.equal(s1_out, s2_inact))

        # Gradient on zero-padded slots [3..7] MUST stay exact zero!
        stage2.train()
        pred = stage2(x, price, company_news=c_news, company_mask=c_mask,
                      industry_news=i_news, industry_mask=i_mask)
        ((pred - price * 1.01) ** 2).mean().backward()
        grad = stage2.branches["industry"].head.weight.grad[0]
        self.assertGreater(float(grad[:3].abs().sum().item()), 0.0)
        self.assertEqual(float(grad[3:].abs().max().item()), 0.0)

        # After setting nonzero weights: strictly price-blind, active-mean == 0, inactive == 0, const input == 0!
        with torch.no_grad():
            stage2.branches["industry"].head.weight.copy_(torch.tensor([[0.03, 0.01, 0.005, 0, 0, 0, 0, 0]]))
        stage2.eval()
        with torch.inference_mode():
            _, d1 = stage2(x, price, company_news=c_news, company_mask=c_mask,
                           industry_news=i_news, industry_mask=i_mask, return_details=True)
            _, d2 = stage2(x * 1.9 + 0.2, price, company_news=c_news, company_mask=c_mask,
                           industry_news=i_news, industry_mask=i_mask, return_details=True)
            self.assertTrue(torch.equal(d1["deltas"]["industry"], d2["deltas"]["industry"]))
            self.assertLess(abs(float(d1["deltas"]["industry"][:10, 0].mean().item())), 1e-6)
            self.assertTrue(torch.equal(d1["deltas"]["industry"][10:], torch.zeros(6, 1)))
            const_i = i_news[:10].mean(dim=0, keepdim=True).expand(16, 8).clone()
            _, d_const = stage2(x, price, company_news=c_news, company_mask=c_mask,
                                industry_news=const_i, industry_mask=i_mask, return_details=True)
            self.assertLess(float(d_const["deltas"]["industry"].abs().max().item()), 1e-7)

    def test_config_validation_accepts_linear_demeaned(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            llm = read_yaml(ROOT / "configs/llm.yaml")
            llm["fusion"]["enabled_channels"] = ["company", "industry"]
            llm["fusion"]["industry_interaction"] = "linear_demeaned"
            llm["fusion"]["freeze_channels"] = ["company"]
            llm["fusion"]["stage1_checkpoint"] = "outputs/dummy_stage1/checkpoints/best_model.pt"
            llm["panels"]["NASDAQ"] = "outputs/dummy_panel"
            llm["baseline_checkpoint"] = "outputs/dummy_e0/checkpoints/best_model.pt"
            llm_path = tmp_path / "llm_ci_10k.yaml"
            llm_path.write_text(yaml.safe_dump(llm, sort_keys=False), encoding="utf-8")
            loaded = load_llm_config(llm_path)
            self.assertEqual(loaded["fusion"]["industry_interaction"], "linear_demeaned")

            sm = read_yaml(ROOT / "configs/stockmixer.yaml")
            sm["llm"]["enabled"] = True
            sm["llm"]["config"] = str(llm_path)
            compiled = compile_config(ROOT, ROOT / "configs/stockmixer.yaml", sm, dataset="NASDAQ")
            validate_config(compiled)
            self.assertEqual(compiled["fusion"]["industry_interaction"], "linear_demeaned")

    def _make_synthetic_market_and_panel(self, root, dates, stock_uids, returns_mat, mode="retrospective"):
        n, t = len(stock_uids), len(dates)
        axis_obj = {
            "dataset": "NASDAQ",
            "stock_uids": list(stock_uids),
            "trading_dates": list(dates),
            "train_end_idx": t - 6,
            "valid_end_idx": t - 3,
            "market_num": 4,
        }
        # Minimal verified MarketData artifact with consistent price / eod close / returns
        mdir = root / "market_NASDAQ"
        mdir.mkdir(parents=True)
        write_json(mdir / "axis.json", axis_obj)
        rets_f = np.asarray(returns_mat, dtype=np.float64)
        price = np.ones((n, t), dtype=np.float64)
        for day_i in range(1, t):
            price[:, day_i] = price[:, day_i - 1] * (1.0 + rets_f[:, day_i])
        train_end = t - 6
        price = (price / price[:, :train_end].max(axis=1, keepdims=True)).astype(np.float32)
        exact_rets = np.zeros((n, t), dtype=np.float32)
        exact_rets[:, 1:] = ((price[:, 1:].astype(np.float64) - price[:, :-1]) / price[:, :-1]).astype(np.float32)
        eod = np.repeat(price[:, :, None], 5, axis=2)
        np.save(mdir / "eod.npy", eod)
        np.save(mdir / "price.npy", price)
        np.save(mdir / "mask.npy", np.ones((n, t), dtype=np.float32))
        np.save(mdir / "returns.npy", exact_rets)
        np.save(mdir / "scale.npy", np.ones((n, 5), dtype=np.float32))
        id_lines = ["stock_uid,array_index,dataset,ticker"] + [
            f"{u},{i},NASDAQ,{u.split(':', 1)[1]}" for i, u in enumerate(stock_uids)
        ]
        (mdir / "stock_identity.csv").write_text("\n".join(id_lines) + "\n", encoding="utf-8")
        write_json(mdir / "source_hashes.json", {})
        split = TargetSplit(t, train_end, t - 3, 16, 1)
        m_man = {
            "schema_version": "stockmixer_strict_v1",
            "kind": "strict_market_data",
            "dataset": "NASDAQ",
            "backbone": backbone_contract(),
            "stock_axis_hash": digest(list(stock_uids)),
            "date_axis_hash": digest(list(dates)),
            "train_end_idx": train_end,
            "valid_end_idx": t - 3,
            "lookback": 16,
            "steps": 1,
            "shape": [n, t, 5],
            "split": split.describe(list(dates)),
            "preprocessing": {"mode": "train_max_ratio", "fit_end_exclusive": train_end},
            "files": file_manifest(mdir),
        }
        write_json(mdir / "manifest.json", m_man)

        # Minimal 8-dim base NewsPanel artifact
        pdir = root / "base_panel"
        pdir.mkdir(parents=True)
        write_json(pdir / "axis.json", axis_obj)
        np.save(pdir / "trading_dates.npy", np.array(dates))
        np.savez(pdir / "embedding_transform.npz", components=np.zeros((0, 0), dtype=np.float32))
        sched_rows = [{"date": d, "decision_cutoff_at": f"{d}T16:00:00-05:00"} for d in dates]
        write_records(pdir / "decision_schedule.jsonl", sched_rows)
        write_records(pdir / "provenance.jsonl", [])
        for ch in ("company", "industry", "market"):
            shape = (t, 8) if ch == "market" else (n, t, 8)
            mshape = (t,) if ch == "market" else (n, t)
            f_arr = np.zeros(shape, dtype=np.float32)
            m_arr = np.zeros(mshape, dtype=np.uint8)
            if ch == "company":
                f_arr[0, 5, 0] = 0.8
                m_arr[0, 5] = 1
            np.save(pdir / f"{ch}_news_daily.npy", f_arr)
            np.save(pdir / f"{ch}_news_mask.npy", m_arr)
        p_man = {
            "schema_version": IO_SCHEMA,
            "kind": "daily_news_panel",
            "dataset": "NASDAQ",
            "mode": mode,
            "availability_comparison": "strictly_before_cutoff",
            "feature_dim": 8,
            "n_stocks": n,
            "n_dates": t,
            "stock_axis_hash": digest(list(stock_uids)),
            "trading_dates_hash": digest(list(dates)),
            "lookback_sessions": 5,
            "decay_tau_sessions": 3.0,
            "simulated_latency_seconds": 0,
            "market_layout": "shared_date",
            "transform": {"components": 0, "training_decision_start_inclusive": 15, "training_decision_end_exclusive": t - 7},
            "article_encoder": {"model_id": "ProsusAI/finbert"},
            "coverage": {c: {"active_cells": 0, "total_cells": n * t} for c in ("company", "industry", "market")},
            "files": file_manifest(pdir),
        }
        write_json(pdir / "manifest.json", p_man)
        return mdir, pdir

    def test_supply_chain_panel_causality_ttl_self_guard_and_negative_control(self):
        dates = [f"2016-01-{d:02d}" for d in range(4, 30)]  # 26 trading days
        uids = ["NASDAQ:SUP1", "NASDAQ:SUP2", "NASDAQ:CUST1", "NASDAQ:CUST2", "NASDAQ:OTHER"]
        n, t = len(uids), len(dates)
        rets = np.zeros((n, t), dtype=np.float32)
        # CUST1 (idx 2) has +0.02 return on every day; OTHER (idx 4) = 0 -> median is 0.0 -> CUST1 excess = +0.02.
        rets[2, :] = 0.02
        rets[3, :] = -0.01

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir, pdir = self._make_synthetic_market_and_panel(root, dates, uids, rets, mode="retrospective")
            # Edge 1: CUST1 -> SUP1 disclosed AFTER close on dates[5] (16:05) -> MUST NOT activate until dates[6]!
            # With edge_ttl=4 -> active strictly on dates[6, 7, 8, 9], then expires at dates[10]!
            # Edge 2: Self-link CUST1 -> CUST1 MUST be ignored!
            edges_path = root / "edges.jsonl"
            write_records(edges_path, [
                {
                    "supplier_cik": "0000000001", "supplier_stock_uids": ["NASDAQ:SUP1"],
                    "customer_cik": "0000000003", "customer_stock_uids": ["NASDAQ:CUST1"],
                    "accepted_at": f"{dates[5]}T16:05:00-05:00", "publication_precision": "second",
                    "revenue_share_pct": 25.0,
                },
                {
                    "supplier_cik": "0000000003", "supplier_stock_uids": ["NASDAQ:CUST1"],
                    "customer_cik": "0000000003", "customer_stock_uids": ["NASDAQ:CUST1"],
                    "accepted_at": f"{dates[2]}T10:00:00-05:00", "publication_precision": "second",
                    "revenue_share_pct": 50.0,
                },
            ])
            out_dir = root / "out_panel"
            mf = build_supply_chain_10k_industry_panel(pdir, edges_path, [mdir], out_dir, edge_ttl=4, project=None)
            panel = NewsPanel(out_dir)  # full hash & zero-fill validation

            # Company tensor preserved bit-for-bit
            self.assertTrue(np.array_equal(
                np.load(pdir / "company_news_daily.npy"),
                np.load(out_dir / "company_news_daily.npy"),
            ))
            imask = np.asarray(panel.masks["industry"])
            ifeat = np.asarray(panel.features["industry"])

            # Strict causality + TTL: SUP1 (idx 0) active ONLY on [6, 7, 8, 9]!
            self.assertEqual(imask[0, 5], 0)
            self.assertEqual(imask[0, 6:10].tolist(), [1, 1, 1, 1])
            self.assertEqual(imask[0, 10], 0)
            # Self-link CUST1 (idx 2) strictly excluded!
            self.assertEqual(int(imask[2].sum()), 0)
            self.assertEqual(mf["supply_chain_10k_industry"]["self_links_skipped"], 1)
            # Trailing padding slots [3..7] strictly zero, slot 0 == 0.05*tanh(0.02/0.05)
            self.assertEqual(float(np.abs(ifeat[:, :, 3:]).max()), 0.0)
            expected_r1 = float(0.05 * np.tanh(0.02 / 0.05))
            self.assertAlmostEqual(float(ifeat[0, 6, 0]), expected_r1, places=6)

            # Compatible with industry negative_control builder!
            ctrl_dir = root / "ctrl_ind_sp"
            build_control_panel(out_dir, ctrl_dir, "stock_permuted", seed=20261128, channel="industry")
            ctrl_panel = NewsPanel(ctrl_dir)
            del imask, ifeat, panel, ctrl_panel
            gc.collect()

            # Rejects observed_pit mode!
            _, pit_dir = self._make_synthetic_market_and_panel(root / "pit", dates, uids, rets, mode="observed_pit")
            with self.assertRaises(ValueError):
                build_supply_chain_10k_industry_panel(pit_dir, edges_path, [mdir], root / "pit_out", project=None)
            gc.collect()


if __name__ == "__main__":
    unittest.main()
