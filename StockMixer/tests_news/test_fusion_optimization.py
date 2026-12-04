import copy
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from model import StockMixer, get_loss
from news_fusion.configuration import compile_config, load_llm_config, read_yaml
from news_fusion.experiment import _fusion_training_loss, make_model
from news_fusion.fusion import StockMixerWithNews
from news_fusion.protocol import validate_config


class FusionOptimizationTests(unittest.TestCase):
    def _backbone(self, stocks=12, seed=7):
        torch.manual_seed(seed)
        return StockMixer(stocks=stocks, time_steps=16, channels=5, market=4, scale=3)

    def _inputs(self, stocks=12, seed=11):
        torch.manual_seed(seed)
        x = torch.rand(stocks, 16, 5) * 0.5 + 0.2
        price = x[:, -1, -1:]
        return x, price

    def test_market_demean_zero_init_and_zero_news_invariance(self):
        x, price = self._inputs(stocks=12)
        base_model = self._backbone(stocks=12)
        legacy_inter = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("market",),
            market_interaction="backbone_state", gate_bias_init=-2.0, market_demean=False,
        )
        demeaned = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("market",),
            market_interaction="backbone_state_demeaned", gate_bias_init=0.0,
        )
        self.assertEqual(set(legacy_inter.state_dict().keys()), set(demeaned.state_dict().keys()))
        self.assertFalse(demeaned.branches["market"].head.weight.requires_grad)
        self.assertFalse(demeaned.branches["market"].head.bias.requires_grad)
        self.assertTrue(demeaned.branches["market"].interaction.weight.requires_grad)

        demeaned.eval()
        with torch.inference_mode():
            base_out = demeaned.stock_mixer(x)
            # Zero-initialized interaction starts identically at E0 even with gate_bias_init=0.0.
            pred_active = demeaned(
                x, price,
                market_news=torch.tensor([[0.7, 0.1, 0.2, 1.0, 2.0, 0.0, 1.0, 0.5]]),
                market_mask=torch.ones(1, 1),
            )
            self.assertTrue(torch.equal(pred_active, base_out))
            # Zero-news invariance with NaN features.
            nan_news = torch.full((1, 8), float("nan"))
            pred_inactive = demeaned(x, price, market_news=nan_news, market_mask=torch.zeros(1, 1))
            self.assertTrue(torch.equal(pred_inactive, base_out))

    def test_market_demean_removes_constant_shift_and_changes_ranks(self):
        x, price = self._inputs(stocks=16)
        model = StockMixerWithNews(
            self._backbone(stocks=16), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("market",),
            market_interaction="backbone_state", gate_bias_init=0.0, market_demean=True,
        )
        branch = model.branches["market"]
        with torch.no_grad():
            # Put a huge bias in head to verify head(h) is completely bypassed.
            branch.head.bias.fill_(5.0)
            branch.head.weight.fill_(1.0)
            torch.manual_seed(19)
            branch.interaction.weight.copy_(torch.randn_like(branch.interaction.weight) * 0.5)
        model.eval()
        with torch.inference_mode():
            _, details = model(
                x, price,
                market_news=torch.tensor([[0.8, 0.1, 0.1, 1.5, 3.0, 0.2, 0.9, 0.4]]),
                market_mask=torch.ones(1, 1),
                return_details=True,
            )
        delta = details["deltas"]["market"][:, 0]
        self.assertLess(abs(float(delta.mean().item())), 1e-6)
        self.assertGreater(float(delta.std().item()), 1e-3)
        base_rank = torch.argsort(details["baseline_return"][:, 0])
        final_rank = torch.argsort(details["baseline_return"][:, 0] + delta)
        self.assertFalse(torch.equal(base_rank, final_rank))

    def test_market_demean_requires_backbone_state(self):
        with self.assertRaises(ValueError):
            StockMixerWithNews(
                self._backbone(), news_dim=8, hidden_dim=8,
                enabled_channels=("market",), market_interaction="none", market_demean=True,
            )

    def test_gate_bias_init_unblocks_initial_gradient(self):
        x, price = self._inputs(stocks=12)
        truth = torch.linspace(-0.03, 0.03, 12).unsqueeze(1)
        valid_mask = torch.ones(12, 1)
        ind_news = torch.zeros(12, 8)
        ind_news[:3] = torch.tensor([0.7, 0.2, 0.1, 1.0, 1.0, 0.0, 1.0, 0.8])
        ind_mask = torch.zeros(12, 1)
        ind_mask[:3] = 1.0

        grads = {}
        for bias in (-2.0, 0.0):
            torch.manual_seed(42)
            model = StockMixerWithNews(
                self._backbone(stocks=12), news_dim=8, hidden_dim=8, dropout=0.0,
                freeze_backbone=True, enabled_channels=("industry",),
                gate_bias_init=bias,
            )
            self.assertAlmostEqual(float(model.branches["industry"].gate.bias.item()), bias, places=6)
            pred = model(x, price, industry_news=ind_news, industry_mask=ind_mask)
            loss, _, _, _ = _fusion_training_loss(pred, truth, price, valid_mask, ind_mask, alpha=1.0)
            loss.backward()
            grads[bias] = float(model.branches["industry"].head.weight.grad.norm().item())
        self.assertGreater(grads[0.0], grads[-2.0] * 3.0)

    def test_active_news_loss_concentrates_sparse_signal_and_matches_sign(self):
        torch.manual_seed(5)
        stocks = 20
        price = torch.ones(stocks, 1)
        truth = torch.linspace(-0.05, 0.05, stocks).unsqueeze(1)
        valid_mask = torch.ones(stocks, 1)
        active_mask = torch.zeros(stocks, 1)
        active_mask[0, 0] = 1.0
        active_mask[1, 0] = 1.0

        # Active-only loss produces much stronger gradient on sparse active stocks than 1/N-diluted get_loss.
        pred_a = (1.0 + truth * 0.2).clone().detach().requires_grad_(True)
        loss_active, _, _, _ = _fusion_training_loss(pred_a, truth, price, valid_mask, active_mask, alpha=1.0)
        loss_active.backward()
        grad_active = float(pred_a.grad[:2].norm().item())

        pred_b = (1.0 + truth * 0.2).clone().detach().requires_grad_(True)
        loss_full, _, _, _ = get_loss(pred_b, truth, price, valid_mask, stocks, alpha=1.0)
        loss_full.backward()
        grad_full = float(pred_b.grad[:2].norm().item())
        self.assertGreater(grad_active, grad_full * 5.0)

        # Ranking sign check: inverted predictions on active stocks have strictly higher rank loss.
        good_pred = 1.0 + truth
        bad_pred = 1.0 - truth
        _, _, rank_good, _ = _fusion_training_loss(good_pred, truth, price, valid_mask, active_mask, alpha=1.0)
        _, _, rank_bad, _ = _fusion_training_loss(bad_pred, truth, price, valid_mask, active_mask, alpha=1.0)
        self.assertAlmostEqual(float(rank_good.item()), 0.0, places=7)
        self.assertGreater(float(rank_bad.item()), 0.0)

        # Zero active news returns exact zero loss cleanly.
        zero_loss, zero_mse, zero_rank, _ = _fusion_training_loss(
            bad_pred, truth, price, valid_mask, torch.zeros_like(active_mask), alpha=1.0
        )
        self.assertEqual(float(zero_loss.item()), 0.0)
        self.assertEqual(float(zero_mse.item()), 0.0)
        self.assertEqual(float(zero_rank.item()), 0.0)

    def test_gate_without_base_return_and_scale_invariant_ic_loss(self):
        x, price = self._inputs(stocks=16)
        model = StockMixerWithNews(
            self._backbone(stocks=16), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",),
            gate_bias_init=0.0, gate_use_base_return=False,
        )
        self.assertEqual(model.branches["company"].gate.in_features, 8)
        with torch.no_grad():
            model.branches["company"].head.weight.fill_(0.1)
            model.branches["company"].gate.weight.fill_(0.2)
        news = torch.ones(16, 8) * 0.5
        mask = torch.ones(16, 1)
        model.eval()
        with torch.inference_mode():
            _, d1 = model(x, price, company_news=news, company_mask=mask, return_details=True)
            # Perturb stock_x so base_return changes while news is identical: delta must NOT depend on base_return!
            _, d2 = model(x * 1.3, price, company_news=news, company_mask=mask, return_details=True)
        self.assertTrue(torch.allclose(d1["deltas"]["company"], d2["deltas"]["company"], atol=1e-7))

        # Scale-invariant IC loss: scaling & shifting return_ratio leaves rank_loss strictly unchanged.
        truth = torch.linspace(-0.04, 0.04, 16).unsqueeze(1)
        valid_mask = torch.ones(16, 1)
        active_mask = torch.zeros(16, 1)
        active_mask[:4] = 1.0
        r_raw = truth * 0.3 + torch.sin(torch.arange(16, dtype=torch.float32)).unsqueeze(1) * 0.01
        pred_1 = price * (1.0 + r_raw)
        pred_scaled = price * (1.0 + (r_raw * 0.25 - 0.003))
        _, _, ic_rank_1, _ = _fusion_training_loss(pred_1, truth, price, valid_mask, active_mask, alpha=1.0, ranking_loss="ic")
        _, _, ic_rank_2, _ = _fusion_training_loss(pred_scaled, truth, price, valid_mask, active_mask, alpha=1.0, ranking_loss="ic")
        self.assertAlmostEqual(float(ic_rank_1.item()), float(ic_rank_2.item()), places=8)
        # Better correlation yields strictly lower IC rank_loss.
        pred_better = price * (1.0 + truth * 0.8)
        _, _, ic_rank_better, _ = _fusion_training_loss(pred_better, truth, price, valid_mask, active_mask, alpha=1.0, ranking_loss="ic")
        self.assertLess(float(ic_rank_better.item()), float(ic_rank_1.item()))

    def test_company_backbone_state_interaction(self):
        x, price = self._inputs(stocks=12)
        base_model = self._backbone(stocks=12)
        model = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",),
            market_interaction="none", company_interaction="backbone_state",
            gate_bias_init=0.0, gate_use_base_return=True,
        )
        branch = model.branches["company"]
        self.assertEqual(branch.stock_state_dim, 40)
        self.assertFalse(branch.cross_sectional_only)
        self.assertTrue(branch.head.weight.requires_grad)
        self.assertTrue(branch.head.bias.requires_grad)
        self.assertTrue(branch.interaction.weight.requires_grad)
        self.assertIsNone(model.branches["market"].stock_state_dim)

        news = torch.tensor([[0.7, 0.2, 0.1, 1.0, 1.5, 0.0, 1.0, 0.5]]).expand(12, 8).clone()
        mask = torch.ones(12, 1)
        model.eval()
        with torch.inference_mode():
            base_out = model.stock_mixer(x)
            # Zero-initialized head & interaction starts strictly equal to E0.
            pred_init = model(x, price, company_news=news, company_mask=mask)
            self.assertTrue(torch.equal(pred_init, base_out))
            # Inactive slots with NaN stay strictly equal to E0.
            nan_news = torch.full((12, 8), float("nan"))
            pred_inactive = model(x, price, company_news=nan_news, company_mask=torch.zeros(12, 1))
            self.assertTrue(torch.equal(pred_inactive, base_out))

        # Nonzero interaction produces stock-state-dependent deltas even for identical company_news.
        with torch.no_grad():
            torch.manual_seed(23)
            branch.interaction.weight.copy_(torch.randn_like(branch.interaction.weight) * 0.5)
        with torch.inference_mode():
            _, details = model(x, price, company_news=news, company_mask=mask, return_details=True)
        delta = details["deltas"]["company"][:, 0]
        self.assertGreater(float(delta.std().item()), 1e-4)

        with self.assertRaises(ValueError):
            StockMixerWithNews(
                self._backbone(), news_dim=8, hidden_dim=8,
                enabled_channels=("company",), company_interaction="invalid",
            )

    def test_config_validation_and_baseline_isolation(self):
        llm_path = ROOT / "configs/llm.yaml"
        llm = load_llm_config(llm_path)
        self.assertEqual(llm["fusion"]["market_interaction"], "backbone_state_demeaned")
        self.assertEqual(llm["fusion"]["company_interaction"], "backbone_state")
        self.assertEqual(llm["fusion"]["gate_bias_init"], 0.0)
        self.assertEqual(llm["fusion"]["gate_use_base_return"], True)
        self.assertEqual(llm["training"]["weight_decay"], 0.001)
        self.assertEqual(llm["training"]["alpha"], 1.0)
        self.assertEqual(llm["training"]["active_news_loss"], True)
        self.assertEqual(llm["training"]["ranking_loss"], "pairwise_hinge")
        self.assertEqual(llm["training"]["test_policy"], "reference_epoch_final_best")

        # Baseline config (llm.enabled=false) must remain strictly isolated from llm.yaml's training overrides.
        base_raw = read_yaml(ROOT / "configs/stockmixer.yaml")
        base_only = copy.deepcopy(base_raw)
        base_only["llm"]["enabled"] = False
        compiled_base = compile_config(ROOT, ROOT / "configs/stockmixer.yaml", base_only, "NASDAQ")
        self.assertEqual(compiled_base["training"]["alpha"], base_raw["training"]["alpha"])
        self.assertNotIn("weight_decay", compiled_base["training"])
        self.assertNotIn("active_news_loss", compiled_base["training"])
        self.assertNotIn("ranking_loss", compiled_base["training"])
        for fusion_only_key, value in (("weight_decay", 0.001), ("active_news_loss", True), ("ranking_loss", "ic")):
            bad_base = copy.deepcopy(compiled_base)
            bad_base["training"][fusion_only_key] = value
            with self.assertRaises(ValueError):
                validate_config(bad_base)

        # Invalid option combinations are rejected by load_llm_config and validate_config.
        raw_llm = read_yaml(llm_path)
        bad_cases = [
            lambda c: c["fusion"].__setitem__("gate_bias_init", 3.0),
            lambda c: c["fusion"].__setitem__("gate_bias_init", -6.0),
            lambda c: c["fusion"].__setitem__("company_interaction", "backbone_state_demeaned"),
            lambda c: c["fusion"].__setitem__("gate_use_base_return", "no"),
            lambda c: c["fusion"].update({"market_interaction": "none", "market_demean": True}),
            lambda c: c["training"].__setitem__("weight_decay", -0.01),
            lambda c: c["training"].__setitem__("alpha", -0.5),
            lambda c: c["training"].__setitem__("active_news_loss", "yes"),
            lambda c: c["training"].__setitem__("ranking_loss", "cosine"),
            lambda c: c["training"].__setitem__("test_policy", "peek_test"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, mutate in enumerate(bad_cases):
                bad = copy.deepcopy(raw_llm)
                mutate(bad)
                bad_path = Path(tmp) / f"bad_{idx}.yaml"
                bad_path.write_text(yaml.safe_dump(bad, sort_keys=False), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"case {idx} should fail"):
                    load_llm_config(bad_path)

        # Compiled fusion config passes validate_config and make_model wires new parameters cleanly.
        compiled_fusion = copy.deepcopy(compiled_base)
        compiled_fusion["workflow"]["mode"] = "fusion"
        compiled_fusion["workflow"]["baseline_checkpoint"] = "outputs/baseline/checkpoints/best_model.pt"
        compiled_fusion["news"]["panel"] = "outputs/panel"
        compiled_fusion["fusion"].update({
            "news_dim": 8,
            "hidden_dim": 8,
            "market_interaction": "backbone_state_demeaned",
            "company_interaction": "backbone_state",
            "gate_bias_init": 0.0,
            "gate_use_base_return": False,
        })
        compiled_fusion["training"].update({
            "weight_decay": 0.001,
            "alpha": 1.0,
            "active_news_loss": True,
            "ranking_loss": "ic",
        })
        validate_config(compiled_fusion)

        class _DummyAxis:
            stock_uids = [f"s{i}" for i in range(12)]
            source = {"market_num": 4}

        class _DummyData:
            axis = _DummyAxis()

        built = make_model(_DummyData(), compiled_fusion, torch.device("cpu"), fusion=True)
        self.assertTrue(built.market_demean)
        self.assertEqual(built.company_interaction, "backbone_state")
        self.assertEqual(built.branches["company"].stock_state_dim, 40)
        self.assertFalse(built.branches["company"].cross_sectional_only)
        self.assertEqual(built.gate_bias_init, 0.0)
        self.assertFalse(built.gate_use_base_return)
        self.assertEqual(built.branches["company"].gate.in_features, 8)
        self.assertTrue(built.branches["market"].cross_sectional_only)
        self.assertFalse(built.branches["industry"].cross_sectional_only)

    def test_reference_epoch_final_best_policy(self):
        import contextlib
        import io
        import json
        from unittest.mock import patch
        from news_fusion import experiment as exp
        from news_fusion.outputs import verify_bundle
        from tests_news.test_workflow import setup_project, temporary_project, ToyModel

        with temporary_project() as tmp:
            root = Path(tmp)
            config = setup_project(root)
            config["training"]["test_policy"] = "reference_epoch_final_best"
            buf = io.StringIO()
            with patch.object(exp, "make_model", side_effect=lambda *a: ToyModel()), contextlib.redirect_stdout(buf):
                manifest = exp.train(root, config, root / "outputs/data", root / "outputs/ref_run", epochs=2, smoke=True)
            console_out = buf.getvalue()
            # Console still prints TestIC per epoch as read-only reference (like E0):
            self.assertEqual(console_out.count("TestIC="), 2)
            # Formal test evaluation runs strictly ONCE on best Val checkpoint:
            self.assertEqual(manifest["final_test_evaluations"], 1)
            self.assertEqual(manifest["test_evaluations"], 1)
            self.assertEqual(manifest["epoch_test_evaluations"], 0)
            # Epoch history contains only Train and Validation columns, zero test_* columns:
            history = json.loads((root / "outputs/ref_run/tables/history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history), 2)
            for row in history:
                self.assertFalse(any(k.startswith("test_") for k in row), msg=f"unexpected test key in {list(row)}")
            ckpt = exp.load_run_checkpoint(root / "outputs/ref_run/checkpoints/best_model.pt")
            self.assertIsNone(ckpt["epoch_test"])
            verify_bundle(root / "outputs/ref_run")

    def test_explicit_8k_item_features_normalization_panel_and_config(self):
        import gc
        import json
        import numpy as np
        from news_fusion.dataset import NewsPanel
        from news_fusion.encoder import encode_articles
        from news_fusion.panel import build_panel
        from news_fusion.pipeline import validate_panel_settings
        from news_fusion.validation import ITEM_CODES, ITEM_DIM, ITEM_FEATURE_NAMES
        from tests_news.test_pipeline import FakeBackend, article, company, make_axis

        # 1) NewsBranch keeps bounded [0,1] item features unnormalized (NO LayerNorm) for both embed_dim=0 and embed_dim>0.
        x, price = self._inputs(stocks=12)
        base_model = self._backbone(stocks=12)
        model_no_emb = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8 + ITEM_DIM, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state", gate_bias_init=0.0, item_dim=ITEM_DIM,
        )
        branch = model_no_emb.branches["company"]
        self.assertEqual(branch.item_dim, ITEM_DIM)
        self.assertEqual(branch.embed_dim, 0)
        self.assertIsNone(branch.embed_norm)
        sample = torch.zeros(2, 8 + ITEM_DIM, dtype=torch.float32)
        sample[0, :3] = torch.tensor([0.7, 0.2, 0.1])
        sample[0, 3:8] = torch.tensor([2.0, 5.0, 0.0, 0.8, 1.0])
        sample[0, 8:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        sample[1, :3] = torch.tensor([0.1, 0.6, 0.3])
        sample[1, 3:8] = torch.tensor([1.0, 2.5, 0.0, 0.5, 0.5])
        sample[1, 8:] = torch.tensor([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])
        normed = branch._normalize_inputs(sample)
        self.assertTrue(torch.equal(normed[:, :3], sample[:, :3]))
        self.assertTrue(torch.allclose(normed[0, 3:8], torch.tensor([1.0, 1.0, 0.0, 0.8, 1.0])))
        self.assertTrue(torch.equal(normed[:, 8:], sample[:, 8:]))

        model_with_emb = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8 + 4 + ITEM_DIM, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",), item_dim=ITEM_DIM,
        )
        b_emb = model_with_emb.branches["company"]
        self.assertEqual(b_emb.embed_dim, 4)
        self.assertIsNotNone(b_emb.embed_norm)
        s_emb = torch.zeros(2, 8 + 4 + ITEM_DIM, dtype=torch.float32)
        s_emb[:, :3] = sample[:, :3]
        s_emb[:, 3:7] = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-2.0, 0.0, 2.0, 4.0]])
        s_emb[:, 7:12] = sample[:, 3:8]
        s_emb[:, 12:] = sample[:, 8:]
        n_emb = b_emb._normalize_inputs(s_emb)
        self.assertTrue(torch.equal(n_emb[:, :3], s_emb[:, :3]))
        self.assertTrue(torch.allclose(n_emb[0, 7:12], torch.tensor([1.0, 1.0, 0.0, 0.8, 1.0])))
        self.assertTrue(torch.equal(n_emb[:, 12:], s_emb[:, 12:]))

        # Zero-init and zero-mask NaN invariance still hold bitwise.
        model_no_emb.eval()
        with torch.inference_mode():
            base_out = model_no_emb.stock_mixer(x)
            news_active = sample[0:1].expand(12, 8 + ITEM_DIM).clone()
            self.assertTrue(torch.equal(model_no_emb(x, price, company_news=news_active, company_mask=torch.ones(12, 1)), base_out))
            nan_news = torch.full((12, 8 + ITEM_DIM), float("nan"))
            self.assertTrue(torch.equal(model_no_emb(x, price, company_news=nan_news, company_mask=torch.zeros(12, 1)), base_out))

        with self.assertRaises(ValueError):
            StockMixerWithNews(copy.deepcopy(base_model), news_dim=8, hidden_dim=8, item_dim=ITEM_DIM)
        with self.assertRaises(ValueError):
            StockMixerWithNews(copy.deepcopy(base_model), news_dim=8 + ITEM_DIM, hidden_dim=8, item_dim=-1)

        # 2) build_panel(..., use_item_features=True) computes exact decay-weighted 8-K item shares & keeps non-8-K rows zero.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            axis, schedule = make_axis(root)
            a1 = article("a1", publication="2020-03-05T18:00:00Z")
            a2 = article("a2", publication="2020-03-06T18:00:00Z")
            a3 = article("a3", publication="2020-03-06T18:00:00Z")
            encode_articles([a1, a2, a3], FakeBackend(), root / "features", root / "cache")
            # Attach items to the encoded feature table records (mirroring edgar_8k_company.load_encoded enrichment)
            # and re-hash manifest so load_features accepts them.
            feat_manifest = json.loads((root / "features/manifest.json").read_text(encoding="utf-8"))
            table_path = root / "features" / feat_manifest["record_table"]
            rows = [json.loads(line) for line in table_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            for r in rows:
                if r["source_id"] == "a1":
                    r["items"] = ["2.02", "9.01"]
                elif r["source_id"] == "a2":
                    r["items"] = ["5.07", "1.02"]  # 1.02 maps to item_other
                # a3 intentionally has no items (non-8-K article)
            table_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            from news_fusion.io import file_manifest as _fm, write_json as _wj
            feat_manifest["files"] = _fm(root / "features")
            _wj(root / "features/manifest.json", feat_manifest)

            links = [
                company("a1", stock_uid="TEST:A"),
                company("a2", stock_uid="TEST:A"),
                company("a3", stock_uid="TEST:B"),
            ]
            manifest = build_panel(
                axis, schedule, root / "features", links, [], root / "panel_items",
                projection="pca", lookback_sessions=5, tau=3.0, decision_lookback=2,
                components=0, use_item_features=True,
            )
            self.assertEqual(manifest["feature_dim"], 8 + ITEM_DIM)
            self.assertTrue(manifest["use_item_features"])
            self.assertEqual(manifest["item_dim"], ITEM_DIM)
            self.assertEqual(manifest["item_codes"], list(ITEM_CODES))
            self.assertEqual(manifest["feature_names"][8:], list(ITEM_FEATURE_NAMES))

            panel = NewsPanel(root / "panel_items")
            try:
                # Day 0 (2020-03-05): only a1 (age=0) for TEST:A -> item_2_02=1, item_9_01=1, rest 0.
                row_d0 = np.array(panel.features["company"][0, 0], copy=True)
                self.assertEqual(row_d0.shape, (8 + ITEM_DIM,))
                idx_202 = ITEM_CODES.index("2.02")
                idx_507 = ITEM_CODES.index("5.07")
                idx_901 = ITEM_CODES.index("9.01")
                expected_d0 = np.zeros(ITEM_DIM, dtype=np.float32)
                expected_d0[idx_202] = 1.0
                expected_d0[idx_901] = 1.0
                np.testing.assert_allclose(row_d0[8:], expected_d0, atol=1e-6)

                # Day 1 (2020-03-06): TEST:A has a1 (age=1) + a2 (age=0) -> decay weights exp(-1/3) vs 1.0.
                row_d1 = np.array(panel.features["company"][0, 1], copy=True)
                w1 = float(np.exp(-1.0 / 3.0))
                w2 = 1.0
                w1, w2 = w1 / (w1 + w2), w2 / (w1 + w2)
                expected_d1 = np.zeros(ITEM_DIM, dtype=np.float32)
                expected_d1[idx_202] = w1
                expected_d1[idx_901] = w1
                expected_d1[idx_507] = w2
                expected_d1[-1] = w2  # item_other from 1.02
                np.testing.assert_allclose(row_d1[8:], expected_d1, atol=1e-6)

                # Day 1 (2020-03-06): TEST:B has a3 (non-8-K, no items) -> active mask=1, all item dims == 0.
                self.assertEqual(int(panel.masks["company"][1, 1]), 1)
                row_s1 = np.array(panel.features["company"][1, 1], copy=True)
                np.testing.assert_allclose(row_s1[8:], np.zeros(ITEM_DIM, dtype=np.float32), atol=1e-6)

                # 3) Config validation & validate_panel_settings for use_item_features=True vs False.
                raw_llm = read_yaml(ROOT / "configs/llm.yaml")
                raw_llm["panel"]["use_item_features"] = True
                raw_llm["fusion"]["news_dim"] = "auto"
                cfg_on_path = root / "llm_items.yaml"
                cfg_on_path.write_text(yaml.safe_dump(raw_llm, sort_keys=False), encoding="utf-8")
                llm_on = load_llm_config(cfg_on_path)
                self.assertEqual(llm_on["fusion"]["news_dim"], 8 + ITEM_DIM)
                enc = panel.manifest["article_encoder"]
                llm_on["panel"].update(mode="retrospective", decision_lookback=2, lookback_sessions=5,
                                       decay_tau_sessions=3.0, simulated_latency_seconds=0,
                                       relation_time_basis="decision_and_event")
                llm_on["finbert"].update(model_id=enc.get("model_id"), max_length=enc.get("max_length"), pooling=enc.get("embedding_method"))
                llm_on["market_channel"] = None
                llm_on["edgar_8k_sic"] = None
                llm_on["edgar_8k_company"] = None
                llm_on["fusion"]["enabled_channels"] = ["company"]
                validate_panel_settings(panel, llm_on, axis)

                # Mismatched use_item_features=False rejects the item-enabled panel.
                llm_off = copy.deepcopy(llm_on)
                llm_off["panel"]["use_item_features"] = False
                llm_off["fusion"]["news_dim"] = 8
                with self.assertRaisesRegex(ValueError, "item feature policy"):
                    validate_panel_settings(panel, llm_off, axis)

                # compile_config & make_model wire item_dim cleanly.
                base_raw = read_yaml(ROOT / "configs/stockmixer.yaml")
                compiled = copy.deepcopy(compile_config(ROOT, ROOT / "configs/stockmixer.yaml",
                    dict(base_raw, llm={"enabled": False, "config": "llm.yaml"}), "NASDAQ"))
                compiled["workflow"]["mode"] = "fusion"
                compiled["workflow"]["baseline_checkpoint"] = "outputs/baseline/checkpoints/best_model.pt"
                compiled["news"]["panel"] = "outputs/panel"
                compiled["fusion"].update({
                    "news_dim": 8 + ITEM_DIM,
                    "item_dim": ITEM_DIM,
                    "hidden_dim": 8,
                    "company_interaction": "backbone_state",
                })
                validate_config(compiled)

                class _Axis:
                    stock_uids = [f"s{i}" for i in range(12)]
                    source = {"market_num": 4}

                class _Data:
                    axis = _Axis()

                built = make_model(_Data(), compiled, torch.device("cpu"), fusion=True)
                self.assertEqual(built.item_dim, ITEM_DIM)
                self.assertEqual(built.branches["company"].embed_dim, 0)
                self.assertIsNone(built.branches["company"].embed_norm)
            finally:
                panel.features.clear()
                panel.masks.clear()
                del panel
                gc.collect()

    def test_company_backbone_state_orth_removes_base_return_shrinkage_and_preserves_mean(self):
        x, price = self._inputs(stocks=16)
        base_model = self._backbone(stocks=16)
        raw_model = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state", gate_bias_init=0.0,
        )
        orth_model = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state_orth", gate_bias_init=0.0,
        )
        self.assertEqual(set(raw_model.state_dict().keys()), set(orth_model.state_dict().keys()))
        self.assertTrue(orth_model.branches["company"].orthogonalize_base_return)
        self.assertFalse(orth_model.branches["market"].orthogonalize_base_return)

        torch.manual_seed(31)
        news = torch.rand(16, 8)
        mask = torch.zeros(16, 1)
        mask[:10] = 1.0
        orth_model.eval()
        with torch.inference_mode():
            base_out = orth_model.stock_mixer(x)
            # Zero-init starts bitwise equal to E0.
            self.assertTrue(torch.equal(orth_model(x, price, company_news=news, company_mask=mask), base_out))
            # Zero-news with NaN stays bitwise equal to E0.
            nan_news = torch.full((16, 8), float("nan"))
            self.assertTrue(torch.equal(orth_model(x, price, company_news=nan_news, company_mask=torch.zeros(16, 1)), base_out))

        # Copy identical nonzero weights into raw_model and orth_model.
        raw_model.load_state_dict(orth_model.state_dict())
        with torch.no_grad():
            for m in (raw_model, orth_model):
                b = m.branches["company"]
                b.head.bias.fill_(-0.002)
                b.head.weight.fill_(0.05)
                torch.manual_seed(37)
                b.interaction.weight.copy_(torch.randn_like(b.interaction.weight) * 0.5)

        orth_model.train()
        pred, details = orth_model(x, price, company_news=news, company_mask=mask, return_details=True)
        _, raw_details = raw_model(x, price, company_news=news, company_mask=mask, return_details=True)
        act = mask[:, 0].bool()
        d_orth = details["deltas"]["company"][act, 0]
        d_raw = raw_details["deltas"]["company"][act, 0]
        b_act = details["baseline_return"][act, 0]

        # Exact zero cross-sectional covariance with base_return on active stocks.
        cov = float(((d_orth - d_orth.mean()) * (b_act - b_act.mean())).mean().item())
        self.assertLess(abs(cov), 1e-7)
        # Event-mean calibration is preserved identically.
        self.assertAlmostEqual(float(d_orth.mean().item()), float(d_raw.mean().item()), places=6)
        # Inactive stocks stay strictly zero.
        self.assertTrue(torch.equal(details["deltas"]["company"][~act], torch.zeros(6, 1)))
        # Autograd flows cleanly without in-place errors.
        loss = (pred ** 2).mean()
        loss.backward()
        self.assertIsNotNone(orth_model.branches["company"].interaction.weight.grad)
        self.assertTrue(torch.isfinite(orth_model.branches["company"].interaction.weight.grad).all())

        # backbone_state_cap caps negative slope at -0.15 while leaving non-shrinking outputs untouched.
        cap_model = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state_cap", gate_bias_init=0.0,
        )
        self.assertAlmostEqual(cap_model.branches["company"].max_shrink_slope, 0.15, places=6)
        cap_model.load_state_dict(raw_model.state_dict())
        cap_model.eval()
        with torch.inference_mode():
            _, cap_details = cap_model(x, price, company_news=news, company_mask=mask, return_details=True)
        d_cap = cap_details["deltas"]["company"][act, 0]
        b_c = b_act - b_act.mean()
        slope_cap = float(((d_cap - d_cap.mean()) * b_c).sum().item() / (b_c * b_c).sum().item())
        self.assertGreaterEqual(slope_cap, -0.15 - 1e-5)
        self.assertAlmostEqual(float(d_cap.mean().item()), float(d_raw.mean().item()), places=6)

    def test_grouped_items_and_pead_context_shapes_and_invariance(self):
        from news_fusion.fusion import GROUPED_ITEM_DIM, PEAD_CONTEXT_DIM
        from news_fusion.validation import ITEM_DIM

        x, price = self._inputs(stocks=12)
        base_model = self._backbone(stocks=12)
        model = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8 + ITEM_DIM, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state", gate_bias_init=0.0,
            item_dim=ITEM_DIM, group_item_features=True, use_pead_context=True,
        )
        branch = model.branches["company"]
        self.assertEqual(branch.adapter_in_dim, 8 + GROUPED_ITEM_DIM + PEAD_CONTEXT_DIM)
        self.assertEqual(branch.adapter[0].in_features, 17)
        # Market branch does not get company-only PEAD context or item grouping.
        self.assertEqual(model.branches["market"].adapter[0].in_features, 8 + ITEM_DIM)

        # Verify 11 -> 5 exact economic item grouping (2.02, major_corp, disclosure, governance, exhibit).
        sample = torch.zeros(2, 8 + ITEM_DIM, dtype=torch.float32)
        sample[0, :3] = torch.tensor([0.6, 0.2, 0.2])
        sample[0, 8 + 0] = 1.0   # 2.02 -> grp 0
        sample[0, 8 + 2] = 0.8   # 1.01 -> grp 1
        sample[0, 8 + 5] = 0.6   # 2.03 -> grp 1 (clamped to 1.0)
        sample[0, 8 + 9] = 1.0   # 9.01 -> grp 4
        sample[1, 8 + 3] = 0.4   # 7.01 -> grp 2
        sample[1, 8 + 4] = 0.3   # 8.01 -> grp 2 (sum 0.7)
        sample[1, 8 + 7] = 0.5   # 5.07 -> grp 3
        normed = branch._normalize_inputs(sample)
        self.assertEqual(normed.shape, (2, 8 + GROUPED_ITEM_DIM))
        self.assertTrue(torch.allclose(normed[0, 8:], torch.tensor([1.0, 1.0, 0.0, 0.0, 1.0])))
        self.assertTrue(torch.allclose(normed[1, 8:], torch.tensor([0.0, 0.0, 0.7, 0.5, 0.0])))

        # Zero-init & zero-news NaN invariance hold bitwise.
        model.eval()
        with torch.inference_mode():
            base_out = model.stock_mixer(x)
            news = sample[0:1].expand(12, 8 + ITEM_DIM).clone()
            self.assertTrue(torch.equal(model(x, price, company_news=news, company_mask=torch.ones(12, 1)), base_out))
            nan_news = torch.full((12, 8 + ITEM_DIM), float("nan"))
            self.assertTrue(torch.equal(model(x, price, company_news=nan_news, company_mask=torch.zeros(12, 1)), base_out))

        with self.assertRaises(ValueError):
            StockMixerWithNews(copy.deepcopy(base_model), news_dim=8, hidden_dim=8, item_dim=0, group_item_features=True)

    def test_stage2_residual_boosting_freeze_channels_and_industry_interaction(self):
        x, price = self._inputs(stocks=12)
        base_model = self._backbone(stocks=12)
        stage1 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state", gate_bias_init=0.0,
        )
        with torch.no_grad():
            stage1.branches["company"].head.bias.fill_(-0.001)
            stage1.branches["company"].head.weight.fill_(0.05)
            stage1.branches["company"].interaction.weight.fill_(0.05)

        stage2 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company", "industry"),
            company_interaction="backbone_state", industry_interaction="backbone_state_orth",
            gate_bias_init=0.0, freeze_channels=("company",),
        )
        stage2.branches["company"].load_state_dict(stage1.branches["company"].state_dict(), strict=True)
        # Calling train() must keep stock_mixer AND frozen company branch in eval() with requires_grad=False.
        stage2.train()
        self.assertFalse(stage2.stock_mixer.training)
        self.assertFalse(stage2.branches["company"].training)
        self.assertTrue(stage2.branches["industry"].training)
        self.assertFalse(any(p.requires_grad for p in stage2.branches["company"].parameters()))
        self.assertTrue(any(p.requires_grad for p in stage2.branches["industry"].parameters()))
        self.assertTrue(stage2.branches["industry"].orthogonalize_base_return)

        c_news = torch.rand(12, 8)
        c_mask = torch.ones(12, 1)
        i_news = torch.rand(12, 8)
        i_mask = torch.ones(12, 1)
        stage1.eval()
        stage2.eval()
        with torch.inference_mode():
            s1_out = stage1(x, price, company_news=c_news, company_mask=c_mask)
            # Zero-initialized industry branch starts bitwise equal to Stage-1 c_state even with active industry_mask!
            s2_init = stage2(x, price, company_news=c_news, company_mask=c_mask, industry_news=i_news, industry_mask=i_mask)
            self.assertTrue(torch.equal(s1_out, s2_init))

        # Verify backward updates ONLY industry branch, leaving frozen company weights bitwise untouched.
        before_c = {k: v.clone() for k, v in stage2.branches["company"].state_dict().items()}
        stage2.train()
        pred = stage2(x, price, company_news=c_news, company_mask=c_mask, industry_news=i_news, industry_mask=i_mask)
        opt = torch.optim.Adam([p for p in stage2.parameters() if p.requires_grad], lr=1e-2)
        opt.zero_grad()
        ((pred - price) ** 2).mean().backward()
        opt.step()
        for k, v in stage2.branches["company"].state_dict().items():
            self.assertTrue(torch.equal(v, before_c[k]))
        self.assertGreater(float(stage2.branches["industry"].head.weight.abs().sum().item()), 0.0)

        # industry_demean removes cross-sectional mean shift across active industry stocks while keeping head trainable.
        dm_model = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.0,
            freeze_backbone=True, enabled_channels=("industry",),
            industry_interaction="none", gate_bias_init=0.0, industry_demean=True,
        )
        self.assertTrue(dm_model.branches["industry"].demean_active)
        self.assertTrue(dm_model.branches["industry"].head.weight.requires_grad)
        with torch.no_grad():
            dm_model.branches["industry"].head.bias.fill_(-0.005)
            dm_model.branches["industry"].head.weight.fill_(0.2)
        i_mask_sub = torch.zeros(12, 1)
        i_mask_sub[:8] = 1.0
        torch.manual_seed(71)
        i_news_diff = torch.rand(12, 8)
        dm_model.eval()
        with torch.inference_mode():
            _, dm_det = dm_model(x, price, industry_news=i_news_diff, industry_mask=i_mask_sub, return_details=True)
        d_ind = dm_det["deltas"]["industry"][:8, 0]
        self.assertLess(abs(float(d_ind.mean().item())), 1e-6)
        self.assertGreater(float(d_ind.std().item()), 1e-4)
        self.assertTrue(torch.equal(dm_det["deltas"]["industry"][8:], torch.zeros(4, 1)))

    def test_stage3_market_film_orth_zero_init_orthogonality_and_frozen_ci(self):
        from news_fusion.fusion import MarketFiLMBranch
        x, price = self._inputs(stocks=16)
        base_model = self._backbone(stocks=16)
        stage2 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company", "industry"),
            company_interaction="backbone_state", industry_interaction="backbone_state_orth",
            industry_demean=True, gate_bias_init=0.0, freeze_channels=("company",),
        )
        with torch.no_grad():
            stage2.branches["company"].head.bias.fill_(-0.001)
            stage2.branches["company"].head.weight.fill_(0.04)
            stage2.branches["company"].interaction.weight.fill_(0.05)
            stage2.branches["industry"].head.weight.fill_(0.03)
            stage2.branches["industry"].interaction.weight.fill_(0.04)

        stage3 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company", "industry", "market"),
            company_interaction="backbone_state", industry_interaction="backbone_state_orth",
            industry_demean=True, market_interaction="film_orth",
            gate_bias_init=0.0, freeze_channels=("company", "industry"),
        )
        self.assertIsInstance(stage3.branches["market"], MarketFiLMBranch)
        self.assertTrue(stage3.market_demean)
        stage3.branches["company"].load_state_dict(stage2.branches["company"].state_dict(), strict=True)
        stage3.branches["industry"].load_state_dict(stage2.branches["industry"].state_dict(), strict=True)

        stage3.train()
        self.assertFalse(stage3.stock_mixer.training)
        self.assertFalse(stage3.branches["company"].training)
        self.assertFalse(stage3.branches["industry"].training)
        self.assertTrue(stage3.branches["market"].training)
        self.assertFalse(any(p.requires_grad for p in stage3.branches["company"].parameters()))
        self.assertFalse(any(p.requires_grad for p in stage3.branches["industry"].parameters()))
        self.assertTrue(any(p.requires_grad for p in stage3.branches["market"].parameters()))

        torch.manual_seed(91)
        c_news, c_mask = torch.rand(16, 8), torch.ones(16, 1)
        i_news, i_mask = torch.rand(16, 8), torch.ones(16, 1)
        m_news = torch.tensor([[0.6, 0.25, 0.15, 1.1, 1.0, 0.0, 0.0, 0.0]])
        m_mask = torch.ones(1, 1)

        stage2.eval(); stage3.eval()
        with torch.inference_mode():
            s2_out = stage2(x, price, company_news=c_news, company_mask=c_mask, industry_news=i_news, industry_mask=i_mask)
            # Zero-init starts bitwise equal to Stage-2 even with active macro news!
            s3_init = stage3(x, price, company_news=c_news, company_mask=c_mask,
                             industry_news=i_news, industry_mask=i_mask, market_news=m_news, market_mask=m_mask)
            self.assertTrue(torch.equal(s2_out, s3_init))
            # Zero-mask with NaN macro news stays bitwise equal to Stage-2!
            nan_m = torch.full((1, 8), float("nan"))
            s3_inact = stage3(x, price, company_news=c_news, company_mask=c_mask,
                              industry_news=i_news, industry_mask=i_mask, market_news=nan_m, market_mask=torch.zeros(1, 1))
            self.assertTrue(torch.equal(s2_out, s3_inact))

        # Verify Step-0 gradient flows into BOTH interaction and channel_gain while leaving frozen C/I untouched.
        before_c = {k: v.clone() for k, v in stage3.branches["company"].state_dict().items()}
        before_i = {k: v.clone() for k, v in stage3.branches["industry"].state_dict().items()}
        stage3.train()
        pred = stage3(x, price, company_news=c_news, company_mask=c_mask,
                      industry_news=i_news, industry_mask=i_mask, market_news=m_news, market_mask=m_mask)
        opt = torch.optim.Adam([p for p in stage3.parameters() if p.requires_grad], lr=1e-2)
        opt.zero_grad()
        ((pred - (price * 1.01)) ** 2).mean().backward()
        self.assertGreater(float(stage3.branches["market"].interaction.weight.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(stage3.branches["market"].channel_gain.weight.grad.abs().sum().item()), 0.0)
        opt.step()
        for k, v in stage3.branches["company"].state_dict().items():
            self.assertTrue(torch.equal(v, before_c[k]))
        for k, v in stage3.branches["industry"].state_dict().items():
            self.assertTrue(torch.equal(v, before_i[k]))

        # After nonzero step: exact zero mean and exact orthogonality to frozen Stage-2 return!
        stage3.eval()
        with torch.inference_mode():
            _, det = stage3(x, price, company_news=c_news, company_mask=c_mask,
                            industry_news=i_news, industry_mask=i_mask,
                            market_news=m_news, market_mask=m_mask, return_details=True)
        dm = det["deltas"]["market"][:, 0]
        ref_s2 = (det["baseline_return"] + det["deltas"]["company"] + det["deltas"]["industry"])[:, 0]
        self.assertLess(abs(float(dm.mean().item())), 1e-6)
        cov = float(((dm - dm.mean()) * (ref_s2 - ref_s2.mean())).mean().item())
        self.assertLess(abs(cov), 1e-7)
        self.assertGreater(float(dm.std().item()), 1e-6)

    def test_price_blind_pure_news_industry_branch(self):
        x, price = self._inputs(stocks=16)
        base_model = self._backbone(stocks=16)
        stage1 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company",),
            company_interaction="backbone_state", gate_bias_init=0.0, gate_use_base_return=True,
        )
        pure_s2 = StockMixerWithNews(
            copy.deepcopy(base_model), news_dim=8, hidden_dim=8, dropout=0.1,
            freeze_backbone=True, enabled_channels=("company", "industry"),
            company_interaction="backbone_state", industry_interaction="none",
            industry_demean=True, gate_bias_init=0.0, gate_use_base_return=True,
            industry_gate_use_base_return=False, freeze_channels=("company",),
        )
        # Company branch stays 100% compatible with frozen Stage-1 c_state (gate in_features=9).
        pure_s2.branches["company"].load_state_dict(stage1.branches["company"].state_dict(), strict=True)
        self.assertEqual(pure_s2.branches["company"].gate.in_features, 9)
        self.assertEqual(pure_s2.branches["industry"].gate.in_features, 8)
        self.assertIsNone(pure_s2.branches["industry"].stock_state_dim)
        # Exactly 90 trainable parameters in industry branch: adapter(8*8+8=72) + gate(8+1=9) + head(8+1=9) = 90.
        trainable_ind = sum(p.numel() for p in pure_s2.branches["industry"].parameters() if p.requires_grad)
        self.assertEqual(trainable_ind, 90)
        self.assertEqual(sum(p.numel() for p in pure_s2.branches["company"].parameters() if p.requires_grad), 0)

        # Put large nonzero weights into industry branch and verify 100% price-blindness & CONST_IND == 0!
        with torch.no_grad():
            pure_s2.branches["industry"].head.weight.fill_(0.2)
            pure_s2.branches["industry"].head.bias.fill_(-0.01)
            pure_s2.branches["industry"].gate.weight.fill_(0.3)
        torch.manual_seed(101)
        c_news, c_mask = torch.rand(16, 8), torch.ones(16, 1)
        i_news = torch.rand(16, 8)
        i_mask = torch.zeros(16, 1)
        i_mask[:12] = 1.0
        pure_s2.eval()
        with torch.inference_mode():
            _, d1 = pure_s2(x, price, company_news=c_news, company_mask=c_mask,
                            industry_news=i_news, industry_mask=i_mask, return_details=True)
            # Perturb stock_x drastically: industry delta MUST remain bitwise identical!
            _, d2 = pure_s2(x * 1.7 + 0.1, price, company_news=c_news, company_mask=c_mask,
                            industry_news=i_news, industry_mask=i_mask, return_details=True)
            self.assertTrue(torch.equal(d1["deltas"]["industry"], d2["deltas"]["industry"]))
            # Active mean == 0 and inactive == 0.
            self.assertLess(abs(float(d1["deltas"]["industry"][:12, 0].mean().item())), 1e-6)
            self.assertGreater(float(d1["deltas"]["industry"][:12, 0].std().item()), 1e-4)
            self.assertTrue(torch.equal(d1["deltas"]["industry"][12:], torch.zeros(4, 1)))
            # CONST_IND (identical industry_news across active stocks) MUST produce EXACT ZERO delta!
            const_i = i_news[:12].mean(dim=0, keepdim=True).expand(16, 8).clone()
            _, d_const = pure_s2(x, price, company_news=c_news, company_mask=c_mask,
                                 industry_news=const_i, industry_mask=i_mask, return_details=True)
            self.assertLess(float(d_const["deltas"]["industry"].abs().max().item()), 1e-7)


if __name__ == "__main__":
    unittest.main()
