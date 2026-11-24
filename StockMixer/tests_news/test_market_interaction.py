import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from news_fusion.fusion import StockMixerWithNews
from news_fusion.news_subset import news_subset_metrics, flat_rows
from news_fusion.protocol import PROJECT, configuration, validate_config
from tests_news.test_fusion import baseline
from tests_news.test_two_configs import public_config
from tests_news.test_workflow import temporary_project

N = 12


def ranks(values):
    return torch.argsort(torch.argsort(values[:, 0]))


class MarketInteractionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.base = baseline.StockMixer(N, 16, 5, 4, 3)
        self.x = torch.rand(N, 16, 5)
        self.price = torch.rand(N, 1) + .5
        self.market = dict(market_news=torch.randn(1, 40), market_mask=torch.ones(1, 1))

    def wrapper(self, interaction):
        return StockMixerWithNews(copy.deepcopy(self.base), enabled_channels=("market",), market_interaction=interaction)

    def activate(self, model):
        branch = model.branches["market"]
        with torch.no_grad():
            branch.head.weight.fill_(.05); branch.head.bias.fill_(.05)
            if branch.stock_state_dim is not None:
                branch.interaction.weight.normal_(0, 1.0)
        return branch

    def test_zero_initialized_interaction_matches_backbone(self):
        # Reference is the wrapped frozen backbone, as in experiment.train's zero-news invariant.
        model = self.wrapper("backbone_state")
        self.assertTrue(torch.equal(model(self.x, self.price, **self.market), model.stock_mixer(self.x)))

    def test_inactive_market_news_is_exactly_zero_after_training_weights(self):
        model = self.wrapper("backbone_state")
        self.activate(model)
        features = dict(market_news=torch.full((1, 40), float("nan")), market_mask=torch.zeros(1, 1))
        expected = model.stock_mixer(self.x)
        self.assertTrue(torch.equal(model(self.x, self.price, **features), expected))
        self.assertTrue(torch.equal(model(self.x, self.price), expected))

    def test_broadcast_without_interaction_keeps_ranking_but_backbone_state_can_change_it(self):
        base_rank = ranks((self.base(self.x) - self.price) / self.price)
        legacy = self.wrapper("none")
        self.activate(legacy)
        legacy_return = (legacy(self.x, self.price, **self.market) - self.price) / self.price
        self.assertTrue(torch.equal(ranks(legacy_return), base_rank))
        conditioned = self.wrapper("backbone_state")
        branch = self.activate(conditioned)
        with torch.no_grad():
            branch.interaction.weight.mul_(50)
        final, info = conditioned(self.x, self.price, **self.market, return_details=True)
        self.assertGreater(info["deltas"]["market"].std().item(), 0)
        self.assertFalse(torch.equal(ranks((final - self.price) / self.price), base_rank))

    def test_interaction_receives_gradient_at_init_and_backbone_stays_frozen(self):
        model = self.wrapper("backbone_state")
        model.train()
        self.assertFalse(model.stock_mixer.training)
        before = copy.deepcopy(model.stock_mixer.state_dict())
        prediction = model(self.x, self.price, **self.market)
        loss, *_ = baseline.get_loss(prediction, torch.randn(N, 1) * .01, self.price, torch.ones(N, 1), N, .1)
        loss.backward()
        self.assertGreater(model.branches["market"].interaction.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.stock_mixer.parameters()))
        self.assertTrue(all(torch.equal(v, model.stock_mixer.state_dict()[k]) for k, v in before.items()))

    def test_state_dict_roundtrip_and_legacy_keys_unchanged(self):
        legacy_keys = set(self.wrapper("none").state_dict())
        self.assertFalse(any("interaction" in k or "stock_proj" in k for k in legacy_keys))
        self.assertEqual(legacy_keys, set(StockMixerWithNews(copy.deepcopy(self.base), enabled_channels=("market",)).state_dict()))
        model = self.wrapper("backbone_state")
        self.activate(model)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fusion.pt"
            torch.save(model.state_dict(), path)
            restored = self.wrapper("backbone_state")
            restored.load_state_dict(torch.load(path, weights_only=True))
            self.assertTrue(torch.equal(restored(self.x, self.price, **self.market), model(self.x, self.price, **self.market)))
            with self.assertRaises(RuntimeError):
                self.wrapper("none").load_state_dict(torch.load(path, weights_only=True))
        copied = copy.deepcopy(model)
        self.assertTrue(torch.equal(copied(self.x, self.price, **self.market), model(self.x, self.price, **self.market)))

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            StockMixerWithNews(copy.deepcopy(self.base), market_interaction="embedding")
        with self.assertRaises(ValueError):
            StockMixerWithNews(copy.deepcopy(self.base), freeze_backbone=False, market_interaction="backbone_state")

    def test_configuration_propagates_and_validates_market_interaction(self):
        for value, ok in (("backbone_state", True), ("none", True), (None, True), ("embedding", False)):
            with self.subTest(value=value), temporary_project() as tmp:
                path = Path(tmp) / "stockmixer.yaml"; c = public_config(); c["llm"]["enabled"] = True
                llm = yaml.safe_load((PROJECT / "configs/llm.yaml").read_text(encoding="utf-8-sig"))
                llm["baseline_checkpoint"] = "outputs/baseline/checkpoints/best_model.pt"; llm["panels"]["NYSE"] = "outputs/panel"
                llm["fusion"].pop("market_interaction", None)
                if value is not None:
                    llm["fusion"]["market_interaction"] = value
                (path.parent / "llm.yaml").write_text(yaml.safe_dump(llm), encoding="utf-8")
                path.write_text(yaml.safe_dump(c), encoding="utf-8")
                if not ok:
                    with self.assertRaises(ValueError):
                        configuration(path, project=PROJECT)
                    continue
                _, resolved = configuration(path, project=PROJECT)
                self.assertEqual(resolved["fusion"].get("market_interaction", "none"), value or "none")
                validate_config(resolved)
                broken = copy.deepcopy(resolved); broken["fusion"]["market_interaction"] = "embedding"
                with self.assertRaises(ValueError):
                    validate_config(broken)


class NewsSubsetTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(0)
        self.shape = (30, 20)
        self.truth = rng.normal(0, .02, self.shape)
        self.base = self.truth * .3 + rng.normal(0, .02, self.shape)
        self.valid = np.ones(self.shape, dtype=bool); self.valid[0, 0] = False
        self.market = np.zeros(self.shape, dtype=bool); self.market[:, [2, 5, 9, 14]] = True
        self.company = np.zeros(self.shape, dtype=bool); self.company[[1, 4], [3, 7]] = True

    def test_identical_predictions_have_zero_difference(self):
        report = news_subset_metrics(self.base, self.base, self.truth, self.valid, {"market": self.market, "company": self.company})
        market = report["channels"]["market"]
        self.assertEqual(market["active_cells"], 30 * 4)
        self.assertEqual(market["active_days"], 4)
        self.assertEqual(market["cell"]["mse_diff"], 0.0)
        self.assertEqual(market["cross_section_on_active_days"]["days_top10_changed"], 0)
        self.assertEqual(report["channels"]["company"]["active_cells"], 2)
        self.assertEqual(report["channels"]["any"]["active_days"], 6)
        self.assertEqual(report["evaluation"], "report_only_not_used_for_selection")

    def test_better_predictions_on_active_cells_are_detected(self):
        final = self.base.copy()
        final[self.market] = self.truth[self.market]
        report = news_subset_metrics(final, self.base, self.truth, self.valid, {"market": self.market})
        cell = report["channels"]["market"]["cell"]
        self.assertLess(cell["mse_diff"], 0)
        self.assertLess(cell["mse_diff_ci95"]["high"], 0)
        cross = report["channels"]["market"]["cross_section_on_active_days"]
        self.assertGreater(cross["RankIC_final"], cross["RankIC_base"])
        self.assertGreater(cross["days_top10_changed"], 0)
        rows = flat_rows("test", report)
        self.assertTrue(any(r[1] == "market" and r[2] == "mse" for r in rows))

    def test_empty_channel_and_invalid_cells_excluded(self):
        empty = np.zeros(self.shape, dtype=bool); empty[0, 0] = True  # only an invalid price/label cell
        report = news_subset_metrics(self.base, self.base, self.truth, self.valid, {"industry": empty})
        self.assertEqual(report["channels"]["industry"], {"active_cells": 0, "active_days": 0})
        self.assertEqual(flat_rows("test", report)[0][3], 0)

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            news_subset_metrics(self.base, self.base[:, :5], self.truth, self.valid, {})
        with self.assertRaises(ValueError):
            news_subset_metrics(self.base, self.base, self.truth, self.valid, {"market": self.market[:, :5]})


if __name__ == "__main__":
    unittest.main()
