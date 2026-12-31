"""Checks for seed-local fitting without the optional profile catalogue."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from oilrouter.config import Catalog, Search
from oilrouter.manifest import learned_state
from oilrouter.router import resolve
from oilrouter.training import learning
from oilrouter.training.selection import select


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.spec = dict(default="auto", learned=dict(trials=7, points=0))
        self.cfg = Catalog.parse(self.spec)
        self.rows = [
            dict(accuracy=80, usd=10, gap=2, risk=0.6, spread=0.9),
            dict(accuracy=76, usd=6, gap=0.8, risk=0.6, spread=0.9),
            dict(accuracy=74, usd=5, gap=0.1, risk=0.5, spread=0.6),
            dict(accuracy=72, usd=4, gap=-0.1, risk=0.3, spread=0.4),
            dict(accuracy=70, usd=2, gap=-0.2, risk=0.4, spread=0.5),
        ]
        self.policy = dict(
            learned=dict(
                profile=vars(Search(2, 1)),
                rates=[0, 0.2, 0.4, 0.6, 0.8],
                calibration=self.rows,
                selected={"auto": 1, "robust": 0},
            ),
            presets={},
        )
        y = np.array([[0.0, 1.0], [1.0, 0.0], [np.nan, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        self.data = SimpleNamespace(
            y=y, ref=0, available=np.isfinite(y), task=np.array(list("aaabbb"))
        )

    def test_disabled_catalogue_and_curve_are_not_required(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "config.yaml"
            path.write_text(
                "default: auto\nlearned: {trials: 7, points: 0}\ninclude_frontier: false\n"
            )
            cfg = Catalog.load(path)
        self.assertFalse(cfg.points)
        self.assertEqual(cfg.names, ["auto", "robust"])
        with (
            patch.object(learning, "fit", return_value=self.policy["learned"]) as fit,
            patch("oilrouter.training.selection.select_frontier", side_effect=AssertionError),
        ):
            p = select(cfg, self.data, {}, {})
            fit.assert_called_once_with(self.data, {}, {}, self.spec["learned"])
        self.assertEqual(resolve(cfg, p, 0), {"auto": (1, 1), "robust": (1, 0)})

    def test_export_count_does_not_shift_selected_prices(self):
        for count in [0, 1, 2, 4]:
            cfg = Catalog.parse(dict(default="auto", learned=dict(trials=7, points=count)))
            prices, actions = cfg.learned_actions(self.policy["learned"])
            self.assertEqual(len(actions), 2 + count)
            for name, rate in (("auto", 0.2), ("robust", 0.0)):
                self.assertEqual(prices[actions[name][1]], rate)
            self.assertEqual(len(prices), len(set(prices)))

    def test_bad_learning_options_rejected(self):
        for key, value in [
            ("points", True),
            ("points", -1),
            ("trials", 0),
            ("trials", 0.5),
            ("rate", 0.3),
        ]:
            spec = deepcopy(self.spec)
            spec["learned"][key] = value
            with self.assertRaises(ValueError):
                Catalog.parse(spec)

    def test_scale_tracks_bills_and_observed_reliability(self):
        d = SimpleNamespace(
            y=np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]]), available=np.ones((2, 3), bool)
        )
        prior = np.array([[0.6, 0.3, 0.6], [0.3, 0.6, 0.6]])
        inputs = dict(
            valid=d.available, neutral=prior, observed=(d.y - prior) / 1.5, cost=np.ones((2, 3))
        )
        strength, low, high = learning.calibrate(d, inputs)
        self.assertAlmostEqual(strength, 1.5)
        inputs["cost"] *= 10
        np.testing.assert_allclose(learning.calibrate(d, inputs), [strength, low / 10, high / 10])

    def test_paired_bootstrap_counts_missing_rows_once_and_preserves_tasks(self):
        d = self.data
        w = learning.resample(d, 42)
        np.testing.assert_array_equal(w, learning.resample(d, 42))
        np.testing.assert_allclose(w[:, 2], 0)
        for group in "ab":
            np.testing.assert_allclose(w[:, d.task == group].sum(1), 50)
        chosen = np.zeros((2, len(d.y)), int)
        chosen[:, 2] = 1
        chosen[1] = 1
        gaps, risk = learning.paired(d, chosen, w)
        np.testing.assert_allclose(gaps[0], 0)
        self.assertEqual(risk[0], 0)
        self.assertAlmostEqual(gaps[1, 0], 0)
        chosen[0, 2] = 0
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            learning.paired(d, chosen, w)

    def test_pair_dispersion_matches_all_distinct_pairs(self):
        x = np.array([[1.0, 4.0, -2.0, 6.0], [1.0, 1.0, 1.0, 1.0]])
        i, j = np.triu_indices(x.shape[1], k=1)
        np.testing.assert_allclose(learning.dispersion(x), np.abs(x[:, i] - x[:, j]).mean(1))

    def test_crossing_uses_dollars_and_rejects_dominated_points(self):
        gaps = np.array([[2.0, -1.0, 1.0], [-1.0, -2.0, 0.0], [-2.0, -1.0, 3.0]])
        result = learning.crossing(gaps, np.array([5.0, 2.0, 4.0]))
        np.testing.assert_allclose(result, [3.0, np.inf, 2.0])

    def test_rule_averages_only_finite_leading_profiles(self):
        p = list(learning.trials(13, 1.1, 7))
        self.assertEqual(p, list(learning.trials(13, 1.1, 7)))
        scores = np.array([np.inf, 1, 6, 2, 8, 5, 4])
        fitted, elite = learning.average(p, scores[:, None])
        self.assertEqual(elite, [1, 3, 6])
        self.assertAlmostEqual(fitted.opening, np.mean([p[i].opening for i in elite]))
        self.assertEqual(fitted.confidence, 1.1)
        with self.assertRaisesRegex(ValueError, "No trial"):
            learning.average(p, np.full((7, 3), np.inf))

    def test_choose_replayed_prices_and_detect_stale_selection(self):
        self.assertEqual(learning.select_prices(self.rows), self.policy["learned"]["selected"])
        self.assertEqual(
            learned_state(self.cfg, self.policy, 2)["rates"], {"auto": 0.2, "robust": 0}
        )
        self.policy["learned"]["selected"]["robust"] = 1
        with self.assertRaisesRegex(ValueError, "Invalid learned"):
            learned_state(self.cfg, self.policy, 2)
        with self.assertRaisesRegex(ValueError, "No feasible"):
            learning.select_prices(self.rows[2:])
