import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import yaml

from oilrouter.config import FRONTIER, Catalog, UniqueLoader
from oilrouter.pareto import least_cost, select_preferences, training_choices
from oilrouter.router import resolve
from oilrouter.training.selection import alternatives, paired_gaps


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        # Exercise the comparison schema even when local runs only enable auto.
        spec = yaml.load(FRONTIER.read_text(encoding="utf-8"), Loader=UniqueLoader)
        self.cfg = Catalog.parse(dict(default="reserve", **spec))

    def test_grid_names_and_endpoints(self):
        cfg = self.cfg
        self.assertEqual(len(cfg.names), len(set(cfg.names)))
        self.assertEqual(cfg.rates[0], 0)
        self.assertIsNone(cfg.rates[-1])
        self.assertTrue(np.all(np.diff(cfg.rates[:-1]) > 0))
        self.assertIn(cfg.spec["default"], cfg.names)
        for _, prices in alternatives(cfg):
            self.assertEqual(prices[0], 0)
            self.assertEqual(prices[-1], len(prices) - 1)
            self.assertTrue(np.all((prices[1:-1] > 0) & (prices[1:-1] < len(prices) - 1)))

    def test_bad_keys_types_and_ranges(self):
        for section, key, value in [
            ("grid", "per_octave", True),
            ("grid", "typo", 2),
            ("preferences", "bad", float("nan")),
            ("parity", "bad", True),
            ("parity", "bad", -1),
            ("parity", "bad", float("inf")),
            ("parity", "paired", 0),
            ("parity", "minimum", 0),
            ("preferences", "adaptive", 0.1),
            ("adaptive", "shift_octaves", -1),
            ("adaptive", "anchor", "absent@1"),
            ("profiles", "bad", {"calls": 14, "caution": 0}),
            ("profiles", "bad", {"calls": 1, "agreement": 1, "caution": 0}),
        ]:
            spec = deepcopy(self.cfg.spec)
            spec[section][key] = value
            with self.assertRaises(ValueError):
                Catalog.parse(spec)

    def test_duplicate_key_rejected(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "test.yaml"
            p.write_text("grid: 1\ngrid: 2\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                Catalog.load(p)

    def test_training_preference_scope(self):
        cfg = self.cfg
        names = list(cfg.points)
        settings = {name: profile.matching for name, profile in cfg.search.items()}
        values = np.arange(len(names))
        selected = select_preferences(cfg, values, 1 + values, cfg.spec["preferences"])
        for key, expected in [("control", False), ("paired", True)]:
            family = names[selected[key]].split("@")[0]
            self.assertEqual(settings.get(family, False), expected)
        for item in [
            dict(weight=0.5),
            dict(weight=0.5, matching=1),
            dict(weight=True, matching=True),
        ]:
            spec = deepcopy(cfg.spec)
            spec["preferences"]["invalid"] = item
            with self.assertRaises(ValueError):
                Catalog.parse(spec)

    def test_preference_and_adaptive_resolution(self):
        cfg = self.cfg
        choices = [[[0, i] for i in range(len(cfg.rates))]]
        policy = dict(choices=choices, presets={"easy": "adaptive@0"})
        table = resolve(cfg, policy, 0)
        self.assertEqual(table["easy"], (0, 0))
        self.assertEqual(table["minimum"], (0, len(cfg.rates) - 1))

    def test_paired_task_means_and_uncertainty_use_common_rows(self):
        # Task a has two usable differences, -1 and +1. Task b has four +1s.
        y = np.array([[1, 0], [0, 1], [np.nan, 1], *[[0, 1]] * 4], float)
        d = SimpleNamespace(task=np.array(list("aaabbbb")), y=y, ref=0, available=np.isfinite(y))
        chosen = np.array([[1] * 7, [0, 0, 1, 0, 0, 0, 0]])
        gap, error = paired_gaps(d, chosen)
        np.testing.assert_allclose(gap, [50, 0])
        np.testing.assert_allclose(error, [50, 0])
        d.available[1, 0] = False
        with self.assertRaisesRegex(ValueError, "paired observations"):
            paired_gaps(d, chosen)

    def test_minimize_cost_at_train_parity(self):
        args = ([-1, 0, 0.6, 0.8, 1.4], [0, 0.3, 0.6, 0.4, 0.5], [1, 2, 3, 3, 5])
        self.assertEqual(least_cost(*args, 0), 1)
        self.assertEqual(least_cost(*args, 1), 3)
        self.assertEqual(least_cost(*args, 2), 3)
        self.assertEqual(least_cost(*args, 2.5), 4)
        with self.assertRaisesRegex(ValueError, "No setting"):
            least_cost(*args, 3)
        for error in [[float("nan")], [-1], [1, 2]]:
            with self.assertRaises(ValueError):
                least_cost([1], error, [1], 0)

    def test_parity_aliases_resolve_to_training_only_points(self):
        cfg = self.cfg
        rows = {k: dict(accuracy=71, usd=5, gap=3, se=1) for k in cfg.points}
        rows["minimum"] = dict(accuracy=68, usd=1, gap=0, se=1)
        result = training_choices(cfg, rows)
        self.assertEqual(result["parity"], "minimum")
        self.assertEqual(result["reserve"], next(iter(rows)))
        self.assertEqual([*cfg.points, *result, *cfg.learned_names], cfg.names)
        spec = deepcopy(cfg.spec)
        del spec["parity"]
        spec["default"] = "balanced"
        old = Catalog.parse(spec)
        standard = {k: dict(accuracy=v["accuracy"], usd=v["usd"]) for k, v in rows.items()}
        self.assertEqual(set(training_choices(old, standard)), set(spec["preferences"]))
