import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from oilrouter.config import Catalog
from oilrouter.router import resolve
from oilrouter.training.selection import alternatives


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Catalog.load()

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

    def test_preference_and_adaptive_resolution(self):
        cfg = self.cfg
        choices = [[[0, i] for i in range(len(cfg.rates))]]
        policy = dict(choices=choices, presets={"easy": "adaptive@0"})
        table = resolve(cfg, policy, 0)
        self.assertEqual(table["easy"], (0, 0))
        self.assertEqual(table["minimum"], (0, len(cfg.rates) - 1))
