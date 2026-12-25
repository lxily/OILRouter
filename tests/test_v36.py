from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from granopt_v26.learner import Features
from granopt_v35 import agree
from granopt_v35.reply import Context, observe, pairwise
from granopt_v36.config import Catalog, Profile
from granopt_v36.policy import alternatives, compromise, frontier, schedule, validate_path
from granopt_v36.router import replay, resolve, similarity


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
                ("grid", "per_octave", True), ("grid", "typo", 2),
                ("preferences", "bad", float("nan")), ("preferences", "adaptive", .1),
                ("adaptive", "shift_octaves", -1), ("adaptive", "anchor", "absent@1"),
                ("profiles", "bad", {"calls": 14, "caution": 0}),
                ("profiles", "bad", {"calls": 1, "agreement": 1, "caution": 0})]:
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


class FrontierTests(unittest.TestCase):
    def test_filter_ties_and_dominated(self):
        np.testing.assert_array_equal(frontier([1, 3, 2, 3, 4, 4, 3], [1, 2, 2, 3, 5, 5, 2]), [0, 1, 4])
        for q, c in [([], []), ([1], [float("nan")]), ([1], [-1]), ([1, 2], [1])]:
            with self.assertRaises(ValueError):
                frontier(q, c)

    def test_weight_is_monotone_and_selects_actual_points(self):
        q = [10., 15., 14., 17., 19., 23.]
        c = [0., .5, 6., 2., 5., 12.]
        choices = [compromise(q, c, w) for w in np.linspace(0, 1, 101)]
        self.assertEqual((choices[0], choices[-1]), (5, 0))
        self.assertTrue(set(choices) <= set(frontier(q, c)))
        self.assertTrue(np.all(np.diff(np.array(c)[choices]) <= 0))
        self.assertEqual(compromise([1, 1], [1, 1], .5), 0)


class ExecutionTests(unittest.TestCase):
    def test_semantic_product_independent_of_batch_shape(self):
        rng = np.random.default_rng(2026)
        def make(n):
            x = rng.normal(size=(n, 384)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            return Features(x, sparse.csr_matrix((n, 7), dtype=np.float32),
                            rng.normal(size=(n, 3)), np.zeros((n, 1)))
        query, support = make(39), make(137)
        group = similarity(query, support)
        for i in (0, 13, 38):
            np.testing.assert_array_equal(similarity(query.take([i]), support), group[[i]])

    @staticmethod
    def fixture():
        cfg = Catalog.parse(dict(grid=dict(log2_min=-4, log2_max=1, per_octave=2),
            profiles=dict(direct=dict(calls=1, caution=1), light=dict(calls=3, caution=2),
                          panel=dict(calls=4, caution=0, agreement=1),
                          deep=dict(calls=8, caution=1, agreement=.5)),
            adaptive=dict(anchor="panel", shift_octaves=.5, uncertainty=1),
            preferences={"balanced": .4}, default="balanced"))
        n, m = 11, 5
        rng = np.random.default_rng(135)
        q = rng.uniform(.2, .7, (n, m))
        c = rng.uniform(.03, .4, (n, m))
        valid = rng.random((n, m)) > .2
        valid[:, 1] = True
        valid[0] = np.arange(m) == 1
        g = np.zeros(n, int)
        samples = [[[-.5, -.3, 0., .2, .6] for _ in range(m)]]
        obs = rng.uniform(-.3, .3, (n, m))
        prompt = "Pick one answer."
        raw = ["Answer: " + x for x in "ABACA"]
        rel = pairwise([observe(Context.make(prompt), a) for a in raw])
        head = dict(offset=np.full((m, m), .08), weights=np.array([.35, .05, 0., 0., 0.]))
        links = agree.evidence([head], g, np.broadcast_to(rel, (n, *rel.shape)))
        plans = [schedule(cfg, p, q, q - .08, c, valid, g, samples) for p in cfg.profiles.values()]
        return cfg, valid, obs, c, links, raw, head, plans, prompt

    def test_training_and_online_equivalence_and_charges(self):
        cfg, valid, obs, fees, links, raw, head, plans, prompt = self.fixture()
        profiles = list(cfg.profiles.values())
        expected = [validate_path(p, plan, obs, links, fees) for p, plan in zip(profiles, plans)]
        actions = list(cfg.points.values())[:len(profiles) * (len(cfg.rates) - 1)]
        actions.append((0, len(cfg.rates) - 1))
        for i, allowed in enumerate(valid):
            rows = [p.row(i) for p in plans]
            def run(seq, log):
                def fetch(j):
                    self.assertTrue(allowed[j])
                    log.append(j)
                    return raw[j]
                with patch("granopt_v36.router.confidence.observe", side_effect=lambda h, j, a: obs[i, j]):
                    return list(replay(profiles, rows, None, head, prompt, allowed, fetch, seq))
            together = run(actions, [])
            for key, (answer, calls) in zip(actions, together, strict=True):
                p, k = key
                log = []
                self.assertEqual(run([key], log), [(answer, calls)])
                self.assertTrue(tuple(log) == calls or (not log and len(calls) == 1))
                self.assertIn(answer, calls)
                self.assertLessEqual(len(calls), profiles[p].calls)
                self.assertEqual(len(calls), len(set(calls)))
                self.assertEqual(answer, expected[p][0][k, i])
                self.assertAlmostEqual(sum(fees[i, j] for j in calls), expected[p][1][k, i])
                if not i:
                    self.assertEqual(calls, (1,))

    def test_unpaid_suffix_is_invisible(self):
        p = Profile(3, 0)
        row = (np.array([.9, .4, .2]), np.array([[0, 2, 1]]), np.array([[.9, .55, .3]]))
        log = []
        def fetch(j):
            log.append(j)
            self.assertEqual(j, 0)
            return "Answer: A"
        with patch("granopt_v36.router.confidence.observe", return_value=0.):
            result = next(replay([p], [row], None, None, "A", [True] * 3, fetch, [(0, 0)]))
        self.assertEqual((result, log), ((0, (0,)), [0]))


if __name__ == "__main__":
    unittest.main()
