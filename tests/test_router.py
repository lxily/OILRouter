import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from oilrouter.answers import Context, observe, pairwise
from oilrouter.config import Catalog, Profile
from oilrouter.model import agreement
from oilrouter.model.experts import Features
from oilrouter.policy import schedule, validate_path
from oilrouter.router import Router, replay, similarity


class ExecutionTests(unittest.TestCase):
    def test_semantic_product_independent_of_batch_shape(self):
        rng = np.random.default_rng(2026)

        def make(n):
            x = rng.normal(size=(n, 384)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            return Features(
                x,
                sparse.csr_matrix((n, 7), dtype=np.float32),
                rng.normal(size=(n, 3)),
                np.zeros((n, 1)),
            )

        query, support = make(39), make(137)
        group = similarity(query, support)
        for i in (0, 13, 38):
            np.testing.assert_array_equal(similarity(query.take([i]), support), group[[i]])

    @staticmethod
    def fixture():
        cfg = Catalog.parse(
            dict(
                grid=dict(log2_min=-4, log2_max=1, per_octave=2),
                profiles=dict(
                    direct=dict(calls=1, caution=1),
                    light=dict(calls=3, caution=2),
                    panel=dict(calls=4, caution=0, agreement=1),
                    deep=dict(calls=8, caution=1, agreement=0.5),
                ),
                adaptive=dict(anchor="panel", shift_octaves=0.5, uncertainty=1),
                preferences={"balanced": 0.4},
                default="balanced",
            )
        )
        n, m = 11, 5
        rng = np.random.default_rng(135)
        q = rng.uniform(0.2, 0.7, (n, m))
        c = rng.uniform(0.03, 0.4, (n, m))
        valid = rng.random((n, m)) > 0.2
        valid[:, 1] = True
        valid[0] = np.arange(m) == 1
        g = np.zeros(n, int)
        samples = [[[-0.5, -0.3, 0.0, 0.2, 0.6] for _ in range(m)]]
        obs = rng.uniform(-0.3, 0.3, (n, m))
        prompt = "Pick one answer."
        raw = ["Answer: " + x for x in "ABACA"]
        rel = pairwise([observe(Context.make(prompt), a) for a in raw])
        head = dict(offset=np.full((m, m), 0.08), weights=np.array([0.35, 0.05, 0.0, 0.0, 0.0]))
        links = agreement.evidence([head], g, np.broadcast_to(rel, (n, *rel.shape)))
        plans = [schedule(cfg, p, q, q - 0.08, c, valid, g, samples) for p in cfg.profiles.values()]
        return cfg, valid, obs, c, links, raw, head, plans, prompt

    def test_one_price_matches_full_sweep(self):
        cfg, valid, _, cost, _, _, _, plans, _ = self.fixture()
        neutral = plans[2].prior
        args = (
            neutral,
            neutral - 0.08,
            cost,
            valid,
            np.zeros(len(valid), int),
            [[[-0.5, -0.3, 0.0, 0.2, 0.6] for _ in range(cost.shape[1])]],
        )
        for p, full in zip(cfg.profiles.values(), plans, strict=True):
            for j, price in enumerate(cfg.rates):
                point = schedule(cfg, p, *args, price_index=j)
                self.assertEqual(len(point.order), 1)
                if price is None:
                    np.testing.assert_array_equal(point.order[0, :, 0], full.order[j, :, 0])
                    self.assertEqual(point.order.shape[2], 1)
                else:
                    np.testing.assert_array_equal(point.order[0], full.order[j])
                    np.testing.assert_array_equal(point.limit[0], full.limit[j])

    def test_training_and_online_equivalence_and_charges(self):
        cfg, valid, obs, fees, links, raw, head, plans, prompt = self.fixture()
        profiles = list(cfg.profiles.values())
        expected = [validate_path(p, plan, obs, links, fees) for p, plan in zip(profiles, plans)]
        actions = list(cfg.points.values())[: len(profiles) * (len(cfg.rates) - 1)]
        actions.append((0, len(cfg.rates) - 1))
        for i, allowed in enumerate(valid):
            rows = [p.row(i) for p in plans]

            def run(seq, log):
                def fetch(j):
                    self.assertTrue(allowed[j])
                    log.append(j)
                    return raw[j]

                with patch(
                    "oilrouter.router.confidence.observe", side_effect=lambda h, j, a: obs[i, j]
                ):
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
        row = (np.array([0.9, 0.4, 0.2]), np.array([[0, 2, 1]]), np.array([[0.9, 0.55, 0.3]]))
        log = []

        def fetch(j):
            log.append(j)
            self.assertEqual(j, 0)
            return "Answer: A"

        with patch("oilrouter.router.confidence.observe", return_value=0.0):
            result = next(replay([p], [row], None, None, "A", [True] * 3, fetch, [(0, 0)]))
        self.assertEqual((result, log), ((0, (0,)), [0]))

    def test_invalid_settings_fail_before_call(self):
        router = Router.__new__(Router)
        router.models = ["one", "two"]
        router.names = ["balanced"]
        router.default = "balanced"
        for pool, name in [([], None), (["wrong"], None), (None, "missing")]:
            with self.assertRaises(ValueError):
                router.route("prompt", self.fail, candidates=pool, setting=name)
