"""Protocol checks with controlled offers, reply scores and charges."""

import unittest
from unittest.mock import patch

import numpy as np
import yaml

from oilrouter.config import FRONTIER, Catalog, Search, UniqueLoader
from oilrouter.model.feedback import Continuation, Feedback
from oilrouter.paid import PaidAnswers
from oilrouter.policy import schedule, validate_path
from oilrouter.search import Batch, Evidence, search


def comparison_catalog():
    spec = yaml.load(FRONTIER.read_text(encoding="utf-8"), Loader=UniqueLoader)
    return Catalog.parse(dict(default="reserve", **spec))


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([[0.8, 0.7, 0.6]])
        self.batch = Batch(
            self.scores,
            self.scores,
            np.array([[0.3, 0.2, 0.05]]),
            np.ones((1, 3), bool),
            np.array([0]),
        )
        self.samples = [[[0.0], [0.0], [0.0]]]
        self.bank = Evidence(
            np.array([[-0.4, 0.1, 0.3]]),
            np.zeros((1, 3, 60)),
            np.zeros((1, 3, 3)),
            np.zeros((1, 3, 3, 5)),
        )
        self.head = Feedback(
            np.zeros((1, 3)),
            np.zeros((1, 3)),
            np.zeros((1, 3)),
            np.zeros((1, 3, 2)),
            np.ones((1, 3, 2)),
            np.zeros((1, 3, 2, 3)),
            (),
        )

    def plan(self, p, rate=0, bank=None):
        return search(self.batch, bank or self.bank, p, [rate], self.samples, self.head)

    def test_observation_changes_the_next_model(self):
        p = Search(2, 0, feedback=1)
        self.assertEqual(self.plan(p).result(0, 0), (1, (0, 1)))
        self.head.effect[0, 0, 0, 2] = -0.6
        path = self.plan(p)
        self.assertEqual(path.result(0, 0), (2, (0, 2)))
        self.assertAlmostEqual(path.bills(self.batch.cost)[0, 0], 0.35)
        self.bank.observed[0, 0] = 0.0
        self.assertEqual(self.plan(p).result(0, 0), (0, (0,)))

    def test_unavailable_models_are_never_called(self):
        self.batch.valid[:, :2] = False
        self.bank.observed[0, :2] = np.nan
        p = self.plan(Search(8, 0, 1, feedback=1, calibration=1))
        self.assertEqual(p.result(0, 0), (2, (2,)))

    def test_guard_cannot_see_a_future_reply(self):
        only_called = []

        def fetch(i, j):
            only_called.append((i, j))
            self.assertEqual(j, 0)
            return "Answer: A"

        self.head.trees = (Continuation(dict(intercept=-0.1, trees=[])),)
        bank = PaidAnswers(["Which?"], fetch, [0], [None], [None], self.batch.valid)
        with patch("oilrouter.paid.correction", return_value=-0.4):
            p = self.plan(Search(3, 0, 1, guard=0), bank=bank)
        self.assertEqual(p.result(0, 0), (0, (0,)))
        self.assertEqual(only_called, [(0, 0)])
        self.assertTrue(np.isnan(bank.observed[0, 1:]).all())

    def test_opening_only_changes_first_price(self):
        self.assertEqual(self.plan(Search(3, 0), 1.0).result(0, 0), (2, (2,)))
        self.assertEqual(self.plan(Search(3, 0, opening=0.5), 1.0).result(0, 0), (2, (0, 2)))

    def test_calibration_preserves_a_positive_price(self):
        self.head.intercept[0] = [0.6, 0.6, -1.0]
        p = self.plan(Search(3, 0, calibration=1), 0.25)
        self.assertEqual(p.result(0, 0), (2, (2,)))
        self.assertTrue((self.head.prices(self.batch.group, self.batch.cost, 1) > 0).all())

    def test_reranking_keeps_the_original_bill(self):
        # Select the first answer by giving it a bonus based on position alone.
        tree = [[10, 0, 0], [0.5, 0, 0], [1, 0, 0], [2, 0, 0], [0.0, 0.8, 0.0]]
        self.head.ranker = Continuation(dict(intercept=0.0, trees=[tree]))
        plain = self.plan(Search(2, 0, 1))
        reranked = self.plan(Search(2, 0, 1, rerank=True))
        self.assertEqual(plain.result(0, 0), (1, (0, 1)))
        self.assertEqual(reranked.result(0, 0), (0, (0, 1)))
        np.testing.assert_array_equal(plain.bills(self.batch.cost), reranked.bills(self.batch.cost))

    def test_search_matches_reference_without_updates(self):
        cfg = comparison_catalog()
        p = Search(3, 0, 1)
        d = self.batch
        bank = self.bank
        static = schedule(cfg, p, d.neutral, d.cautious, d.cost, d.valid, d.group, self.samples)
        expected, paid = validate_path(p, static, bank.observed, bank.links, d.cost)
        outcome = search(d, bank, p, cfg.rates[:-1], self.samples)
        np.testing.assert_array_equal(outcome.winner, expected[:-1])
        np.testing.assert_allclose(outcome.bills(d.cost), paid[:-1])

    def test_search_grid_and_invalid_parameters(self):
        cfg = comparison_catalog()
        for p in cfg.search.values():
            grid = p.grid(cfg.rates)
            self.assertEqual(grid[0], 0.0)
            self.assertEqual(grid[-1], 2**p.prices.log2_max if p.prices else cfg.rates[-2])
            self.assertTrue((np.diff(grid) > 0).all())
        for option in [
            dict(calls=1),
            dict(guard=True),
            dict(stride=0),
            dict(feedback=-1),
            dict(opening=0),
            dict(calibration=1.1),
            dict(rerank=True),
        ]:
            with self.assertRaises(ValueError):
                Search(**({"calls": 3, "caution": 1} | option))

    def test_bad_numeric_tree_does_not_compile(self):
        with self.assertRaises(ValueError):
            Continuation(dict(intercept=0, trees=[[[1], [0], [1], [1], [0]]]))
