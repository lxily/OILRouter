"""Contracts for counterfactual training, matching and sequential evidence."""

import unittest
from unittest.mock import patch

import numpy as np

from oilrouter.config import Search
from oilrouter.model.feedback import Feedback
from oilrouter.model.matching import Matcher, opportunities
from oilrouter.paid import PaidAnswers
from oilrouter.search import Batch, Evidence, search
from oilrouter.training.matching import opportunity_fit


class MatchingTests(unittest.TestCase):
    def setUp(self):
        q = np.array([[0.8, 0.7, 0.6]])
        self.batch = Batch(q, q, np.array([[0.1, 0.1, 0.1]]), np.ones_like(q, bool), np.array([0]))
        self.bank = Evidence(
            np.array([[-0.4, 0.1, 0.12]]), np.zeros((1, 3, 5)), np.zeros((1, 3, 3))
        )
        self.samples = [[[0.0], [0.0], [0.0]]]
        self.match = Matcher(
            np.array([0.0, 1.0]),
            np.zeros((2, 1, 3, 4, 2)),
            np.zeros((1, 3, 3, 3)),
            np.zeros((1, 3, 3, 3)),
            np.ones((1, 3)),
        )
        self.head = Feedback(
            q,
            q,
            q,
            np.zeros((1, 3, 2)),
            np.ones((1, 3, 2)),
            np.zeros((1, 3, 2, 3)),
            (),
            matcher=self.match,
        )

    def plan(self, profile, rate=0.0, **kw):
        return search(self.batch, self.bank, profile, [rate], self.samples, self.head, **kw)

    def test_own_rival_excluded_for_each_candidate(self):
        q = self.batch.neutral
        rival, gap, _, x = opportunities(np.array([[0.6, -np.inf, 0.7]]), q, q, 0.2)
        np.testing.assert_array_equal(rival, [[2, 2, 0]])
        np.testing.assert_allclose(gap[0, [0, 2]], [-0.1, 0.1])
        self.assertTrue(np.isfinite(x).all())

    def test_opportunity_fit_shrinks_unsupported_models(self):
        rows = np.zeros((1, 200, 3, 7))
        rows[:, :, 1, 0] = 1.0
        rows[:, :, 1, 4:] = [0.1, -0.2, 1.0]
        fitted = opportunity_fit(rows)
        self.assertTrue(0 < fitted[0, 1, 0, 0] < 0.1)
        self.assertTrue(-0.2 < fitted[0, 1, 0, 1] < 0)
        self.assertFalse(fitted[:, [0, 2]].any())

    def test_first_action_reflects_model_value_and_path_cost(self):
        # Equal initial bills. Only the learned cost of follow-up calls differs.
        self.match.paths[:, :, 0, 0, 1] = 0.18
        self.match.paths[:, :, 1, 0, 1] = -0.18
        profile = Search(2, 0, match=1.0)
        self.assertEqual(self.plan(profile, 0.0).path[0, 0, 0], 0)
        self.assertEqual(self.plan(profile, 1.0).path[0, 0, 0], 1)
        self.assertEqual(self.plan(Search(2, 0), 1.0).path[0, 0, 0], 0)

    def test_forced_start_still_pays_for_every_call(self):
        plan = self.plan(Search(3, 0), start=np.array([[2]]))
        self.assertEqual(plan.result(0, 0), (2, (2, 0)))
        self.assertAlmostEqual(plan.bills(self.batch.cost)[0, 0], 0.2)
        for start in [np.array([[3]]), np.array([[-1]]), np.array([[0.1]]), np.array([1])]:
            with self.assertRaises(ValueError):
                self.plan(Search(2, 0), start=start)
        self.batch.valid[0, 2] = False
        with self.assertRaises(ValueError):
            self.plan(Search(2, 0), start=np.array([[2]]))

    def test_reply_changes_challenger_without_reading_unpaid_text(self):
        self.match.value[0, 0, 1, 2] = -0.4
        self.match.value[0, 0, 0, 1] = 0.04
        calls = []

        def fetch(i, j):
            calls.append(j)
            return "A response"

        batch = self.batch
        vote = dict(weights=np.zeros(5), offset=np.zeros((3, 3)))
        bank = PaidAnswers(["prompt"], fetch, batch.group, [None], [vote], batch.valid)
        with patch("oilrouter.paid.correction", side_effect=[-0.4, 0.12]):
            plan = search(batch, bank, Search(2, 0, rescue=1), [0.0], self.samples, self.head)
        self.assertEqual(calls, [0, 2])
        self.assertEqual(plan.result(0, 0), (2, (0, 2)))
        self.assertTrue(np.isnan(bank.observed[0, 1]))

    def test_conditional_price_can_change_the_next_model(self):
        self.match.ratio[0] = [1.0, 2.5, 0.5]
        self.assertEqual(self.plan(Search(2, 0), 1.0).result(0, 0)[1], (0, 1))
        self.assertEqual(self.plan(Search(2, 0, reprice=1.0), 1.0).result(0, 0)[1], (0, 2))

    def test_single_available_model_remains_eligible_once(self):
        self.batch.valid[0] = [False, True, False]
        self.match.value[:] = 1
        p = self.plan(Search(3, 0, match=1, rescue=1, reprice=1))
        self.assertEqual(p.result(0, 0), (1, (1,)))

    def test_rejected_matching_parameters(self):
        for name in ["match", "rescue", "reprice", "relative", "hold"]:
            for value in [True, -0.1, float("nan"), 1.1]:
                with self.assertRaises(ValueError):
                    Search(3, 0, **{name: value})
        for value in [-1, True, 2.1, np.nan]:
            with self.assertRaises(ValueError):
                Search(3, 0, confidence=value)

    def test_hold_is_signed_and_only_affects_stopping(self):
        self.bank.observed[0] = [-0.08, -0.02, 0.0]
        self.assertEqual(self.plan(Search(2, 0)).result(0, 0), (0, (0,)))
        # The incumbent is less reliable, so buy the challenger. It still loses.
        paid = self.plan(Search(2, 0, hold=0.5))
        self.assertEqual(paid.result(0, 0), (0, (0, 1)))
        self.assertAlmostEqual(paid.bills(self.batch.cost)[0, 0], 0.2)
        self.assertEqual(self.plan(Search(2, 0, confidence=2)).result(0, 0), (1, (0, 1)))

    def test_relative_stop_uses_predicted_cost_without_refunds(self):
        self.bank.observed[0, 0] = -0.19
        self.assertEqual(self.plan(Search(2, 0), 1).result(0, 0)[1], (0,))
        policy = Search(2, 0, relative=0.2)
        paid = self.plan(policy, 1)
        self.assertEqual(paid.result(0, 0)[1], (0, 1))
        self.assertAlmostEqual(paid.bills(np.array([[4, 6, 2]]))[0, 0], 10)
        self.assertEqual(self.plan(policy).result(0, 0), self.plan(Search(2, 0)).result(0, 0))

    def test_refinement_keeps_base_prices_once(self):
        spec = dict(calls=4, caution=1, prices=dict(log2_min=-2, log2_max=1, per_octave=10))
        band = dict(log2_min=-2, log2_max=-1, per_octave=80)
        grid = Search.parse(spec | dict(refine=band)).grid(())
        self.assertEqual(len(grid), 102)
        self.assertTrue(set(Search.parse(spec).grid(())) <= set(grid))
        self.assertTrue(np.all(np.diff(grid) > 0))
        with self.assertRaises(ValueError):
            Search.parse(spec | dict(refine=band | dict(per_octave=999)))

    def test_prices_keep_bounds_and_reject_inconsistent_stride(self):
        spec = dict(calls=4, caution=1, prices=dict(log2_min=-1, log2_max=1, per_octave=2))
        np.testing.assert_allclose(Search.parse(spec).grid(()), [0, 0.5, 2**-0.5, 1, 2**0.5, 2])
        for bad in [dict(stride=2), dict(prices={}), dict(prices={"extra": 1})]:
            with self.assertRaises(ValueError):
                Search.parse(spec | bad)
