import unittest

import numpy as np

from oilrouter.pareto import compromise, frontier
from oilrouter.policy import inverse


class FrontierTests(unittest.TestCase):
    def test_filter_ties_and_dominated(self):
        np.testing.assert_array_equal(
            frontier([1, 3, 2, 3, 4, 4, 3], [1, 2, 2, 3, 5, 5, 2]), [0, 1, 4]
        )
        for q, c in [([], []), ([1], [float("nan")]), ([1], [-1]), ([1, 2], [1])]:
            with self.assertRaises(ValueError):
                frontier(q, c)

    def test_weight_is_monotone_and_selects_actual_points(self):
        q = [10.0, 15.0, 14.0, 17.0, 19.0, 23.0]
        c = [0.0, 0.5, 6.0, 2.0, 5.0, 12.0]
        choices = [compromise(q, c, w) for w in np.linspace(0, 1, 101)]
        self.assertEqual((choices[0], choices[-1]), (5, 0))
        self.assertTrue(set(choices) <= set(frontier(q, c)))
        self.assertTrue(np.all(np.diff(np.array(c)[choices]) <= 0))
        self.assertEqual(compromise([1, 1], [1, 1], 0.5), 0)

    def test_invalid_preference(self):
        for w in (-1, 2, float("nan")):
            with self.assertRaises(ValueError):
                compromise([1.0, 2.0], [1.0, 2.0], w)

    def test_matched_frontier_uses_the_control_scale(self):
        q, c = [6, 7, 8], [10, 20, 40]
        self.assertEqual(compromise(q, c, 0.5), 1)
        self.assertEqual(compromise(q, c, 0.5, reference=([0, 10], [0, 100])), 0)
        self.assertEqual(compromise(q, c, 0.5, reference=([0], [0])), 1)

    def test_reservation_prices_match_empirical_gain(self):
        sample = np.array([-0.5, -0.25, 0.1, 0.1, 0.35])
        cost = np.array([0.0, 0.02, 0.12, 0.5, 1.5])
        threshold = inverse(cost, sample)
        expected = np.maximum(sample - threshold[:, None], 0.0).mean(1)
        np.testing.assert_allclose(expected, cost, atol=1.0e-12)
        self.assertTrue(np.all(np.diff(threshold) <= 0))

    def test_invalid_reservation(self):
        for sample in ([], [0.2, 0.1], [np.nan]):
            with self.assertRaises(ValueError):
                inverse([0.01], sample)
