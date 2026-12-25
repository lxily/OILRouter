import unittest
from types import SimpleNamespace

import numpy as np

from oilrouter.benchmark import clean, index_records, split, training_arrays
from oilrouter.training.backbone import partition


def record(index, prompt, model, **fields):
    return SimpleNamespace(
        dataset_id="task",
        split="test",
        record_index=index,
        prompt=prompt,
        model_name=model,
        **fields,
    )


class BenchmarkTests(unittest.TestCase):
    def test_overlapping_source_key_is_quarantined(self):
        # Only the retained training record has a score and price.
        kept = record(0, "fit", "a", score=1.0, cost=0.01)
        excluded = record(1, "variant", "a")
        held = record(1, "question", "b")
        models = ["a", "b"]
        keys, records, allowed = index_records([kept, excluded, held], models)
        fit, test, collisions = split(keys, [kept, excluded], [held])
        np.testing.assert_array_equal(fit, [0])
        np.testing.assert_array_equal(test, [2])
        self.assertEqual(collisions, [("task", "test", 1)])
        y, cost = training_arrays([keys[i] for i in fit], records, models)
        self.assertEqual((y[0, 0], cost[0, 0]), (1.0, 0.01))
        self.assertTrue(np.isnan(y[0, 1]))
        np.testing.assert_array_equal(np.isfinite(y), allowed[fit])
        np.testing.assert_array_equal(np.isfinite(cost), allowed[fit])

    def test_disjoint_candidate_sets_retain_both_variants(self):
        held = [record(4, "x", "a"), record(4, "y", "b")]
        keys, _, allowed = index_records(held, ["a", "b"])
        _, test, excluded = split(keys, [], held)
        self.assertEqual(len(test), 2)
        self.assertEqual(excluded, [])
        np.testing.assert_array_equal(allowed, np.eye(2, dtype=bool))

    def test_duplicate_model_at_source_key_rejected(self):
        with self.assertRaises(ValueError):
            index_records([record(1, "x", "a"), record(1, "y", "a")], ["a"])

    def test_only_assistant_text_survives(self):
        conversation = [
            {"role": "user", "content": "private"},
            {"role": "tool", "content": "result"},
            {"role": "assistant", "tool": "lookup", "content": "args"},
            {"role": "assistant", "content": "submitted", "score": 1},
            {"role": "assistant", "content": "done"},
        ]
        self.assertEqual(clean(conversation), "submitted" + chr(10) + "done")
        self.assertEqual(clean({"score": 1, "cost": 5}), "")

    def test_folds_are_stratified_and_deterministic(self):
        labels = np.repeat(np.arange(4), 12)
        a = partition(labels, 3, 42)
        np.testing.assert_array_equal(a, partition(labels, 3, 42))
        for label in np.unique(labels):
            np.testing.assert_array_equal(np.bincount(a[labels == label]), [4, 4, 4])
