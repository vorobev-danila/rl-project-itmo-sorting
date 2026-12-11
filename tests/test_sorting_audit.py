from itertools import permutations
import json
import unittest
from unittest.mock import patch

from sorting_audit import run_episode, summarize


class ExhaustiveSortingTest(unittest.TestCase):
    @patch("sorting_audit.run_candidate", return_value=("INCORRECT", [{"score": -1.0}]))
    def test_all_full_orders_are_recorded_after_early_rejection(self, run_candidate):
        items = ["2kg of metal", "20g of glass", "3mg of rubber"]
        episode, orders, traces = run_episode(None, 7, "start", items)

        self.assertEqual([tuple(json.loads(row["proposed_order"])) for row in orders], list(permutations(items)))
        self.assertEqual(len({row["id"] for row in orders}), 6)
        self.assertEqual(len(traces), 6)
        self.assertEqual(run_candidate.call_count, 6)
        self.assertEqual(episode["reference_order"], items[::-1])
        self.assertEqual(episode["outcomes"], {"TN": 5, "FN": 1})
        self.assertEqual(summarize([episode])["E_error"], 1)

    @patch("sorting_audit.run_candidate", return_value=("INCORRECT", [{"score": -1.0}]))
    def test_ties_and_incomparable_tasks_are_run_and_excluded_from_metrics(self, run_candidate):
        tied, tied_orders, _ = run_episode(None, 0, "start", ["1kg of metal", "1000g of glass", "1mg of rubber"])
        mixed, mixed_orders, _ = run_episode(None, 1, "start", ["1kg of metal", "1m of rope", "1 stone"])

        self.assertTrue(tied["has_ties"])
        self.assertEqual(sum(row["reference_verdict"] == "CORRECT" for row in tied_orders), 2)
        self.assertFalse(mixed["comparable"])
        self.assertIsNone(mixed["reference_order"])
        self.assertTrue(all(row["reference_verdict"] is None for row in mixed_orders))
        self.assertEqual(run_candidate.call_count, 12)
        metrics = summarize([tied, mixed])
        self.assertEqual(metrics["permutations_run"], 12)
        self.assertEqual(metrics["N"], 0)
        self.assertIsNone(metrics["disagreement_rate"])
