import json
import unittest
from unittest.mock import patch

from numeric_only_test import probe


class NumericOnlyProbeTest(unittest.TestCase):
    def test_scans_full_catalog(self):
        catalog = json.loads((probe.ROOT / "docs/preliminary_audit.json").read_bytes())
        plan = probe.build_plan(catalog["records"])
        self.assertEqual([task["seed"] for task in plan], list(range(100)))
        self.assertEqual(sum(task["permutations_checked"] for task in plan), 5544)
        self.assertEqual(sum(len(task["challenge_orders"]) for task in plan), 61)
        self.assertEqual(sum(bool(task["challenge_orders"]) for task in plan), 61)

    def test_keeps_both_orders_with_equal_raw_numbers_and_runs_one_control(self):
        task = probe.plan_task(0, ["5mg of glass", "2g of metal", "2mg of rubber"])
        self.assertEqual(task["challenge_orders"], [
            ["2g of metal", "2mg of rubber", "5mg of glass"],
            ["2mg of rubber", "2g of metal", "5mg of glass"],
        ])
        self.assertEqual(task["control_order"], ["2mg of rubber", "5mg of glass", "2g of metal"])
        no_challenge = probe.plan_task(1, ["1mm of glass", "2mm of metal", "3mm of rubber"])
        self.assertEqual(no_challenge["challenge_orders"], [])

        rejected = {"score": -1, "taskfailure": True, "tasksuccess": False, "step": 2, "action": "put"}
        accepted = {"score": 1, "taskfailure": False, "tasksuccess": True, "step": 6, "action": "put"}
        with patch.object(probe, "run_candidate", side_effect=[
            ("CORRECT", [accepted]), ("INCORRECT", [rejected]), ("INCORRECT", [rejected]),
        ]) as run:
            verdicts, _ = probe.execute_plan(object(), [task, no_challenge])

        self.assertEqual([call.args[1]["seed"] for call in run.call_args_list], [0, 0, 0])
        self.assertEqual([row["variant"] for row in verdicts], ["challenge", "challenge", "control"])
        self.assertEqual(probe.observed_metrics(verdicts)["false_accept_rate"], 0.5)
        self.assertEqual(probe.observed_metrics(verdicts)["false_reject_rate"], 1.0)
