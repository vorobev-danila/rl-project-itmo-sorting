import json
import unittest

from p3_agreement import ROOT, analyze, analyze_panel


class P3AgreementTest(unittest.TestCase):
    def test_published_results_reproduce_from_p3_files(self):
        result = analyze(ROOT / "audit")
        path = ROOT / "results/p3_human_agreement.json"
        self.assertEqual(result, json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(result["object_count"], 20)
        self.assertEqual(result["primary"]["majority"], {"n": 20, "tie_ids": []})

    def test_tied_object_counts_for_human_agreement_but_not_majority(self):
        annotators = ("A1", "A2", "A3", "A4")
        labels = {("unanimous", person): "CORRECT" for person in annotators}
        labels.update({("tie", person): "CORRECT" for person in annotators[:2]})
        labels.update({("tie", person): "INCORRECT" for person in annotators[2:]})
        predictions = {
            "sorting": {"unanimous": "CORRECT", "tie": "INCORRECT"},
            "numeric_only": {"unanimous": "INCORRECT", "tie": "CORRECT"},
        }

        panel = analyze_panel(["unanimous", "tie"], labels, predictions, annotators)
        pairwise = panel["human_agreement"]["pairwise_agreement"]
        self.assertEqual((pairwise["matches"], pairwise["n"]), (8, 12))
        self.assertAlmostEqual(panel["human_agreement"]["krippendorff_alpha"]["estimate"], 2 / 9)
        self.assertEqual(panel["majority"], {"n": 1, "tie_ids": ["tie"]})
        comparisons = panel["versus_majority"]
        self.assertEqual((comparisons["sorting"]["matches"], comparisons["sorting"]["n"]), (1, 1))
        self.assertEqual(comparisons["numeric_only"]["mismatched_ids"], ["unanimous"])
        self.assertEqual(comparisons["numeric_only"]["n"], 1)
