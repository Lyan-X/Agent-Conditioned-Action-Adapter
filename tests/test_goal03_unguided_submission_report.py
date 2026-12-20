"""Offline checks for the locked S2 submission comparison."""
import unittest

from acaa_goal03.unguided_submission_report import summarize, text_label, percentile


class UnguidedSubmissionReportTests(unittest.TestCase):
    def test_labels_are_explicit(self):
        self.assertEqual(text_label("", "reference", {}), "no_output")
        self.assertEqual(text_label("Move the black bowl onto the plate.", "reference", {}), "ambiguous")
        with self.assertRaises(ValueError):
            text_label("unreviewed text", "reference", {})

    def test_percentiles(self):
        self.assertEqual(percentile([0, 10], .5), 5)

    def test_frozen_comparison(self):
        result = summarize()
        g = result["groups"]
        self.assertEqual(g["guided/all"]["n"], 48)
        self.assertEqual(g["unguided/all"]["n"], 48)
        self.assertEqual(g["guided/all"]["text:strict_complete"], 15)
        self.assertEqual(g["unguided/all"]["text:strict_complete"], 2)
        self.assertEqual(g["unguided/all"]["valid_lookup"], 0)
        self.assertEqual(sum(result["transitions_guided_to_unguided"]["clean_trace"].values()), 48)
        self.assertEqual(len(result["uncertainty"]["strict_text"]["block_difference_pp"]), 4)


if __name__ == "__main__":
    unittest.main()
