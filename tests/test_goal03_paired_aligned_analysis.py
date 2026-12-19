import unittest

from acaa_goal03.paired_aligned_analysis import NEW_JUDGMENTS, matrix, review_items
from acaa_goal03.paired_context_report import label_key


class PairedAlignedAnalysisTests(unittest.TestCase):
    def test_incomplete_and_duplicate_matrices_are_rejected(self):
        row = dict(skill="pick", seed=1, family="C1", variant=0, arm="G")
        for rows in ([{}], [{}, row], [{}, row, row]):
            with self.assertRaisesRegex(ValueError, "matrix"):
                matrix(rows)

    def test_unreviewed_text_and_mismatched_reference_are_rejected(self):
        row = dict(skill="pick", variant=0, final_text="Example.", reference="Expected.")
        key = label_key(row)
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            review_items([row], {})
        previous = {key: dict(row, reference="Different.", label="P", reason="Example")}
        with self.assertRaisesRegex(ValueError, "reference"):
            review_items([row], previous)

    def test_new_judgments_are_explicit_failures(self):
        self.assertEqual(len(NEW_JUDGMENTS), 4)
        for (skill, variant, text), reason in NEW_JUDGMENTS.items():
            self.assertEqual(skill, "push")
            self.assertIn(variant, (0, 1))
            self.assertTrue(text and reason)


if __name__ == "__main__":
    unittest.main()
