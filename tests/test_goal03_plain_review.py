import unittest
from acaa_goal03.plain_review import summarize


class PlainReviewTest(unittest.TestCase):
    def row(self, arm):
        return {"case": "C1:candidate_000:0", "family": "C1", "variant": 0,
                "image_sha256": "a" * 64, "arm": arm, "status": "completed",
                "final_text": "Move the black bowl closer to the plate onto the plate."}

    def test_matched_review(self):
        result = summarize([self.row("P")], [self.row("G")])
        self.assertEqual(result["plain_vs_interactive"]["C1/P"]["ties"], 1)

    def test_missing_or_duplicate_pairs_rejected(self):
        with self.assertRaises(ValueError):
            summarize([self.row("P")], [])
        with self.assertRaises(ValueError):
            summarize([self.row("P"), self.row("P")], [self.row("G")])
