"""Validate the archived view evidence without loading a model."""
import unittest
from acaa_goal03.verify_paired_view import verify


class AlignedS2PreparationTests(unittest.TestCase):
    def test_view_evidence_covers_every_pair(self):
        rows, result = verify()
        self.assertEqual(len(rows), 24)
        self.assertEqual(result["counts"]["official_primary_equals_horizontal_flip_of_saved"], 24)
        self.assertEqual(result["counts"]["paired_dual_view_and_proprio_equal"], 12)


if __name__ == "__main__":
    unittest.main()
