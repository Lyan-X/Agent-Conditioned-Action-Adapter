"""Check the archived processor audit without loading the model."""
import unittest
from acaa_goal03.verify_paired_processor import verify


class PairedProcessorEvidenceTests(unittest.TestCase):
    def test_evidence_and_summary_agree(self):
        result = verify()
        self.assertEqual(result["inputs"], 432)
        self.assertEqual(result["f_t_token_equal_pairs"], 72)
        self.assertEqual(result["distinct_image_paths"], 24)
        for counts in result["groups"].values():
            self.assertEqual(counts["processed"], 72)
            self.assertEqual(counts["truncated"], 0)


if __name__ == "__main__":
    unittest.main()
