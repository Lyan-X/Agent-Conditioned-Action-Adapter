import unittest
from acaa_goal03.independent_layouts import SKILLS, summarize_rows


def rows():
    return [{"type": "episode", "skill": s, "seed": 1, "variant": v,
             "initial_state_sha256": s, "restored_state_sha256": s,
             "status": "completed", "success": True} for s in SKILLS for v in (0, 1)]


class IndependentLayoutTests(unittest.TestCase):
    def test_pair_counts_and_overlap(self):
        result = summarize_rows(rows(), [1], {"pick": ["pick"]})
        self.assertEqual(result["pick"]["prior_state_overlap"], 1)
        self.assertEqual(result["drawer"]["paired_success"], 1)

    def test_invalid_restore_is_not_paired_success(self):
        data = rows()
        data[0]["restored_state_sha256"] = "different"
        result = summarize_rows(data, [1], {})
        self.assertEqual(result["pick"]["single_success"], 2)
        self.assertEqual(result["pick"]["paired_success"], 0)

    def test_duplicate_and_missing_rejected(self):
        for data in (rows()[:-1], rows() + rows()[:1]):
            with self.assertRaises(ValueError):
                summarize_rows(data, [1], {})


if __name__ == "__main__":
    unittest.main()
