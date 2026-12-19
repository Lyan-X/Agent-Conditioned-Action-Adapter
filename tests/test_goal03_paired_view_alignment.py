"""Test aggregation of the paired camera audit without a simulator."""
import unittest
from acaa_goal03.paired_view_alignment import summarize


class PairedViewAlignmentTests(unittest.TestCase):
    def test_only_complete_pairs_count(self):
        fields = {"stabilized_state_sha256": "a", "official_primary_sha256": "b",
                  "official_wrist_sha256": "c", "official_proprio_sha256": "d",
                  "capture_reproduced": True, "official_primary_equals_saved": False,
                  "official_primary_equals_horizontal_flip_of_saved": True,
                  "official_wrist_is_180_rotation": True}
        rows = [dict(fields, skill="pick", seed=1, variant=v, status="completed") for v in (0, 1)]
        rows.append({"skill": "drawer", "seed": 1, "variant": 0, "status": "error"})
        result = summarize(rows)
        self.assertEqual(result["paired_dual_view_and_proprio_equal"], 1)
        self.assertEqual(result["capture_reproduced"], 2)
        self.assertEqual(result["errors"], 1)
        rows[1]["official_wrist_sha256"] = "different"
        self.assertEqual(summarize(rows)["paired_dual_view_and_proprio_equal"], 0)


if __name__ == "__main__":
    unittest.main()
