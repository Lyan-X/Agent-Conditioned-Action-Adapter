"""Check descriptive trace metrics without assigning causal labels."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_analyze_traces import describe


class TraceSummaryTests(unittest.TestCase):
    def test_first_waypoint_distance_uses_approach_offset(self):
        trace = {"initial": 3, "family": "tool", "descriptor": "near", "success": False,
                 "target_name": "akita_black_bowl_1", "initial_target_world": [0, 0, 0.9],
                 "observed_failure_category": "no_target_approach", "events": {},
                 "steps": [{"predicted_waypoint": [0, 0.04, 1.02],
                            "object_positions": {"akita_black_bowl_1": [0, 0, 0.9],
                                                 "akita_black_bowl_2": [0.2, 0, 0.9]}}]}
        result = describe(trace)
        self.assertTrue(result["nearest_target"])
        self.assertAlmostEqual(result["first_waypoint_target_xy_error_m"], 0.0)

    def test_missing_other_bowl_is_rejected(self):
        with self.assertRaises(ValueError):
            describe({"steps": []})


if __name__ == "__main__":
    unittest.main()
