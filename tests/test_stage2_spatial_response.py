import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_spatial_response import analyze


class SpatialResponseTests(unittest.TestCase):
    def test_displacement_and_identity_filter(self):
        base = {"episodes": [{"initial": 1, "family": "tool", "descriptor": "near", "arm": "latent",
                              "condition": "normal", "goal": [1, 2.04, 0]}]}
        scene = {"rows": [{"initial": 1, "descriptor": "near", "target": "a", "target_world": [1, 2, 0]}]}
        layout = {"object_order": ["a", "b", "plate"], "rows": [{"initial": 1, "layout_issue": None,
            "expert": {"a": {"outcome": {"success": True}}, "b": {"outcome": {"success": True}}},
            "targets": {"near": "a"}, "positions": [[2, 3, 0], [0, 0, 0], [0, 0, 0]]}]}
        policy = {"episodes": [{"initial": 1, "family": "tool", "descriptor": "near",
            "method": "stage1_latent", "condition": "normal", "goal": [2, 3, 0]}]}
        result = analyze(base, scene, layout, policy)[0]
        self.assertAlmostEqual(result["mean_scene_projected_gain"], 1)
        self.assertAlmostEqual(result["mean_delta_error_m"], 0)
        layout["rows"][0]["targets"]["near"] = "b"
        self.assertEqual(analyze(base, scene, layout, policy), [])


if __name__ == "__main__":
    unittest.main()
