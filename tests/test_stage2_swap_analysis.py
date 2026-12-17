import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage2_swap_analysis import analyze, opposite


class SwapAnalysisTests(unittest.TestCase):
    def test_opposite_is_involution(self):
        for key in ("000_far_tool", "000_near_history"):
            self.assertEqual(opposite(opposite(key)), key)
        with self.assertRaises(ValueError):
            opposite("000_tool")

    def test_published_runs_match_opposite_actions(self):
        folder = ROOT / "research" / "runs"
        normal = json.loads((folder / "STAGE1_G14_t1_latent_rollouts.json").read_text(encoding="utf-8"))
        swapped = json.loads((folder / "STAGE1_G15_t1_latent_swap_rollouts.json").read_text(encoding="utf-8"))
        for result in analyze(normal, swapped).values():
            self.assertEqual(result["opposite_first_action_max_abs_difference"], 0.0)
            self.assertEqual(result["opposite_normal_wrong_success_matches"], 40)
            self.assertEqual(result["normal"]["successes"], 5)
            self.assertEqual(result["swapped"]["successes"], 15)
            self.assertEqual(result["swapped"]["paired_successes"], 0)


if __name__ == "__main__":
    unittest.main()
