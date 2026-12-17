import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_action_consistency import action_from_goal, response, summarize


def row(desc, goal, action, nearest=True):
    return {"task": 0, "variant": "clean", "mode": "test", "seed": 7, "family": "tool",
            "initial": 1, "descriptor": desc, "goal": goal, "action": action,
            "expert_goal": goal, "goal_error_m": 0.0, "nearest_correct": nearest,
            "clean_goal_change_m": 0.0, "clean_action_change_l2": 0.0}


class ActionConsistencyTests(unittest.TestCase):
    def test_response_requires_correct_direction(self):
        a = row("closer to the plate", [0., 0., 0.], [0.] * 7)
        b = row("farther from the plate", [1., 0., 0.], [1.] + [0.] * 6)
        result = response(a, b)
        self.assertEqual(result["goal_change_error_m"], 0.0)
        self.assertEqual(result["action_change_l2"], 1.0)
        self.assertTrue(result["both_nearest_correct"])
        b["goal"] = [0., 0., 0.]
        b["nearest_correct"] = False
        self.assertFalse(response(a, b)["both_nearest_correct"])

    def test_action_clips_translation_and_preserves_grip(self):
        result = action_from_goal(torch.tensor([1., -1., 0.01]), torch.zeros(3), torch.tensor(0.4))
        self.assertTrue(torch.allclose(result, torch.tensor([1., -1., .2, 0., 0., 0., .4])))

    def test_summary_keeps_pairs_together(self):
        rows = [row("closer to the plate", [0., 0., 0.], [0.] * 7),
                row("farther from the plate", [1., 0., 0.], [1.] + [0.] * 6)]
        result = summarize(rows)[0]
        self.assertEqual(result["scene_pairs"], 1)
        self.assertEqual(result["relevant_both_nearest_correct"], 1)
        self.assertIsNone(result["nuisance_mean_action_change_l2"])


if __name__ == "__main__":
    unittest.main()
