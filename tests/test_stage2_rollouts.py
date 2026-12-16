"""Tests for the physical-rollout scoring predicate."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_grounded_rollouts import success_at
from stage2_trace import first_action_and_goal
from waypoint_runtime import WaypointPolicy
import torch


class Stage2RolloutTests(unittest.TestCase):
    def test_traced_action_matches_policy(self):
        torch.set_num_threads(1)
        torch.manual_seed(3)
        policy = WaypointPolicy(arm="current", width=32).eval()
        image = torch.zeros(1, 3, 64, 64, dtype=torch.uint8)
        state = torch.zeros(1, 11)
        with torch.inference_mode():
            action, goal = first_action_and_goal(policy, image, state, None, None)
            expected = policy(image, state)[0, 0].numpy()
        import numpy as np
        np.testing.assert_allclose(action, expected, atol=1e-6)
        self.assertEqual(goal.shape, (3,))

    def test_success_predicate(self):
        plate = [0, 0, 0.9]
        self.assertTrue(success_at([0.03, 0.03, 0.94], plate))
        self.assertFalse(success_at([0.06, 0, 0.94], plate))
        self.assertFalse(success_at([0, 0, 1.01], plate))
        self.assertFalse(success_at([0, 0, 0.88], plate))


if __name__ == "__main__":
    unittest.main()
