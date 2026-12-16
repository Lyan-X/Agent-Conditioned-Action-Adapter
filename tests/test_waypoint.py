import sys
import unittest
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from waypoint_runtime import WaypointPolicy, recover_goals


class WaypointTests(unittest.TestCase):
    def test_recovered_goals_match_expert_actions(self):
        states = np.asarray([[0.00, 0.00, 1.00], [0.02, 0.01, 1.01],
                             [0.04, 0.02, 1.02]], dtype=np.float32)
        goal = np.asarray([0.045, 0.025, 1.025], dtype=np.float32)
        actions = np.zeros((3, 7), dtype=np.float32)
        actions[:, :3] = np.clip((goal - states) / 0.05, -1, 1)
        goals = recover_goals(states, actions, np.asarray(["approach"] * 3))
        np.testing.assert_allclose(goals, np.broadcast_to(goal, goals.shape), atol=1e-6)

    def test_waypoint_policy_outputs_bounded_actions(self):
        torch.set_num_threads(1)
        model = WaypointPolicy("latent", width=32, hidden_size=16)
        actions = model(torch.zeros(2, 3, 64, 64, dtype=torch.uint8), torch.zeros(2, 11),
                        torch.zeros(2, 4, 3, 16))
        self.assertEqual(tuple(actions.shape), (2, 8, 7))
        self.assertTrue(torch.isfinite(actions).all())
        self.assertTrue((actions.abs() <= 1).all())


if __name__ == "__main__":
    unittest.main()
