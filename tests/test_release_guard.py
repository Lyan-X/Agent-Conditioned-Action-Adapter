import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from policy_runtime import subgoal_text
from waypoint_runtime import ReleaseGuard


class ReleaseGuardTests(unittest.TestCase):
    def test_subgoal_uses_observed_descriptor(self):
        self.assertEqual(subgoal_text({"structured_descriptor": "closer to the plate"}),
                         "Move the black bowl closer to the plate onto the plate.")

    def test_release_requires_transport_and_descent_and_latches(self):
        guard = ReleaseGuard()
        action = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)
        state = np.zeros(9, dtype=np.float32)
        for _ in range(20):
            self.assertGreater(guard.apply(action, state)[6], 0)
        state[2] = 0.1
        guard.apply(action, state)
        state[:3] = [0.1, 0, 0.03]
        for _ in range(2):
            self.assertGreater(guard.apply(action, state)[6], 0)
        self.assertLess(guard.apply(action, state)[6], 0)
        self.assertLess(guard.apply(action, state)[6], 0)


if __name__ == "__main__":
    unittest.main()
