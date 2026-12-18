import importlib.util
import unittest

if importlib.util.find_spec("scipy"):
    from acaa_goal03.physics_context_probe import score_process
else:
    score_process = None


@unittest.skipUnless(score_process is not None, "CPU simulator dependencies required")
class ProcessScoreTests(unittest.TestCase):
    def test_height_and_route_require_carrying_samples(self):
        samples = [{"phase": "transfer", "grasp": True, "eef": [0.2, 0.1, 0.9]}]
        self.assertTrue(score_process(samples, (0.88, 0.92), (-0.1, 0.1, -0.1, 0.1))["height"])
        self.assertFalse(score_process(samples, (0.95, 1.0))["height"])
        self.assertFalse(score_process(samples, box=(0.1, 0.3, 0, 0.2))["route"])
        self.assertFalse(score_process([], (0.8, 1.0))["height"])
        self.assertFalse(score_process([], box=(-1, 1, -1, 1))["route"])

    def test_lift_is_not_transport_height(self):
        samples = [{"phase": "lift", "grasp": True, "eef": [0, 0, 0.7]},
                   {"phase": "transfer", "grasp": True, "eef": [0, 0, 0.9]}]
        self.assertTrue(score_process(samples, (0.88, 0.92))["height"])
