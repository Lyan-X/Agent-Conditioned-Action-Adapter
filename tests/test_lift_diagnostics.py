import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lift_diagnostics import LiftDetector


class LiftTests(unittest.TestCase):
    def test_requires_sustained_lift_and_proximity(self):
        initial = {"a": [0, 0, 1], "b": [1, 0, 1]}
        det = LiftDetector(initial, "a")
        lifted = {"a": [0, 0, 1.05], "b": [1, 0, 1]}
        for step in range(3):
            det.update(lifted, np.array([0, 0, 1.05]), 1, step)
        self.assertTrue(det.result(True)["target_lifted"])
        self.assertTrue(det.result(True)["first_lift_correct"])

    def test_wrong_lift_and_no_lift_are_distinct(self):
        det = LiftDetector({"a": [0, 0, 1], "b": [1, 0, 1]}, "a")
        self.assertEqual(det.result(False)["failure_type"], "no_detected_lift")
        for step in range(3):
            det.update({"a": [0, 0, 1], "b": [1, 0, 1.05]}, np.array([1, 0, 1.05]), 1, step)
        self.assertEqual(det.result(False)["failure_type"], "wrong_first_lift")


if __name__ == "__main__":
    unittest.main()
