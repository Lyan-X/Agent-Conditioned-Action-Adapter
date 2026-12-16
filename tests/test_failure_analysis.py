import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from analyze_stage1_failures import action_comparison


class FailureAnalysisTests(unittest.TestCase):
    def test_rank_distinguishes_target_other_and_tie(self):
        target, other = np.array([1., 0., 0.]), np.array([-1., 0., 0.])
        self.assertEqual(action_comparison([1., 0., 0., 0.], target, other)[2], "target")
        self.assertEqual(action_comparison([-1., 0., 0., 0.], target, other)[2], "other")
        self.assertEqual(action_comparison([0., 0., 0., 0.], target, other)[2], "tie")


if __name__ == "__main__":
    unittest.main()
