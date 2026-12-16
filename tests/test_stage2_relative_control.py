"""Check horizontal translation behavior of the relative controller."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_relative_control import RelativeController


class RelativeControlTests(unittest.TestCase):
    def test_common_xy_translation_preserves_action(self):
        torch.manual_seed(7)
        model = RelativeController().eval()
        state, target, plate = torch.randn(4, 11), torch.randn(4, 3), torch.randn(4, 3)
        s, t, p = state.clone(), target.clone(), plate.clone()
        offset = torch.tensor([0.13, -0.07])
        s[:, :2] += offset
        t[:, :2] += offset
        p[:, :2] += offset
        self.assertTrue(torch.allclose(model.action(state, target, plate), model.action(s, t, p), atol=1e-5))

    def test_relative_controller_outputs_bounded_actions(self):
        model = RelativeController().eval()
        action = model.action(torch.zeros(2, 11), torch.ones(2, 3), torch.ones(2, 3))
        self.assertEqual(tuple(action.shape), (2, 7))
        self.assertLessEqual(float(action.detach().abs().max()), 1.0)


if __name__ == "__main__":
    unittest.main()
