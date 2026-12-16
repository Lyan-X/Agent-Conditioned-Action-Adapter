import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_grounded import (ContextReadout, GroundedController, VisualKeypoints, augment,
                             heatmap_loss, keypoints, select_world)
from stage2_spatial import project_pixels, unproject_pixels
from stage2_evaluate import OracleWaypoint, summarize


class Stage2Tests(unittest.TestCase):
    def test_projection_roundtrip(self):
        matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 1]], dtype=float)
        points = np.array([[0.1, 0.2, 0.9], [0.2, -0.1, 0.9]])
        np.testing.assert_allclose(unproject_pixels(project_pixels(points, matrix), matrix, 0.9), points)
        pixels = project_pixels(points, matrix)
        plate = np.array([[0.0, 0.0, 0.9]])
        target, _ = select_world(np.concatenate((pixels, project_pixels(plate, matrix))), matrix, False, 0.9, 0.9)
        np.testing.assert_allclose(target, points[0], atol=1e-5)

    def test_visual_loss_and_augmentation(self):
        torch.set_num_threads(1)
        model = VisualKeypoints()
        images = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
        points = torch.tensor([[[10., 20.], [20., 30.], [30., 35.]]] * 2)
        images, points = augment(images, points, torch.Generator().manual_seed(2))
        loss = heatmap_loss(model(images), points)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(keypoints(model(images)).shape, (2, 3, 2))

    def test_controller_and_context(self):
        controller = GroundedController()
        actions = controller.action(torch.zeros(2, 11), torch.zeros(2, 3), torch.zeros(2, 3))
        self.assertEqual(tuple(actions.shape), (2, 7))
        self.assertTrue((actions.abs() <= 1).all())
        self.assertEqual(tuple(ContextReadout(8)(torch.zeros(2, 8)).shape), (2,))

    def test_oracle_and_pair_summary(self):
        action = OracleWaypoint([0, 0, 0.9], [0.1, 0.2, 0.9]).action(np.array([0, 0, 1.1]))
        self.assertEqual(action.shape, (7,))
        self.assertTrue((np.abs(action) <= 1).all())
        row = {"family": "tool", "initial": 1, "success": True, "first_lift_correct": True,
               "approached": True, "transported": True, "released_after_transport": True}
        result = summarize([row, row])["tool"]
        self.assertEqual(result["paired_successes"], 1)


if __name__ == "__main__":
    unittest.main()
