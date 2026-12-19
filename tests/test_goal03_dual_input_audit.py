import unittest

from acaa_goal03.paired_dual_input_audit import CaptureModel, StopBeforeForward, protocol


class DualInputAuditTests(unittest.TestCase):
    def test_model_boundary_never_returns_actions(self):
        model = CaptureModel({"stats": 1})
        with self.assertRaises(StopBeforeForward):
            model.predict_action(proprio=[0.0])
        self.assertEqual(model.inputs, {"proprio": [0.0]})

    def test_protocol_explicitly_excludes_forward(self):
        plan = protocol()
        self.assertEqual((plan["replays"], plan["inputs"]), (24, 432))
        self.assertTrue(any("no model forward" in s for s in plan["limits"]))


if __name__ == "__main__":
    unittest.main()
