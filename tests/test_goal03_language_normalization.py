import unittest

from acaa_goal03.language_normalization import normalize
from acaa_goal03.context_analysis import stable_events


class LanguageNormalizationTests(unittest.TestCase):
    def test_preserves_targets_and_leaves_other_content_alone(self):
        self.assertEqual(normalize("Move the blue cup onto the plate."), "pick up the blue cup and place it on the plate")
        self.assertEqual(normalize("Pick up the red cup and place it on the plate."),
                         "pick up the red cup and place it on the plate")
        for text in ("", "Place the bowl on the plate.", "Move the cup to the plate, avoiding the box.",
                     "Move the cup to the plate. Keep it high."):
            self.assertEqual(normalize(text), text)

    def test_replay_labels_without_changing_raw_generation(self):
        from unittest.mock import patch
        from acaa_goal03 import context_runtime as runtime, language_normalization as norm
        from acaa_goal03 import verified_development_openvla as entry
        written = []
        def original_replay(*args):
            args[-1]({"arm": args[0]})
        def launch():
            self.assertEqual(runtime.generation_index("Move the cup to the plate."), "pick up the cup and place it on the plate")
            runtime.replay("G+", *([None] * 14), written.append)
        with patch.object(runtime, "generation_index", side_effect=lambda text: text), patch.object(runtime, "replay", original_replay), patch.object(entry, "main", side_effect=launch):
            norm.main()
        self.assertEqual(written, [{"arm": "GN+"}])

    def test_lift_uses_stabilized_height(self):
        def item(z, grasp=False):
            return {"position": [0, 0, z], "eef_distance": .1, "gripper_contact": grasp,
                    "grasp_proxy": grasp, "on_destination": False}
        trace = [{"objects": {"a": item(1.0)}}, {"objects": {"a": item(.8)}},
                 {"objects": {"a": item(.84, True)}}]
        events = stable_events(trace, ["a"], wait_steps=2)
        self.assertEqual(events["first_lift"], {"step": 0, "object": "a"})


if __name__ == "__main__":
    unittest.main()
