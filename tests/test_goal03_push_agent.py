import unittest
from acaa_goal03 import push_agent as p

class PushAgentTest(unittest.TestCase):
    def test_cases_have_distinct_targets_and_identical_instructions(self):
        for family in p.FAMILIES:
            a, b = (p.make_case(family, v) for v in (0, 1))
            self.assertEqual(a.instruction, b.instruction)
            self.assertNotEqual(a.expected_target, b.expected_target)
            self.assertEqual(a.expected_destination, b.expected_destination)

    def test_tool_chain_resolves_both_targets(self):
        for family, length in (("C1", 1), ("C3", 3), ("C5", 0)):
            for variant in (0, 1):
                case = p.make_case(family, variant)
                trace = p.expected_calls(case)
                self.assertEqual(len(trace), length)
                if family == "C1":
                    self.assertEqual(trace[0]["result"]["target"], p.TARGETS[variant])
                elif family == "C3":
                    self.assertEqual(trace[1]["result"]["target"], p.TARGETS[variant])
                else:
                    self.assertIn("Change the target to " + p.TARGETS[variant], case.history[2][1])

    def test_goals_are_exclusive_object_predicates(self):
        self.assertEqual(p.GOALS[0][0], "on")
        self.assertEqual(p.GOALS[0][2], p.GOALS[1][2])
        self.assertNotEqual(p.GOALS[0][1], p.GOALS[1][1])

    def test_normalization_preserves_target_and_unsupported_text(self):
        for variant in (0, 1):
            text = p.instruction(variant).capitalize()+"."
            self.assertEqual(p.normalize(text), p.instruction(variant))
        for text in ("Do not push the plate.", "Push the bowl around the stove."):
            self.assertEqual(p.normalize(text), text)
        with self.assertRaises(ValueError):
            p.normalize(None)

    def test_invalid_cases_rejected(self):
        with self.assertRaises(ValueError):
            p.make_case("C2", 0)
        with self.assertRaises(ValueError):
            p.instruction(2)

    def test_capture_rejects_wrong_state_and_missing_hashes(self):
        row = {"schema":"goal03-push-agent-v1", "libero_commit":p.bridge.LIBERO_COMMIT,
               "task_id":5, "state_id":0, "file":"push.png", "initial_state_sha256":p.STATE,
               "stabilization_steps":10, "rgb_sha256":"a"*64, "image_sha256":"b"*64, "bddl_sha256":"c"*64}
        self.assertEqual(p.validate_capture(row), row)
        with self.assertRaises(ValueError):
            p.validate_capture(dict(row, state_id=1))
        with self.assertRaises(ValueError):
            p.validate_capture(dict(row, rgb_sha256=""))
