import unittest
from acaa_goal03.drawer_agent import validate_capture, GOAL_HEADER, MatchingTrace
from acaa_goal03.drawer_context_pilot import GOALS
from acaa_goal03.skill_contexts import make_skill_case
from acaa_goal03.benchmark import structured_trace


class DrawerAgentTests(unittest.TestCase):
    def test_capture_rejects_other_states(self):
        row = dict(schema="goal03-drawer-agent-v1", libero_commit=__import__("acaa_goal03.openvla_bridge", fromlist=["LIBERO_COMMIT"]).LIBERO_COMMIT,
                   task_id=0, state_id=0, file="drawer.png", stabilization_steps=10,
                   initial_state_sha256=GOAL_HEADER, rgb_sha256=GOAL_HEADER,
                   image_sha256=GOAL_HEADER, bddl_sha256=GOAL_HEADER)
        self.assertEqual(validate_capture(row), row)
        with self.assertRaises(ValueError):
            validate_capture(dict(row, state_id=1))

    def test_fixture_goals_and_calls_are_distinct(self):
        self.assertNotEqual(GOALS[0], GOALS[1])
        for family in ("C1", "C3", "C5"):
            cases = [make_skill_case("drawer", family, v) for v in (0, 1)]
            self.assertNotEqual(cases[0].expected_destination, cases[1].expected_destination)
            if family != "C5":
                for case in cases:
                    self.assertTrue(structured_trace(case)[2])

    def test_normalization_preserves_all_words(self):
        from acaa_goal03.drawer_agent import normalize_instruction
        self.assertEqual(normalize_instruction('Open the top drawer of the wooden cabinet.'),
                         'open the top drawer of the wooden cabinet')
        self.assertEqual(normalize_instruction('Never open the top drawer.'), 'Never open the top drawer.')
