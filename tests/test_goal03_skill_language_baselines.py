"""Check controls are derived from visible context."""
from dataclasses import replace
import unittest

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture
from acaa_goal03.skill_language_baselines import controls, render_tool_or_history


class SkillLanguageTests(unittest.TestCase):
    def test_controls_use_visible_information(self):
        for skill in SKILLS:
            for family in FAMILIES:
                for seed in SEEDS:
                    for variant in (0, 1):
                        case, ref, _ = context_fixture(skill, family, variant, seed)
                        altered = replace(case, variant=1-variant, expected_target="wrong",
                                          expected_destination="wrong")
                        self.assertEqual(render_tool_or_history(skill, case),
                                         render_tool_or_history(skill, altered))
                        row = controls(skill, family, variant, seed)
                        self.assertEqual(row["T"], ref)
                        self.assertEqual(row["F"], ref)
                    a = controls(skill, family, 0, seed)
                    b = controls(skill, family, 1, seed)
                    self.assertEqual(a["U"], b["U"])
                    self.assertNotEqual(a["T"], b["T"])
                    self.assertNotEqual(a["C"], b["C"])

    def test_malformed_history_fails(self):
        case, _, _ = context_fixture("pick", "C5", 0, SEEDS[0])
        with self.assertRaises(ValueError):
            render_tool_or_history("pick", replace(case, history=(("user", "unknown"),) * 4))


if __name__ == "__main__":
    unittest.main()
