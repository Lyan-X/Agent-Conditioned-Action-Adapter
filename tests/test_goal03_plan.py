import unittest

from acaa_goal03.benchmark import baseline_text
from acaa_goal03.libero_cases import make_case
from acaa_goal03.plan import audit, episode_plan


class PlanTests(unittest.TestCase):
    def test_candidate_counts_and_conditional_text(self):
        for split, n in (("validation", 144), ("evaluation_candidate", 288)):
            plan = episode_plan(split)
            self.assertEqual(len(plan), n)
            self.assertEqual(len({(r["family"], r["layout"], r["variant"], r["arm"])
                                  for r in plan}), n)
            result = audit(split)
            self.assertEqual(result["text_checks"]["cases"], n // 6)
            self.assertEqual(result["text_checks"]["F_equals_T"], n // 6)

    def test_history_precedes_current_instruction(self):
        case = make_case(3, 0, "C5", 0)
        text = baseline_text(case, "C")
        self.assertLess(text.index("Change the target"), text.index("Execute now."))

    def test_generated_arms_are_not_fabricated(self):
        case = make_case(3, 0, "C3", 0)
        with self.assertRaises(ValueError):
            baseline_text(case, "G")


if __name__ == "__main__":
    unittest.main()
