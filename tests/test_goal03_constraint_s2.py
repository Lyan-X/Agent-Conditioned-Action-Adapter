import copy
import unittest
from unittest.mock import patch

from acaa_goal03 import context_constraint_s2 as experiment
from acaa_goal03.context_suite import DEV_SEEDS, make_pair, resolve


class ConstraintLanguageTests(unittest.TestCase):
    def case(self, family="C7"):
        return make_pair(family, DEV_SEEDS[0])[0]

    def test_prompt_differs_only_by_explicit_check(self):
        case = self.case()
        normal = experiment.messages_for(case, "G+")
        explicit = experiment.messages_for(case, "G++")
        self.assertEqual(normal[1:], explicit[1:])
        self.assertEqual(explicit[0]["content"][0]["text"], normal[0]["content"][0]["text"] + experiment.EXTRA)
        with self.assertRaises(ValueError):
            experiment.messages_for(case, "other")

    def test_no_goal_or_tool_answers_in_prompt(self):
        case = self.case()
        modified = copy.deepcopy(case)
        modified["goal"] = {"target": "secret", "destination": "secret"}
        modified["tables"]["lookup_order"] = {"current": {"target": "secret"}}
        self.assertEqual(experiment.messages_for(case, "G++"), experiment.messages_for(modified, "G++"))

    def test_interval_lexical_screen(self):
        case = self.case()
        goal, tools = resolve(case)
        row = {"status": "completed", "final_text":
               "Move %s to %s at a height between 0.12 and 0.16 meters." % (goal.target, goal.destination),
               "tools": tools}
        self.assertTrue(experiment.lexical_screen(case, row)["joint_lexical"])
        row["final_text"] = row["final_text"].replace("0.16", "0.18")
        self.assertFalse(experiment.lexical_screen(case, row)["all_numbers_present"])

    def test_route_negative_values_and_units(self):
        case = self.case("C8")
        goal, tools = resolve(case)
        values = " ".join(map(str, goal.avoid_xy))
        row = {"status": "completed", "final_text": "Move %s to %s, avoid %s meters." %
               (goal.target, goal.destination, values), "tools": tools}
        self.assertTrue(experiment.lexical_screen(case, row)["joint_lexical"])
        row["tools"] = [dict(tools[0], error="bad lookup")]
        self.assertFalse(experiment.lexical_screen(case, row)["canonical_tools"])
        row["final_text"] = row["final_text"].replace("meters", "")
        self.assertFalse(experiment.lexical_screen(case, row)["meter_unit_present"])

    def test_restores_baseline_after_failure(self):
        original = experiment.baseline.messages_for
        def fail(*args):
            raise RuntimeError("test")
        with patch.object(experiment.baseline, "run_one", side_effect=fail):
            with self.assertRaises(RuntimeError):
                experiment.run_one(self.case(), "G++", None, None, None)
        self.assertIs(experiment.baseline.messages_for, original)

    def test_write_guard(self):
        experiment.deny_python_writes("open", ("x", "r", 0))
        for event, args in (("open", ("x", "w", 1)), ("os.remove", ("x",)),
                            ("os.rename", ("x", "y"))):
            with self.subTest(event=event), self.assertRaises(PermissionError):
                experiment.deny_python_writes(event, args)


if __name__ == "__main__":
    unittest.main()
