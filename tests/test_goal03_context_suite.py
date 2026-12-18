import unittest
from acaa_goal03.context_suite import build, make_pair, resolve, score_trajectory, FAMILIES, DEV_SEEDS


class ContextSuiteTests(unittest.TestCase):
    def test_paired_development_fixtures(self):
        data = build()
        self.assertEqual(data["status"], "symbolic_only")
        self.assertEqual(len(data["records"]), 8 * 4 * 2)
        for family in FAMILIES:
            a, b = make_pair(family, DEV_SEEDS[0])
            self.assertEqual(a["scene"], b["scene"])
            self.assertEqual(a["final_instruction"], b["final_instruction"])
            self.assertNotEqual(a["goal"], b["goal"])
            for row in (a, b):
                goal, trace = resolve(row)
                self.assertEqual(goal.target, row["goal"]["target"])

    def test_multitool_and_history(self):
        case = make_pair("C4", DEV_SEEDS[0])[0]
        _, trace = resolve(case)
        self.assertEqual([r["name"] for r in trace],
                         ["lookup_order", "lookup_rule", "lookup_product", "lookup_destination"])
        a, b = make_pair("C6", DEV_SEEDS[0])
        self.assertNotEqual(a["history"], b["history"])
        self.assertEqual(resolve(a)[1], [])

    def test_constraint_metrics(self):
        goal = {"target": "red_cup", "destination": "left_tray", "height": (0.12, 0.16),
                "avoid_xy": (-0.1, 0.1, -0.1, 0.1)}
        final = {"first_lift_target": "red_cup", "target": "red_cup", "destination": "left_tray", "stable": True}
        self.assertTrue(score_trajectory(goal, [(0.2, 0, 0.14)], final)["success"])
        self.assertFalse(score_trajectory(goal, [(0, 0, 0.14)], final)["route"])
        self.assertFalse(score_trajectory(goal, [(0.2, 0, 0.2)], final)["height"])
        self.assertFalse(score_trajectory(goal, [(0.2, 0, 0.14)], dict(final, stable=False))["success"])
        with self.assertRaises(ValueError):
            score_trajectory(goal, [], final)

    def test_unregistered_seed_rejected(self):
        with self.assertRaises(ValueError):
            make_pair("C1", 1)
