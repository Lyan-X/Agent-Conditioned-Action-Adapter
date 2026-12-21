import unittest
from acaa_goal03.drawer_context_pilot import GOALS, context_text, drawer_text


class DrawerContextTests(unittest.TestCase):
    def test_targets_and_goals_are_distinct(self):
        self.assertNotEqual(GOALS[0], GOALS[1])
        self.assertEqual(drawer_text("middle"), "open the middle drawer of the cabinet")
        with self.assertRaises(ValueError):
            drawer_text("unknown")

    def test_real_structured_lookups_and_history(self):
        text, calls = context_text(1, "C3")
        self.assertEqual([c["name"] for c in calls], ["lookup_order", "lookup_drawer"])
        self.assertEqual(calls[0]["result"]["drawer_id"], calls[1]["arguments"]["drawer_id"])
        self.assertEqual(calls[1]["result"]["drawer"], "top")
        self.assertIn("Change the drawer to top", context_text(1, "C5")[0])
        self.assertNotEqual(context_text(0, "C1")[0], context_text(1, "C1")[0])
