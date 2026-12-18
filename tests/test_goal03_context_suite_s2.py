import unittest
from acaa_goal03.context_suite import DEV_SEEDS, make_pair
from acaa_goal03.context_suite_s2 import dispatch, messages_for, schema


class SuiteS2Tests(unittest.TestCase):
    def test_tool_dispatch_and_schema(self):
        case = make_pair("C4", DEV_SEEDS[0])[0]
        self.assertIn("rule_id", dispatch(case, "lookup_order", {"order_id": "current"}))
        self.assertEqual(schema("lookup_rule")["function"]["parameters"]["required"], ["rule_id"])
        with self.assertRaises(ValueError):
            dispatch(case, "lookup_route", {"route_id": "A"})
        with self.assertRaises(ValueError):
            dispatch(case, "lookup_order", {"order_id": "current", "extra": "x"})

    def test_prompt_excludes_answers_and_ids(self):
        a, b = make_pair("C4", DEV_SEEDS[0])
        self.assertEqual(messages_for(a, False), messages_for(b, False))
        text = str(messages_for(a, False))
        self.assertNotIn(str(DEV_SEEDS[0]), text)
        self.assertNotIn("rule_id", text)
        self.assertNotEqual(messages_for(a, False), messages_for(a, True))

    def test_history_changes_visible_context(self):
        a, b = make_pair("C6", DEV_SEEDS[0])
        self.assertNotEqual(messages_for(a, False), messages_for(b, False))
