import unittest
from acaa_goal03.benchmark import baseline_text, make_case, semantic_check, structured_trace, tool_schema
from acaa_goal03.fast_rua import initial_messages, parse_reply
from acaa_goal03.inventory import language_from_name, skills


class BenchmarkTests(unittest.TestCase):
    def test_pairs_have_same_visible_instruction_different_targets(self):
        for family in ("C1", "C3", "C5"):
            for index in range(12):
                a, b = (make_case(family, index, v) for v in (0, 1))
                self.assertEqual(a.layout, b.layout)
                self.assertEqual(a.instruction, b.instruction)
                self.assertNotEqual(a.expected_target, b.expected_target)
                for case in (a, b):
                    target, dest, trace = structured_trace(case)
                    self.assertEqual((target, dest), (case.expected_target, case.expected_destination))
                    self.assertEqual(len(trace), {"C1": 1, "C3": 3, "C5": 0}[family])
                    for arm in ("F", "T"):
                        self.assertEqual(semantic_check(baseline_text(case, arm), case)["status"], "correct")

    def test_no_oracle_fields_in_prompt(self):
        case = make_case("C3", 3, 0)
        messages = initial_messages(case, None, True)
        text = str(messages)
        self.assertNotIn(case.expected_target, text)
        self.assertNotIn("candidate_003", text)
        self.assertNotIn("expected_target", text)
        self.assertEqual(tool_schema("lookup_order")["function"]["name"], "lookup_order")

    def test_tools_reject_invalid_calls(self):
        case = make_case("C3", 0, 0)
        for name, args in (("unknown", {}), ("lookup_order", {"order_id": "wrong"}),
                           ("lookup_order", {"order_id": "current", "extra": "x"})):
            with self.assertRaises(ValueError):
                case.dispatch(name, args)

    def test_parser(self):
        self.assertEqual(parse_reply(
            '<tool_call><function=lookup_order><parameter=order_id>current</parameter></function></tool_call>'),
            [("lookup_order", {"order_id": "current"})])
        self.assertEqual(parse_reply(
            '<tool_call>{"name":"lookup_order","arguments":{"order_id":"current"}}</tool_call>'),
            [("lookup_order", {"order_id": "current"})])
        with self.assertRaises(ValueError):
            parse_reply("<tool_call>broken")

    def test_ambiguous_semantics_need_review(self):
        case = make_case("C1", 0, 0)
        self.assertEqual(semantic_check("Do not move the closest bowl onto the plate.", case)["status"], "review")
        self.assertNotEqual(semantic_check("Move the bowl closer to the plate.", case)["status"], "correct")

    def test_inventory_helpers(self):
        self.assertEqual(language_from_name("KITCHEN_SCENE3_turn_on_the_stove"), "turn on the stove")
        self.assertIn("push", skills("push the plate"))
        self.assertIn("open_articulation", skills("open the drawer and put the bowl inside"))


if __name__ == "__main__":
    unittest.main()
