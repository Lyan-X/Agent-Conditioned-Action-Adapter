import unittest

from acaa_goal03.skill_contexts import make_skill_case, structured
from acaa_goal03.skill_tool_audit import linked_reason, raw_check


class ToolAuditTests(unittest.TestCase):
    def test_checks_arguments_results_and_errors(self):
        case = make_skill_case("pick", "C3", 0)
        expected = structured(case)[2]
        row = {"status": "completed", "tools": [dict(t) for t in expected]}
        self.assertEqual(linked_reason(row, case), "linked")
        row["tools"][1] = dict(row["tools"][1], arguments={"product_id": "wrong"})
        self.assertEqual(linked_reason(row, case), "arguments")
        row["tools"][1] = dict(expected[1], result={"target": "wrong"})
        self.assertEqual(linked_reason(row, case), "result")
        row["tools"][1]["error"] = "bad"
        self.assertEqual(linked_reason(row, case), "tool_error")

    def test_raw_calls_match_record(self):
        row = {"generated": [{"text": "<tool_call><function=lookup_order><parameter=order_id>current</parameter></function></tool_call>"}],
               "tools": [{"name": "lookup_order", "arguments": {"order_id": "current"}}]}
        self.assertTrue(raw_check(row)["raw_trace_equal"])
        self.assertEqual(raw_check(row)["xml_extra"], 0)
        row["tools"][0]["arguments"] = {}
        self.assertFalse(raw_check(row)["raw_trace_equal"])


if __name__ == "__main__":
    unittest.main()
