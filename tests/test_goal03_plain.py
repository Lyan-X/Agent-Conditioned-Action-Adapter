import unittest
from acaa_goal03.benchmark import make_case
from acaa_goal03.plain_s2 import plain_messages


class PlainTest(unittest.TestCase):
    def test_plain_context_uses_legal_trace(self):
        case = make_case("C3", 0, 1)
        messages, trace = plain_messages(case, None, True)
        self.assertEqual([x["role"] for x in messages], ["system", "user"])
        self.assertEqual([r["name"] for r in trace],
                         ["lookup_order", "lookup_product", "lookup_destination"])
        self.assertIn("Recorded lookup results", messages[1]["content"][1]["text"])
        self.assertIn("plain text only", messages[0]["content"][0]["text"])

    def test_no_hidden_action_schema(self):
        messages, _ = plain_messages(make_case("C1", 0, 0), None, False)
        self.assertTrue(all("tool_calls" not in m for m in messages))
