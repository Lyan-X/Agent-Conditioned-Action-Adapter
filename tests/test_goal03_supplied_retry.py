import unittest
from acaa_goal03.supplied_s2_v2 import handle_calls
from acaa_goal03.supplied_review import review


class RetryTest(unittest.TestCase):
    def test_unknown_tool_is_never_executed(self):
        messages, trace = [], []
        self.assertIsNone(handle_calls([("robot", {"action": "pick"})], messages, trace))
        self.assertEqual(trace[0]["error"], "Unregistered tool")
        self.assertEqual(messages[-1]["role"], "tool")

    def test_submit_is_text_only(self):
        messages, trace = [], []
        self.assertEqual(handle_calls([("submit_instruction", {"text": "Move the bowl."})],
                                      messages, trace), "Move the bowl.")
        self.assertEqual(messages, [])
        self.assertIsNone(handle_calls([("submit_instruction", {"action": "pick"})], [], []))

    def test_review_distinguishes_unregistered(self):
        row = {"record_type": "generation", "family": "C1", "arm": "S", "status": "parse_error",
               "generated": [{"text": "<tool_call><function=robot></function></tool_call>"}]}
        result = review([row])["groups"]["C1/S"]
        self.assertEqual(result["unregistered_calls"], 1)
        self.assertNotIn("malformed_calls", result)
