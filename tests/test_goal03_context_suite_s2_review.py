import unittest

from acaa_goal03.context_suite import DEV_SEEDS, make_pair, resolve
from acaa_goal03.context_suite_s2_review import linked_trace


class SuiteReviewTests(unittest.TestCase):
    def test_exact_linked_calls_and_submission(self):
        case = make_pair("C4", DEV_SEEDS[0])[0]
        _, expected = resolve(case)
        row = {"status": "completed", "final_text": "Move the cup.", "tools": [
            dict(t, error=None) for t in expected] + [
            {"name": "submit_instruction", "arguments": {"text": "Move the cup."},
             "result": {"accepted": True}, "error": None, "kind": "submission"}]}
        self.assertTrue(linked_trace(row, expected))
        row["tools"][0]["error"] = "bad"
        self.assertFalse(linked_trace(row, expected))

    def test_wrong_lookup_order_rejected(self):
        _, expected = resolve(make_pair("C4", DEV_SEEDS[0])[0])
        row = {"status": "completed", "final_text": "Move.", "tools": list(reversed(expected))}
        self.assertFalse(linked_trace(row, expected))

    def test_independent_lookup_order_can_commute(self):
        from acaa_goal03.context_suite_s2_review import dependency_linked
        _, expected = resolve(make_pair("C4", DEV_SEEDS[0])[0])
        row = {"status": "completed", "final_text": "Move.",
               "tools": [expected[0], expected[1], expected[3], expected[2]]}
        self.assertFalse(linked_trace(row, expected))
        self.assertTrue(dependency_linked(row, expected))
        row["tools"] = [expected[2], expected[0], expected[1], expected[3]]
        self.assertFalse(dependency_linked(row, expected))
