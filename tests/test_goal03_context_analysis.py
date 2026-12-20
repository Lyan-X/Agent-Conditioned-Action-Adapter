import unittest

from acaa_goal03.benchmark import structured_trace
from acaa_goal03.context_analysis import language_screen, paired_difference, tool_screen
from acaa_goal03.libero_cases import make_case


class ContextAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.case = make_case(3, 0, "C3", 0)
        self.other = make_case(3, 0, "C3", 1)

    def test_literal_screen_distinguishes_missing_and_wrong(self):
        a, b = self.case.expected_target, self.other.expected_target
        self.assertEqual(language_screen("Move " + a + " onto the plate.", self.case, b), "complete")
        self.assertEqual(language_screen("Move " + b + " onto the plate.", self.case, b), "wrong_target")
        self.assertEqual(language_screen("Place the black bowl on the plate.", self.case, b), "partial")
        self.assertEqual(language_screen("", self.case, b), "no_text")
        self.assertEqual(language_screen("Do not move " + a, self.case, b), "review")

    def test_trace_checks_dependencies_and_invalid_calls(self):
        target, dest, expected = structured_trace(self.case)
        calls = [dict(r, error=None) for r in expected]
        row = {"status": "completed", "final_text": "Move " + target + " onto " + dest + ".", "tools": calls}
        counts, linked = tool_screen(row, self.case)
        self.assertTrue(linked)
        self.assertEqual(counts["valid_required_calls"], 3)
        row["tools"] = calls[::-1]
        self.assertFalse(tool_screen(row, self.case)[1])
        row["tools"] = calls + [{"name": "invented", "error": "unknown"}]
        counts, linked = tool_screen(row, self.case)
        self.assertFalse(linked)
        self.assertEqual(counts["invalid_calls"], 1)

    def test_paired_bootstrap_preserves_layouts(self):
        a = {("a", "C1", 0): False, ("a", "C1", 1): True,
             ("b", "C1", 0): False, ("b", "C1", 1): False}
        b = {k: True for k in a}
        result = paired_difference(a, b)
        self.assertEqual(result["gain"], 3)
        self.assertEqual(result["layouts"], 2)
        self.assertEqual(result["difference"], .75)
        self.assertEqual(len(result["layout_bootstrap_95_percentile"]), 2)
        with self.assertRaises(ValueError):
            paired_difference(a, {})


if __name__ == "__main__":
    unittest.main()
