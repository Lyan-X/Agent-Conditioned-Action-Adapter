import unittest
from acaa_goal03.benchmark import structured_trace
from acaa_goal03.factorial_s2 import make_factorial_case, clean_trace


class FactorialTests(unittest.TestCase):
    def test_balanced_targets_and_destinations(self):
        cases = [make_factorial_case(3300461, t, d) for t in (0, 1) for d in (0, 1)]
        self.assertEqual(len({(c.expected_target, c.expected_destination) for c in cases}), 4)
        self.assertEqual(len({c.instruction for c in cases}), 1)
        for case in cases:
            target, destination, trace = structured_trace(case)
            self.assertEqual((target, destination), (case.expected_target, case.expected_destination))
            tools = [dict(x, error=None) for x in trace]
            tools.append({"name": "submit_instruction", "result": {"accepted": True}, "error": None})
            self.assertTrue(clean_trace({"status": "completed", "tools": tools}, case))
            tools[1], tools[2] = tools[2], tools[1]
            self.assertTrue(clean_trace({"status": "completed", "tools": tools}, case))
            tools[0]["error"] = "bad"
            self.assertFalse(clean_trace({"status": "completed", "tools": tools}, case))

    def test_invalid_cell(self):
        with self.assertRaises(ValueError):
            make_factorial_case(1, 2, 0)


if __name__ == "__main__":
    unittest.main()
