import unittest

from acaa_goal03.benchmark import structured_trace
from acaa_goal03.libero_cases import make_case
from acaa_goal03.procedural_context_s2 import tool_screen


class ProceduralToolTests(unittest.TestCase):
    def test_canonical_and_extra_calls(self):
        for family in ("C1", "C3", "C5"):
            for variant in (0, 1):
                case = make_case(3, 3300704, family, variant)
                _, _, trace = structured_trace(case)
                calls = trace + [{"name": "submit_instruction", "result": {"accepted": True}}]
                row = {"status": "completed", "tools": calls}
                self.assertTrue(tool_screen(row, case))
                self.assertFalse(tool_screen(dict(row, status="turn_limit"), case))
                self.assertFalse(tool_screen(dict(row, tools=calls + [calls[-1]]), case))

    def test_wrong_arguments_rejected(self):
        case = make_case(5, 3300706, "C3", 0)
        _, _, trace = structured_trace(case)
        trace[0] = dict(trace[0], arguments={"order_id": "wrong"})
        self.assertFalse(tool_screen({"status": "completed", "tools": trace + [
            {"name": "submit_instruction", "result": {"accepted": True}}]}, case))
