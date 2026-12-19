import base64
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
from acaa_goal03.constraint_stress import make_cases, review_messages
from acaa_goal03.context_suite import resolve


class ConstraintStressTests(unittest.TestCase):
    def test_fixed_cases_and_trace_reconstruction(self):
        cases = make_cases()
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({(c["family"], c["seed"], c["variant"]) for c in cases}), 16)
        for case in cases:
            goal, trace = resolve(case)
            self.assertEqual(goal.target, case["goal"]["target"])
            self.assertEqual(len(trace), 1)
            call = {"name": trace[0]["name"], "arguments": trace[0]["arguments"]}
            reply = "<tool_call>" + json.dumps(call) + "</tool_call>"
            original = {"status": "completed", "generated": [{"text": reply}, {"text": "draft"}],
                        "final_text": "draft", "tools": [dict(trace[0], error=None)]}
            messages = review_messages(case, original, "system", "review")
            self.assertTrue(any(m["role"] == "tool" for m in messages))
            self.assertEqual(messages[-2]["content"][0]["text"], "draft")
            self.assertEqual(messages[-1]["content"][0]["text"], "review")
            original["status"] = "turn_limit"
            self.assertIsNone(review_messages(case, original, "system", "review"))

    def test_locked_bundle_compiles(self):
        runner = runpy.run_path(str(ROOT / "scripts/run_goal03_constraint_stress.py"))
        _, cases = runner["locked"]()
        source = base64.b64decode(runner["remote_bundle"](cases))
        compile(source, "<stress-bundle>", "exec")
        self.assertIn(b"stress.main()", source)


if __name__ == "__main__":
    unittest.main()
