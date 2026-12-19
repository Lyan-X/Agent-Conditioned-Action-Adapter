import base64
import collections
import hashlib
import json
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "research/goal03_language/runs/g03_20261219_134959_constraint_review_001.jsonl"


class ConstraintReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = runpy.run_path(str(ROOT / "scripts/run_goal03_constraint_review.py"))
        cls.protocol, cls.cases, cls.prior = cls.runner["locked"]()

    def test_fixed_population_and_prompt(self):
        self.assertEqual(len(self.cases), 16)
        self.assertEqual(collections.Counter(c["key"][0] for c in self.cases), {"C7": 8, "C8": 8})
        for case in self.cases:
            original = self.prior[tuple(case["key"])]
            self.assertEqual(case["messages"][-2]["content"][0]["text"], original["final_text"])
            self.assertEqual(case["messages"][-1]["content"][0]["text"], self.runner["REVIEW"])
            self.assertTrue(any(m["role"] == "tool" for m in case["messages"]))

    def test_bundle_compiles(self):
        source = base64.b64decode(self.runner["remote_bundle"](self.cases))
        compile(source, "<review-bundle>", "exec")
        self.assertIn(b"constraint_runtime_memory'].install()", source)

    def test_recorded_run_matches_locked_payload(self):
        rows = [json.loads(s) for s in RUN.read_text(encoding="utf8").splitlines()]
        self.assertEqual(rows[0]["protocol_sha256"], hashlib.sha256(
            self.runner["PROTOCOL"].read_bytes()).hexdigest())
        self.assertEqual(rows[0]["payload_sha256"], self.runner["canonical_json_hash"](self.cases))
        generated = [r for r in rows if r["record_type"] == "generation"]
        self.assertEqual([r["key"] for r in generated], [c["key"] for c in self.cases])
        self.assertEqual(rows[-1], {"record_type": "session_end", "count": 16})
        for row, case in zip(generated, self.cases):
            self.assertEqual(row["prompt_sha256"], self.runner["canonical_json_hash"](case["messages"]))

    def test_semantic_audit_is_bound_to_run(self):
        audit = json.loads((ROOT / "research/goal03_language/CONSTRAINT_REVIEW_SEMANTICS_001.json").read_text())
        self.assertEqual(audit["run_sha256"], hashlib.sha256(RUN.read_bytes()).hexdigest())
        self.assertEqual(len(audit["cases"]), len(self.cases))


if __name__ == "__main__":
    unittest.main()
