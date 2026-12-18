"""Synthetic tests for matched context analysis."""
import unittest

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture
from acaa_goal03.paired_context_failure_audit import dependency_clean
from acaa_goal03.paired_context_report import label_key
from acaa_goal03.sufficient_context_report import summarize


class SufficientContextTests(unittest.TestCase):
    def test_dependency_order_is_checked(self):
        _, _, expected = context_fixture("pick", "C3", 0, SEEDS[0])
        submission = {"name": "submit_instruction", "kind": "submission", "result": {"accepted": True}}
        row = {"status": "completed", "tools": [expected[0], expected[2], expected[1], submission]}
        self.assertTrue(dependency_clean(row, expected))
        row["tools"] = [expected[2], expected[0], expected[1], submission]
        self.assertFalse(dependency_clean(row, expected))

    def test_matched_summary_preserves_pairing(self):
        short, full, items = {}, {}, {}
        for skill in SKILLS:
            for seed in SEEDS[:2]:
                for family in FAMILIES:
                    for variant in (0, 1):
                        _, ref, trace = context_fixture(skill, family, variant, seed)
                        for arm in ("G", "G+"):
                            key = skill, seed, family, variant, arm
                            tools = list(trace) + [{"name": "submit_instruction", "kind": "submission",
                                                   "result": {"accepted": True}}]
                            row = {"skill": skill, "seed": seed, "family": family, "variant": variant,
                                   "arm": arm, "final_text": ref, "status": "completed",
                                   "tools": tools, "model_seconds": 1}
                            short[key] = row
                            full[key] = row.copy()
                            items[label_key(row)] = {"label": "P", "reason": "Exact reference"}
        result = summarize(short, full, {"items": items}, "hash", {"source_sha256": "hash", "items": {}})
        self.assertEqual(result["counts"]["complete/G"]["semantic:P"], 36)
        self.assertEqual(result["paired_P"]["short/G+"], 18)


if __name__ == "__main__":
    unittest.main()
