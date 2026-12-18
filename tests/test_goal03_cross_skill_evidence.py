import json
from pathlib import Path
import unittest

from acaa_goal03.skill_s2_image_review import clean_trace, review
from acaa_goal03.skill_structured import evaluate, render
from acaa_goal03.skill_contexts import make_skill_case

DATA = Path(__file__).resolve().parents[1] / "research/goal03_language"


class CrossSkillEvidenceTest(unittest.TestCase):
    def test_structured_fields_and_lookups(self):
        result = evaluate()
        self.assertEqual((result["attempts"], result["fields_match"]), (12, 12))
        for row in result["records"]:
            self.assertEqual(len(row["tools"]), 1 if row["family"] == "C1" else 3)
        with self.assertRaises(ValueError):
            render(make_skill_case("pick", "C5", 0))

    def test_visual_review_and_source_integrity(self):
        visual = (DATA / "runs/g03_20261218_213550_s2_visual_cross_skill_001.jsonl").read_bytes()
        text = (DATA / "runs/g03_20261218_211900_s2_cross_skill_002.jsonl").read_bytes()
        result = review(visual, text)
        self.assertEqual(len(result["records"]), 36)
        for arm, clean, joint in (("G", 12, 8), ("G+", 10, 7)):
            self.assertEqual(result["counts"][arm]["P"], 12)
            self.assertEqual(result["counts"][arm]["clean_trace"], clean)
            self.assertEqual(result["counts"][arm]["complete_and_clean"], joint)
        with self.assertRaises(ValueError):
            review(visual + b" ", text)

    def test_trace_rejects_missing_and_invalid_calls(self):
        row = {"status": "completed", "family": "C1", "tools": []}
        self.assertFalse(clean_trace(row))
        row["tools"] = [{"name": "lookup_order", "error": "invalid"}]
        self.assertFalse(clean_trace(row))
        row["tools"] = [{"name": "lookup_order", "error": None}]
        self.assertTrue(clean_trace(row))


if __name__ == "__main__":
    unittest.main()
