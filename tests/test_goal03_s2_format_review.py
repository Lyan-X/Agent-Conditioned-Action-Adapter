import json
from pathlib import Path
import unittest

from acaa_goal03.skill_s2_format_review import compare
from acaa_goal03.skill_s2_format_semantics import semantic_format_review
from acaa_goal03.scene_template_audit import compare_sections

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/goal03_language"


class FormatReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = (DATA / "runs/g03_20261218_230200_s2_id_grid_001.jsonl").read_bytes()
        cls.fmt = (DATA / "runs/g03_20261218_232408_s2_format_grid_repeat.jsonl").read_bytes()
        cls.protocol = json.loads((DATA / "S2_FORMAT_GRID_PROTOCOL.json").read_text(encoding="utf8"))

    def test_paired_counts_and_semantic_tradeoff(self):
        r = compare(self.base, self.fmt, self.protocol)
        self.assertEqual(len(r["pairs"]), 48)
        self.assertEqual(r["counts"]["all/G"]["format_linked"], 24)
        self.assertEqual(r["counts"]["all/G+"]["format_tool_errors"], 0)
        s = semantic_format_review(self.base, self.fmt, self.protocol)
        for arm in ("G", "G+"):
            c = s["counts"]["all/" + arm]
            self.assertEqual((c["P"], c["A"], c["F"]), (16, 4, 4))
            self.assertEqual(c["complete_and_strict_linked"], 16)

    def test_modified_sources_rejected(self):
        with self.assertRaises(ValueError):
            compare(self.base + b" ", self.fmt, self.protocol)
        with self.assertRaises(ValueError):
            semantic_format_review(self.base, self.fmt + b" ", self.protocol)

    def test_section_comparison_ignores_spacing_and_case(self):
        a = " ".join("(:" + n + " (a b))" for n in ("domain", "regions", "fixtures", "objects", "init"))
        b = a.upper().replace(" ", "\n  ")
        self.assertEqual(compare_sections(a, b), ["domain", "regions", "fixtures", "objects", "init"])
        self.assertNotIn("init", compare_sections(a, b.replace("(A\n  B)", "(C)")))


if __name__ == "__main__":
    unittest.main()
