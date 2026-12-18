import json
from pathlib import Path
import unittest

from acaa_goal03.standard_s2_pair import compare

ROOT = Path(__file__).resolve().parents[1] / "research" / "goal03_language"


class StandardPairTests(unittest.TestCase):
    def inputs(self):
        read = lambda p: json.loads(p.read_text(encoding="utf8"))
        return (
            (ROOT / "runs/g03_20261219_standard_s2_g_001.jsonl").read_bytes(),
            (ROOT / "runs/g03_20261219_standard_s2_gplus_001.jsonl").read_bytes(),
            read(ROOT / "figures/standard_capture_001/capture.json"),
            read(ROOT / "STANDARD_S2_REVIEW.json"),
            read(ROOT / "STANDARD_S2_PLUS_REVIEW.json"),
        )

    def test_fixed_pair_counts(self):
        result = compare(*self.inputs())
        self.assertEqual(result["pairs"], 20)
        self.assertEqual(result["gplus_raw_trace_matches"], 20)
        self.assertEqual(result["gplus_labels"], {"faithful": 15, "added_detail": 5})
        self.assertEqual(sum(r["count"] for r in result["paired_label_counts"]), 20)

    def test_modified_generation_rejected(self):
        args = list(self.inputs())
        args[1] += b" "
        with self.assertRaises(ValueError):
            compare(*args)
