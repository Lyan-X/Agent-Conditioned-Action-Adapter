import json
from pathlib import Path
import unittest

from acaa_goal03.skill_s2_id_semantics import semantic_review

DATA = Path(__file__).resolve().parents[1] / "research/goal03_language"


class SemanticGridTests(unittest.TestCase):
    def test_locked_source_and_results(self):
        protocol = json.loads((DATA / "S2_ID_GRID_PROTOCOL.json").read_text(encoding="utf8"))
        raw = (DATA / "runs/g03_20261218_230200_s2_id_grid_001.jsonl").read_bytes()
        result = semantic_review(raw, protocol)
        stored = json.loads((DATA / "S2_ID_GRID_SEMANTICS.json").read_text(encoding="utf8"))
        self.assertEqual(result, stored)
        self.assertEqual(result["counts"]["all/G"]["P"], 20)
        self.assertEqual(result["counts"]["all/G+"]["strict_linked"], 8)

    def test_changed_source_rejected(self):
        with self.assertRaises(ValueError):
            semantic_review(b"changed", {})


if __name__ == "__main__":
    unittest.main()
