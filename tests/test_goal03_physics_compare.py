import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "research" / "goal03_language" / "runs"


@unittest.skipUnless(importlib.util.find_spec("scipy"), "CPU simulator dependencies required")
class ProcessComparisonTests(unittest.TestCase):
    def test_recorded_intervention_and_unevaluable_routes(self):
        from acaa_goal03.physics_context_compare import compare
        names = ("g03_20261219_physical_process_001.jsonl",
                 "g03_20261219_physical_process_diag_002.jsonl",
                 "g03_20261219_physical_process_v3_001.jsonl")
        result = compare(*((ROOT / name).read_bytes() for name in names))
        self.assertEqual(result["cohorts"]["observed"]["paired_success"], 2)
        self.assertEqual(result["cohorts"]["new_development"]["paired_success"], 1)
        self.assertEqual(result["cohorts"]["new_development"]["route_evaluable"], 2)
        self.assertEqual(result["cohorts"]["new_development"]["route_pass"], 2)
        self.assertTrue(all(x["max_eef_difference"] == 0 for x in result["diagnostic"]))

    def test_changed_process_score_rejected(self):
        from acaa_goal03.physics_context_compare import check_episode
        lines = (ROOT / "g03_20261219_physical_process_v3_001.jsonl").read_bytes().splitlines()
        row = json.loads(lines[1])
        row["process"]["route"] = not row["process"]["route"]
        with self.assertRaises(ValueError):
            check_episode(row)
