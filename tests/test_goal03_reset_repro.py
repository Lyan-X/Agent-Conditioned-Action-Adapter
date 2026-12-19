import json
from pathlib import Path
import unittest

from acaa_goal03.reset_repro_report import summarize

DATA = Path(__file__).resolve().parents[1] / "research/goal03_language"


class ResetAuditTests(unittest.TestCase):
    def test_recompute(self):
        raw = (DATA / "runs/g03_20261219_reset_repro_002.json").read_bytes()
        plan = (DATA / "RESET_REPRO_AUDIT_PROTOCOL.json").read_bytes()
        expected = json.loads((DATA / "RESET_REPRO_AUDIT_RESULTS.json").read_bytes())
        self.assertEqual(summarize(raw, plan), expected)
        self.assertEqual(expected["reset_count"], 24)
        self.assertEqual(expected["group_count"], 6)

    def test_duplicate_reset_rejected(self):
        raw = json.loads((DATA / "runs/g03_20261219_reset_repro_002.json").read_bytes())
        raw["records"].append(raw["records"][0])
        plan = (DATA / "RESET_REPRO_AUDIT_PROTOCOL.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(json.dumps(raw).encode(), plan)


if __name__ == "__main__":
    unittest.main()
