"""Validate paired processor inputs without loading model libraries."""
import unittest
from acaa_goal03.paired_processor_audit import build_inputs, protocol


class PairedProcessorAuditTests(unittest.TestCase):
    def test_complete_inputs_and_text_controls(self):
        rows = build_inputs()
        self.assertEqual(len(rows), 432)
        grouped = {}
        for row in rows:
            key = tuple(row[k] for k in ("skill", "seed", "family", "variant"))
            grouped.setdefault(key, {})[row["arm"]] = row
        self.assertEqual(len(grouped), 72)
        for group in grouped.values():
            self.assertEqual(set(group), {"U", "F", "T", "C", "G", "G+"})
            self.assertEqual(group["F"]["text"], group["T"]["text"])
            self.assertEqual(len({r["image_sha256"] for r in group.values()}), 1)

    def test_protocol_locks_inputs_and_code(self):
        p = protocol()
        self.assertEqual(p["expected_inputs"], 432)
        self.assertEqual(len(p["code_sha256_lf"]), 4)
        self.assertEqual(len(p["data_sha256"]), 5)


if __name__ == "__main__":
    unittest.main()
