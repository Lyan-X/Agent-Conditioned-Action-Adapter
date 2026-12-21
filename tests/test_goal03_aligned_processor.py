import importlib.util
import json
import unittest

from acaa_goal03.paired_aligned_processor import build_inputs, protocol, make_plan, ROOT, PLAN


class AlignedProcessorTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow unavailable")
    def test_verified_inputs_cover_all_arms_and_share_frames(self):
        rows = build_inputs()
        self.assertEqual(len(rows), 432)
        self.assertEqual({r["arm"] for r in rows}, {"U", "F", "T", "C", "G", "G+"})
        images = {}
        for row in rows:
            key = row["skill"], row["seed"]
            self.assertIs(images.setdefault(key, row["image"]), row["image"])
        self.assertEqual(len(images), 12)

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow unavailable")
    def test_frame_encoding_matches_recorded_plan(self):
        expected = json.loads((ROOT / PLAN).read_text(encoding="utf-8"))
        actual, _ = make_plan()
        differences = [k for k in expected if k != "frames" and expected[k] != actual.get(k)]
        for i, (a, b) in enumerate(zip(expected["frames"], actual["frames"])):
            differences.extend(f"frames[{i}].{k}" for k in a if a[k] != b.get(k))
        self.assertEqual(len(actual["frames"]), len(expected["frames"]))
        self.assertEqual(differences, [], "Recorded plan differs in: " + ", ".join(differences[:12]))

    def test_protocol_pins_the_completed_run(self):
        p = protocol()
        self.assertEqual(p["expected_inputs"], 432)
        self.assertTrue(any("readonly_004.jsonl" in k for k in p["data_sha256"]))


if __name__ == "__main__":
    unittest.main()
