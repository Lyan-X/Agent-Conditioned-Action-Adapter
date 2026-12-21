import copy
import importlib.util
import json
import unittest

from acaa_goal03.paired_aligned_processor import protocol, make_plan, ROOT, PLAN
from acaa_goal03.portable_aligned_inputs import build_inputs, compare_plans, locked_frames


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
    def test_frame_pixels_and_recorded_pngs_are_verified(self):
        expected = json.loads((ROOT / PLAN).read_bytes())
        actual, _ = make_plan()
        compare_plans(expected, actual)
        self.assertEqual(len(locked_frames()), 12)

    def test_only_encoded_png_hash_can_vary(self):
        expected = json.loads((ROOT / PLAN).read_bytes())
        actual = copy.deepcopy(expected)
        actual["frames"][0]["aligned_png_sha256"] = "0" * 64
        compare_plans(expected, actual)
        actual["frames"][0]["aligned_rgb_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            compare_plans(expected, actual)

    def test_protocol_pins_the_completed_run(self):
        p = protocol()
        self.assertEqual(p["expected_inputs"], 432)
        self.assertTrue(any("readonly_004.jsonl" in k for k in p["data_sha256"]))


if __name__ == "__main__":
    unittest.main()
