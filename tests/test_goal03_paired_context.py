"""Pure checks for the paired procedural context protocol."""
import base64
import tempfile
import unittest
from pathlib import Path

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha, verify_protocol
from acaa_goal03.paired_context_s2 import verified_frames


class PairedContextTests(unittest.TestCase):
    def test_fixtures_change_goal_without_changing_current_instruction(self):
        for skill in SKILLS:
            for family in FAMILIES:
                for seed in SEEDS:
                    a, ref_a, trace_a = context_fixture(skill, family, 0, seed)
                    b, ref_b, trace_b = context_fixture(skill, family, 1, seed)
                    self.assertEqual(a.instruction, b.instruction)
                    self.assertNotEqual(a.expected_destination, b.expected_destination)
                    self.assertNotEqual(ref_a, ref_b)
                    self.assertEqual(len(trace_a), {"C1": 1, "C3": 3, "C5": 0}[family])
                    self.assertEqual(len(trace_b), len(trace_a))
                    if family == "C5":
                        self.assertNotEqual(a.history, b.history)

    def test_frame_bundle_checks_exact_membership_and_hash(self):
        raw = b"test frame"
        entry = {"png": base64.b64encode(raw).decode(), "image_sha256": sha(raw)}
        data = {(skill, seed): entry.copy() for skill in SKILLS for seed in SEEDS}
        self.assertEqual(len(verified_frames(data)), 12)
        data[SKILLS[0], SEEDS[0]]["image_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            verified_frames(data)
        with self.assertRaises(ValueError):
            verified_frames({})

    def test_frozen_sources_reject_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "source.py"
            source.write_text("a = 1\n", encoding="utf-8")
            protocol = {"schema": 1, "seeds": list(SEEDS), "skills": list(SKILLS),
                        "families": list(FAMILIES), "sha256_lf": {"source.py": sha(b"a = 1\n")}}
            verify_protocol(root, protocol)
            source.write_text("a = 2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_protocol(root, protocol)


if __name__ == "__main__":
    unittest.main()
