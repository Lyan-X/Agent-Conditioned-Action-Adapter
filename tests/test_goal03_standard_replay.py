import importlib.util
import unittest

from acaa_goal03.standard_language import digest
from acaa_goal03.standard_replay import MatchingTraceEnv, generation_text, matches_bddl


class ReplayTests(unittest.TestCase):
    def test_generation_failure_and_unedited_text(self):
        self.assertIsNone(generation_text({"status": "parse_error", "final_text": "bad"}))
        self.assertEqual(generation_text({"status": "completed", "final_text": "  move  "}), "  move  ")

    def test_bddl_line_endings(self):
        lf = b"(a)\n(b)\n"
        crlf = lf.replace(b"\n", b"\r\n")
        self.assertTrue(matches_bddl(lf, digest(crlf)))
        self.assertTrue(matches_bddl(crlf, digest(lf)))
        self.assertFalse(matches_bddl(lf, digest(b"different")))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_stabilized_rgb_guard(self):
        import numpy as np
        rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        class Env:
            def set_init_state(self, state):
                return {}
            def step(self, action):
                return {"agentview_image": rgb}, 0, False, {}
        expected = digest(rgb[::-1, ::-1].tobytes())
        env = MatchingTraceEnv(Env(), expected)
        env.set_init_state(None)
        for _ in range(10):
            env.step([0] * 7)
        bad = MatchingTraceEnv(Env(), "0" * 64)
        bad.set_init_state(None)
        for _ in range(9):
            bad.step([0] * 7)
        with self.assertRaises(ValueError):
            bad.step([0] * 7)

    def test_frozen_arm_identity(self):
        import json
        from pathlib import Path
        from acaa_goal03.standard_replay import checked_generations
        base = Path(__file__).resolve().parents[1] / "research" / "goal03_language"
        capture = json.loads((base / "figures/standard_capture_001/capture.json").read_text(encoding="utf8"))
        records = [json.loads(line) for line in (base / "runs/g03_20261219_standard_s2_gplus_001.jsonl").read_text(encoding="utf8").splitlines()]
        self.assertEqual(len(checked_generations(records, capture, "G+")), 20)
        with self.assertRaises(ValueError):
            checked_generations(records, capture, "G")
