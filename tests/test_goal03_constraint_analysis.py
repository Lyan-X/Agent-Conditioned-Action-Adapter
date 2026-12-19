import json
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_goal03_constraint_s2 as analysis


def fixture():
    raw = analysis.PROTOCOL.read_bytes()
    rows = [{"record_type": "session", "protocol_sha256": analysis.sha(raw),
             "model_revision": analysis.fast_rua.MODEL_REVISION, "model_sha256": analysis.fast_rua.MODEL_SHA256,
             "fixture_sha256": analysis.canonical_json_hash(analysis.build()),
             "dtype": "bfloat16", "decoding": "greedy", "python_write_guard": True}]
    for seed in analysis.DEV_SEEDS:
        for family in analysis.FAMILIES:
            for case in analysis.make_pair(family, seed):
                for arm in analysis.ARMS:
                    row = {"record_type": "generation", "seed": seed, "family": family,
                           "variant": case["variant"], "arm": arm, "status": "completed",
                           "final_text": "", "tools": [],
                           "case_sha256": analysis.canonical_json_hash(case),
                           "prompt_sha256": analysis.canonical_json_hash(analysis.messages_for(case, arm))}
                    row["lexical_screen"] = analysis.lexical_screen(case, row)
                    rows.append(row)
    return rows, raw


class ConstraintAnalysisTests(unittest.TestCase):
    def test_fixed_coverage_and_identity(self):
        rows, protocol = fixture()
        result = analysis.analyze(rows, protocol)
        self.assertEqual(result["generations"], 32)
        self.assertEqual(result["groups"]["C7"]["pairs"], 8)
        rows.pop()
        with self.assertRaises(ValueError):
            analysis.analyze(rows, protocol)

    def test_duplicate_and_changed_prompt_rejected(self):
        for kind in ("duplicate", "prompt", "screen"):
            rows, protocol = fixture()
            if kind == "duplicate":
                rows.append(rows[-1])
            elif kind == "prompt":
                rows[1]["prompt_sha256"] = "invalid"
            else:
                rows[1]["lexical_screen"]["joint_lexical"] = True
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                analysis.analyze(rows, protocol)


if __name__ == "__main__":
    unittest.main()
