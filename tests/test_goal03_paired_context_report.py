"""Synthetic tests for paired reporting. No simulator or model is used."""
import json
from pathlib import Path
import tempfile
import unittest

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.paired_context_report import clean_trace, queue, summarize


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


class PairedContextReportTests(unittest.TestCase):
    def test_clean_requires_exact_tools_and_submission(self):
        _, _, expected = context_fixture("pick", "C3", 0, SEEDS[0])
        submission = {"name": "submit_instruction", "kind": "submission",
                      "result": {"accepted": True}, "error": None}
        row = {"status": "completed", "tools": [dict(t, error=None) for t in expected] + [submission]}
        self.assertTrue(clean_trace(row, expected))
        row["tools"][0]["error"] = "bad"
        self.assertFalse(clean_trace(row, expected))
        row["tools"][0]["error"] = None
        row["tools"][0]["arguments"] = {"order_id": "wrong"}
        self.assertFalse(clean_trace(row, expected))

    def test_full_matrix_and_corrupt_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cap = root / "capture"
            cap.mkdir()
            capture_rows = [{"type": "session"}]
            physical = [{"type": "session"}]
            s2 = [{"record_type": "session"}]
            for skill in SKILLS:
                for seed in SEEDS:
                    png = (skill + str(seed)).encode()
                    name = skill + str(seed) + ".png"
                    (cap / name).write_bytes(png)
                    variants = [{"status": "captured", "image_file": name,
                                 "image_sha256": sha(png), "rgb_sha256": sha(png)} for _ in (0, 1)]
                    capture_rows.append({"skill": skill, "seed": seed, "pair_valid": True, "variants": variants})
                    for variant in (0, 1):
                        physical.append({"skill": skill, "seed": seed, "variant": variant, "success": True,
                                         "status": "completed", "termination": "correct", "seconds": 1, "cpu_seconds": 1})
                        for family in FAMILIES:
                            case, ref, trace = context_fixture(skill, family, variant, seed)
                            for arm in ("G", "G+"):
                                tools = [dict(t, error=None) for t in trace]
                                tools.append({"name": "submit_instruction", "kind": "submission",
                                              "result": {"accepted": True}, "error": None})
                                s2.append({"skill": skill, "seed": seed, "family": family, "variant": variant,
                                           "arm": arm, "reference": ref, "final_text": ref, "legal_lookups": trace,
                                           "image_sha256": sha(png), "status": "completed", "tools": tools,
                                           "generated": [], "model_seconds": 1, "tool_seconds": 0})
            write_rows(cap / "capture.jsonl", capture_rows)
            physical[0]["capture_sha256"] = sha((cap / "capture.jsonl").read_bytes())
            write_rows(root / "physical.jsonl", physical)
            write_rows(root / "s2.jsonl", s2)
            labels = {"source_sha256": sha((root / "s2.jsonl").read_bytes()),
                      "items": {k: {"label": "P", "reason": "Exact reference"} for k in queue(s2)}}
            (root / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
            result = summarize(cap, root / "physical.jsonl", root / "s2.jsonl", root / "labels.json")
            self.assertEqual(result["s2"]["G"]["complete_and_clean"], 72)
            self.assertEqual(result["paired_semantic_success"], {"G": 36, "G+": 36})
            self.assertEqual(result["physical"]["pick"]["paired_success"], 4)
            labels["source_sha256"] = "wrong"
            (root / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
            with self.assertRaises(ValueError):
                summarize(cap, root / "physical.jsonl", root / "s2.jsonl", root / "labels.json")


if __name__ == "__main__":
    unittest.main()
