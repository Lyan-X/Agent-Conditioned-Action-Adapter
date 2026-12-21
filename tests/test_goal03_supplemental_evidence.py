import gzip
import json
from pathlib import Path
import tempfile
import unittest

from acaa_goal03 import standard_evidence as standard
from acaa_goal03 import supplemental_evidence as extra


class SupplementalEvidenceTests(unittest.TestCase):
    def test_drawer_export_preserves_numeric_trace_and_checks_hash(self):
        row = {"type": "drawer_episode", "variant": 0, "arm": "F", "text": "open the middle drawer",
               "status": "completed", "success": True, "trace": [{"action": [0.0] * 7,
               "eef_position": [1.0, 2.0, 3.0], "done": True}]}
        raw = (json.dumps(row) + "\n").encode()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "runs").mkdir()
            path = root / "runs/openvla_drawer_context_001"
            extra.write_extra(raw, "drawer", path.with_suffix(".jsonl.gz"), path.with_suffix(".manifest.json"))
            rows, _ = extra.read_extra(root, path.name, "drawer")
            self.assertEqual(rows, [row])
            path.with_suffix(".jsonl.gz").write_bytes(gzip.compress(b"{}"))
            with self.assertRaises(ValueError):
                extra.read_extra(root, path.name, "drawer")

    def test_reject_private_and_unknown_fields(self):
        with self.assertRaises(ValueError):
            extra.sanitize_extra({"type": "drawer_episode", "text": "/data/secret"}, "drawer")
        with self.assertRaises(ValueError):
            extra.sanitize_extra({"type": "drawer_episode", "unknown": True}, "drawer")

    def test_timing_generation_can_omit_record_type(self):
        generation = {"status": "parse_error", "final_text": "", "generated": [], "tools": []}
        row = {"type": "timing", "layout": "x", "family": "C1", "variant": 0, "prompt": "G",
               "generation": generation, "s2_wall_seconds": 1.0, "s1_first_call_seconds": None,
               "first_action_seconds": None, "pipeline_seconds": 1.0,
               "prior_text_matches": False, "success": False, "failure": "upstream_no_text"}
        self.assertEqual(extra.sanitize_extra(row, "timing")["generation"], generation)

    def test_standard_s2_fields_are_preserved(self):
        row = {"record_type": "generation", "task_id": 1, "state_id": 0, "capture_sha256": "a" * 64,
               "initial_state_sha256": "b" * 64, "status": "completed", "final_text": "open drawer"}
        self.assertEqual(standard.sanitize(row, "s2"), row)

    def test_standard_session_removes_machine_metadata(self):
        row = {"type": "session", "arm": "G+", "model_revision": "test", "source": "test",
               "unnorm_key": "libero_spatial", "capture_sha256": "a" * 64,
               "gpu": {"name": "RTX 4090", "uuid": "private"},
               "storage_preflight": {"budget_ok": True, "shared_reserve_ok": True}}
        clean = standard.sanitize(row, "s1")
        self.assertNotIn("gpu", clean)
        self.assertEqual(clean["runtime"]["gpu_class"], "RTX 4090")


if __name__ == "__main__":
    unittest.main()
