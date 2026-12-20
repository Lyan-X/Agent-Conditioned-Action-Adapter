import gzip
import json
import unittest

from acaa_goal03.context_evidence import export_context, sanitize_context_row


class ContextEvidenceTests(unittest.TestCase):
    def test_s2_preserves_generation_and_removes_machine_metadata(self):
        rows = [{"record_type": "session", "gpu": {"name": "RTX 4090", "uuid": "GPU-secret"},
                 "storage_preflight": {"budget_ok": True, "shared_reserve_ok": True, "peer_bytes": 9}},
                {"record_type": "generation", "final_text": "Move the bowl.", "generated": [{"text": "ok"}]}]
        data, manifest = export_context(("\n".join(map(json.dumps, rows)) + "\n").encode(), "s2")
        text = gzip.decompress(data).decode()
        self.assertIn("Move the bowl.", text)
        self.assertNotIn("GPU-secret", text)
        self.assertNotIn("peer_bytes", text)
        self.assertEqual(manifest["rows"], 2)

    def test_s1_redacts_errors_and_preserves_numeric_telemetry(self):
        row = {"type": "context_episode", "error": "RuntimeError('/data/private')",
               "trace": [{"action": [1, 2], "telemetry_error": "ValueError('/home/private')"}]}
        clean = sanitize_context_row(row, "s1")
        self.assertEqual(clean["trace"][0]["action"], [1, 2])
        self.assertEqual(clean["error_type"], "RuntimeError")
        self.assertNotIn("private", json.dumps(clean))
        self.assertIn("telemetry_error_redacted", clean["trace"][0])

    def test_unknown_fields_and_private_generated_text_fail(self):
        with self.assertRaises(ValueError):
            sanitize_context_row({"record_type": "generation", "unexpected": 1}, "s2")
        with self.assertRaises(ValueError):
            sanitize_context_row({"record_type": "generation", "final_text": "/data/private"}, "s2")


if __name__ == "__main__":
    unittest.main()