import json
from pathlib import Path
import tempfile
import unittest

from acaa_goal03.native_evidence import export_bytes, sanitize_row, write_export

PRIVATE_PATH = "/" + "data/private/file"


class NativeEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.session = {"type": "session", "arm": "B0", "suite": "libero_spatial",
            "gpu": {"name": "NVIDIA GeForce RTX 4090", "uuid": "GPU-private"},
            "storage_preflight": {"budget_ok": True, "shared_reserve_ok": True, "peer_bytes": 123}}
        self.episode = {"type": "episode", "arm": "B0", "status": "error", "success": False,
                        "error": "RuntimeError(" + PRIVATE_PATH + ")", "trace": [{"action": [1, 2]}]}

    def test_preserves_trace_and_redacts_private_metadata(self):
        raw = ("\n".join(map(json.dumps, (self.session, self.episode))) + "\n").encode()
        data, manifest = export_bytes(raw)
        rows = [json.loads(s) for s in data.splitlines()]
        self.assertEqual(rows[1]["trace"], self.episode["trace"])
        self.assertEqual(rows[1]["error_type"], "RuntimeError")
        self.assertNotIn(b"private", data)
        self.assertNotIn(b"peer_bytes", data)
        self.assertNotIn(b"GPU-private", data)
        self.assertEqual(manifest["episodes"], 1)
        self.assertEqual(rows[0]["runtime"]["gpu_class"], "RTX 4090")

    def test_unknown_fields_and_sensitive_text_fail_closed(self):
        with self.assertRaises(ValueError):
            sanitize_row(dict(self.episode, unexpected="value"))
        with self.assertRaises(ValueError):
            sanitize_row(dict(self.episode, text=PRIVATE_PATH))
        with self.assertRaises(ValueError):
            export_bytes(b'{"type":"episode"}\n')

    def test_private_paths_and_tokens_are_rejected(self):
        for text in ("C:" + chr(92) + "Users" + chr(92) + "person", "/home/person", "hf_" + "a" * 25):
            with self.subTest(text=text), self.assertRaises(ValueError):
                sanitize_row(dict(self.episode, text=text))

    def test_writes_exclusively(self):
        raw = (json.dumps(self.session) + "\n").encode()
        with tempfile.TemporaryDirectory() as d:
            output, manifest = Path(d) / "public.jsonl", Path(d) / "manifest.json"
            write_export(raw, output, manifest)
            with self.assertRaises(FileExistsError):
                write_export(raw, output, manifest)
            self.assertEqual(json.loads(manifest.read_text())["rows"], 1)


if __name__ == "__main__":
    unittest.main()