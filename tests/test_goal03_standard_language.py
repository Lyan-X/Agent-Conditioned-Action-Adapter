import hashlib
import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from acaa_goal03 import standard_language as standard
from acaa_goal03.context_runtime import canonical_json_hash


def manifest():
    records = [{"task_id": t, "state_id": s, "file": "t%d_s%d.png" % (t, s),
                "instruction": "Move the object.", **{k: "a" * 64 for k in
                ("initial_state_sha256", "rgb_sha256", "image_sha256", "bddl_sha256")}}
               for t, s in standard.STANDARD_KEYS]
    return {"schema": "goal03-standard-capture-v1", "libero_commit": standard.LIBERO_COMMIT,
            "suite": "libero_spatial", "stabilization_steps": 10, "orientation": "rotate180",
            "records": records}


class StandardTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required")
    def test_reader_stops_at_two_rows(self):
        first = struct.pack("<184d", *range(184))
        encoded = first.decode("latin1").encode("utf8")
        payload = encoded + b"\xff" * (50 * 92 * 8 - len(first))
        header = b"h" * 188
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "states.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("archive/data.pkl", header + b"X" + struct.pack("<I", len(payload)) + payload)
            with patch.object(standard, "HEADER_SHA256", hashlib.sha256(header).hexdigest()):
                rows = standard.read_standard_pair(path)
            self.assertEqual(rows.shape, (2, 92))
            self.assertEqual(float(rows[1, 91]), 183.0)
            with self.assertRaises(ValueError):
                standard.read_standard_pair(path)

    def test_capture_validation(self):
        m = manifest()
        self.assertEqual(len(standard.validate_capture(m)), 20)
        m["records"][0]["file"] = "../other.png"
        with self.assertRaises(ValueError):
            standard.validate_capture(m)
        m = manifest()
        m["records"][0] = m["records"][1]
        with self.assertRaises(ValueError):
            standard.validate_capture(m)

    def test_generation_join_preserves_failure(self):
        m = manifest()
        rows = [{"record_type": "generation", "task_id": r["task_id"], "state_id": r["state_id"],
                 "arm": "G", "case": standard.case_for(r).key,
                 "capture_sha256": canonical_json_hash(m), "image_sha256": r["image_sha256"],
                 "initial_state_sha256": r["initial_state_sha256"], "status": "parse_error",
                 "final_text": ""} for r in m["records"]]
        self.assertEqual(len(standard.index_generations(rows, m)), 20)
        with self.assertRaises(ValueError):
            standard.index_generations(rows + [rows[0]], m)
        rows[0]["image_sha256"] = "b" * 64
        with self.assertRaises(ValueError):
            standard.index_generations(rows, m)
