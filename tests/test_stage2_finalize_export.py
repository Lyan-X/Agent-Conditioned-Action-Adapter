import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_finalize_export import resource_report, sources


class Stage2FinalizeExportTests(unittest.TestCase):
    def test_incomplete_matrix_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "Missing completed run"):
                sources(Path(folder))

    def test_resources_accept_only_public_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            logs = root / "stage2_aux_test_001_logs"
            logs.mkdir()
            path = logs / "job_001.resource.json"
            record = {"gpu": "RTX 4090", "sample_count": 2, "peak_device_memory_mib": 17,
                      "peak_utilization_pct": 0, "peak_power_w": 20,
                      "disk_free_change_bytes": 0, "wall_seconds": 1, "exit_code": 0}
            path.write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(resource_report(root)["records"][0]["measurements"], record)
            path.write_text(json.dumps({**record, "command": "private"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected public resource fields"):
                resource_report(root)


if __name__ == "__main__":
    unittest.main()
