import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_audit_export import audit


class ExportAuditTests(unittest.TestCase):
    def test_distinguishes_reuse_and_duplicate_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            records = b"".join((json.dumps({"run_id": name, "record": {}}) + "\n").encode()
                               for name in ("a", "b", "c", "d"))
            (p / "records").write_bytes(records)
            (p / "traces.gz").write_bytes(gzip.compress(b""))
            sha = lambda x: hashlib.sha256(x).hexdigest()
            def item(kind, report_sha, **extra):
                return {"kind": kind, "records": 1, "trace_records": 0, "report_sha256": report_sha,
                        "report": {"run": {"task": 0, **extra}}}
            index = {"records_sha256": sha(records), "traces_sha256": sha(b""), "runs": {
                "a": item("episodes", "original"),
                "b": item("episodes", "copy", source_report_sha256="original"),
                "c": item("episodes", "materialized", trajectory_reuse="yes"),
                "d": item("physical_rollouts", "physical")}}
            (p / "index").write_text(json.dumps(index))
            (p / "resources").write_text(json.dumps({"records": [{"measurements": {"exit_code": 0, "wall_seconds": 2}}]}))
            result = audit(p / "index", p / "records", p / "traces.gz", p / "resources")
            for kind in ("direct_episode_rollouts", "duplicate_source_records", "materialized_assignment_scores", "physical_choice_rollouts"):
                self.assertEqual(result["counts"][kind], 1)
            (p / "records").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                audit(p / "index", p / "records", p / "traces.gz", p / "resources")


if __name__ == "__main__":
    unittest.main()
