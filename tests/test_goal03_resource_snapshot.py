import hashlib
import json
from pathlib import Path
import unittest

from scripts.audit_goal03_resources import budget

DATA = Path(__file__).resolve().parents[1] / "research/goal03_language"


class ResourceSnapshotTests(unittest.TestCase):
    def test_snapshot_budget_and_lock(self):
        r = json.loads((DATA / "RESOURCE_CHECK_007.json").read_bytes())
        lock_bytes = (DATA / "openvla_model_lock.json").read_bytes()
        lock = json.loads(lock_bytes)
        self.assertEqual(r["model_lock_sha256"], hashlib.sha256(lock_bytes).hexdigest())
        b = r["budget"]
        self.assertEqual(b, budget(r["own_bytes"], r["peer_bytes"],
                                   b["reservation_assumption_bytes"], sum(f["bytes"] for f in lock["files"])))
        self.assertEqual(len({g["index"] for g in r["gpus"]}), len(r["gpus"]))
        self.assertNotIn("relative_path", str(r["inventory"]))

    def test_negative_sizes_rejected(self):
        with self.assertRaises(ValueError):
            budget(0, -1, 0, 0)


if __name__ == "__main__":
    unittest.main()
