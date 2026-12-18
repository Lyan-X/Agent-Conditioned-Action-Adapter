import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from acaa_goal03.oft_assets import REPOSITORY, REVISION, verify
from acaa_goal03.oft_components import COMPONENTS, records_for, verify_file
from acaa_goal03.oft_preprocess import prompt

DATA = Path(__file__).resolve().parents[1] / "research/goal03_language"


class OFTAuditTests(unittest.TestCase):
    def test_locked_asset_integrity(self):
        data = b"processor test"
        sha = hashlib.sha256(data).hexdigest()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        for record in ({"name": "x", "bytes": len(data), "sha256": sha},
                       {"name": "x", "bytes": len(data), "git_blob_sha1": blob}):
            self.assertEqual(verify(data, record), sha)
            with self.assertRaises(ValueError):
                verify(data + b"!", record)
            with self.assertRaises(ValueError):
                verify(b"x" * len(data), record)

    def test_component_allowlist_and_streaming_integrity(self):
        lock = json.loads((DATA / "openvla_model_lock.json").read_text(encoding="utf-8"))
        self.assertEqual(tuple(r["name"] for r in records_for(lock)), COMPONENTS)
        with self.assertRaises(ValueError):
            records_for(dict(lock, revision="other"))
        with self.assertRaises(ValueError):
            records_for(dict(lock, files=[]))
        data = b"component"
        record = {"name": "test", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test"
            path.write_bytes(data)
            self.assertEqual(verify_file(path, record), record["sha256"])
            path.write_bytes(data + b"!")
            with self.assertRaises(ValueError):
                verify_file(path, record)

    def test_prompt_and_processor_records(self):
        self.assertEqual(prompt("Put Cup"), "In: What action should the robot take to put cup?\nOut:")
        summary = json.loads((DATA / "OFT_PROCESSOR_AUDIT.json").read_text(encoding="utf-8"))
        path = DATA / "runs/g03_20261218_oft_processor_audit_001.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        counts = {}
        paired = 0
        for row in rows:
            group = row["group"]
            counts.setdefault(group, {"processed": 0, "no_text": 0})
            if row["type"] == "skipped":
                counts[group]["no_text"] += 1
                continue
            counts[group]["processed"] += 1
            self.assertEqual(len(row["input_ids"]), len(row["attention_mask"]))
            self.assertTrue(all(row["attention_mask"]))
            self.assertEqual(row["pixel_shape"], [1, 6, 224, 224])
            self.assertEqual(row["prompt"], prompt(row["task_text"]))
            self.assertTrue(row["token_audit"][0]["matches_untruncated_text"])
            paired += row["wrapped_equals_raw"] is True
        self.assertEqual(paired, summary["wrapped_raw_equal_pairs"])
        self.assertEqual(paired, 40)
        for group, count in counts.items():
            for field, value in count.items():
                self.assertEqual(value, summary["counts"][group].get(field, 0))

    def test_component_and_synthetic_scope(self):
        lock = json.loads((DATA / "openvla_model_lock.json").read_text(encoding="utf-8"))
        real = json.loads((DATA / "OFT_COMPONENT_AUDIT.json").read_text(encoding="utf-8"))
        synthetic = json.loads((DATA / "OFT_SYNTHETIC_INTEGRATION.json").read_text(encoding="utf-8"))
        self.assertEqual((real["repository"], real["revision"]), (REPOSITORY, REVISION))
        self.assertEqual(real["component_sha256"], {r["name"]: r["sha256"] for r in records_for(lock)})
        self.assertTrue(real["strict_load"] and real["finite"] and real["repeat_equal"])
        self.assertEqual(real["head_output_shape"], [1, 8, 7])
        self.assertEqual(len(real["suite_statistics"]), 4)
        self.assertFalse(real["backbone_forward"])
        self.assertFalse(synthetic["backbone_pretrained"])
        self.assertTrue(synthetic["raw_wrapper_equal"] and synthetic["finite"])
        self.assertEqual(synthetic["action_shape"], [8, 7])
        self.assertEqual(real["closed_loop_episodes"] + synthetic["closed_loop_episodes"], 0)


if __name__ == "__main__":
    unittest.main()
