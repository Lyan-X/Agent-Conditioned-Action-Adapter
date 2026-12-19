import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from acaa_goal03 import oft_checkpoint_audit as audit


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def manifest_for(root):
    return {
        "repo_id": audit.REPO_ID,
        "revision": audit.REVISION,
        "files": {
            name: {"size": (root / name).stat().st_size,
                   "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
            for name in audit.REQUIRED
        },
    }


def make_checkpoint(root):
    for name in audit.REQUIRED:
        (root / name).write_bytes(b"fixture")
    write_json(root / "config.json", {
        "model_type": "openvla",
        "auto_map": {"AutoConfig": "configuration_prismatic.OpenVLAConfig",
                     "AutoModelForVision2Seq": "modeling_prismatic.OpenVLAForActionPrediction"},
    })
    write_json(root / "processor_config.json", {
        "auto_map": {"AutoProcessor": "processing_prismatic.PrismaticProcessor"},
    })
    write_json(root / "tokenizer_config.json", {
        "auto_map": {"AutoProcessor": "processing_prismatic.PrismaticProcessor"},
    })
    write_json(root / "preprocessor_config.json", {
        "auto_map": {"AutoImageProcessor": "processing_prismatic.PrismaticImageProcessor",
                     "AutoProcessor": "processing_prismatic.PrismaticProcessor"},
    })
    stats = {}
    for suite in audit.SUITES:
        stats[suite + "_no_noops"] = {
            field: {"q01": [0] * dim, "q99": [1] * dim, "mask": [True] * dim}
            for field, dim in (("action", 7), ("proprio", 8))
        }
    write_json(root / "dataset_statistics.json", stats)
    index = {}
    for i, name in enumerate(audit.SHARDS):
        tensor_name = "tensor_" + str(i)
        header = json.dumps({tensor_name: {"dtype": "BF16", "shape": [1],
                                           "data_offsets": [0, 2]}}).encode()
        header += b" " * (-len(header) % 8)
        (root / name).write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0")
        index[tensor_name] = name
    write_json(root / "model.safetensors.index.json", {"weight_map": index})


class CheckpointAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        make_checkpoint(self.root)
        fixture_pins = {
            name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
            for name in audit.PINNED_LFS_SHA256
        }
        self.pins = patch.dict(audit.PINNED_LFS_SHA256, fixture_pins, clear=True)
        self.pins.start()
        self.addCleanup(self.pins.stop)

    def test_complete_and_read_only(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        result = audit.audit(self.root, manifest_for(self.root))
        after = {p.name: p.read_bytes() for p in self.root.iterdir()}
        self.assertEqual(before, after)
        self.assertEqual(result["verified_tensors"], 4)
        self.assertFalse(result["model_loaded"])
        self.assertEqual(result["verified_files"], len(audit.REQUIRED))

    def test_pinned_revision_is_required(self):
        manifest = manifest_for(self.root)
        manifest["revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "pinned"):
            audit.audit(self.root, manifest)

    def test_same_size_tamper_is_rejected(self):
        manifest = manifest_for(self.root)
        (self.root / "tokenizer.model").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.audit(self.root, manifest)

    def test_manifest_cannot_replace_pinned_weight_hash(self):
        manifest = manifest_for(self.root)
        manifest["files"][audit.SHARDS[0]]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Pinned weight hash mismatch"):
            audit.audit(self.root, manifest)

    def test_external_custom_code_mapping_is_rejected(self):
        path = self.root / "processor_config.json"
        write_json(path, {"auto_map": {"AutoProcessor": "other/repo--module.Processor"}})
        with self.assertRaisesRegex(ValueError, "custom-code mapping"):
            audit.audit(self.root, manifest_for(self.root))

    def test_unlisted_checkpoint_files_are_rejected(self):
        manifest = manifest_for(self.root)
        (self.root / "generation_config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            audit.audit(self.root, manifest)

    def test_tokenizer_custom_code_mapping_is_rejected(self):
        write_json(self.root / "tokenizer_config.json", {
            "auto_map": {"AutoProcessor": "other/repo--module.Processor"},
        })
        with self.assertRaisesRegex(ValueError, "custom-code mapping"):
            audit.audit(self.root, manifest_for(self.root))

    def test_declared_official_auxiliary_files_are_checked(self):
        auxiliary = self.root / "lora_adapter" / "adapter_config.json"
        auxiliary.parent.mkdir()
        auxiliary.write_bytes(b"fixture")
        manifest = manifest_for(self.root)
        manifest["files"]["lora_adapter/adapter_config.json"] = {
            "size": 7, "sha256": hashlib.sha256(b"fixture").hexdigest()}
        self.assertEqual(audit.audit(self.root, manifest)["verified_files"], len(audit.REQUIRED) + 1)
        auxiliary.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.audit(self.root, manifest)

    def test_unlisted_auxiliary_files_are_rejected(self):
        manifest = manifest_for(self.root)
        auxiliary = self.root / "lora_adapter" / "unexpected.py"
        auxiliary.parent.mkdir()
        auxiliary.write_text("pass", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            audit.audit(self.root, manifest)

    def test_path_traversal_is_rejected(self):
        manifest = manifest_for(self.root)
        manifest["files"]["../outside"] = {"size": 0, "sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "filename"):
            audit.audit(self.root, manifest)

    def test_index_must_match_shard_headers(self):
        path = self.root / "model.safetensors.index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        index["weight_map"]["tensor_0"] = audit.SHARDS[1]
        index["weight_map"]["tensor_extra"] = audit.SHARDS[0]
        write_json(path, index)
        with self.assertRaisesRegex(ValueError, "index does not match"):
            audit.audit(self.root, manifest_for(self.root))

    def test_bad_tensor_offsets_are_rejected(self):
        path = self.root / audit.SHARDS[0]
        header = json.dumps({"tensor_0": {"dtype": "BF16", "shape": [1],
                                          "data_offsets": [0, 3]}}).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header + b"\0\0")
        audit.PINNED_LFS_SHA256[audit.SHARDS[0]] = hashlib.sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "offset"):
            audit.audit(self.root, manifest_for(self.root))

    def test_wrong_proprio_dimension_is_rejected(self):
        path = self.root / "dataset_statistics.json"
        stats = json.loads(path.read_text(encoding="utf-8"))
        stats["libero_spatial_no_noops"]["proprio"]["q99"] = [1] * 7
        write_json(path, stats)
        with self.assertRaisesRegex(ValueError, "Invalid statistics"):
            audit.audit(self.root, manifest_for(self.root))

    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit.parse_json('{"a": 1, "a": 2}')

    def test_runtime_constants_must_match_libero(self):
        constants = SimpleNamespace(NUM_ACTIONS_CHUNK=8, ACTION_DIM=7, PROPRIO_DIM=8,
                                    ACTION_PROPRIO_NORMALIZATION_TYPE="bounds_q99")
        audit.validate_libero_constants(constants)
        constants.NUM_ACTIONS_CHUNK = 5
        constants.PROPRIO_DIM = 7
        with self.assertRaisesRegex(ValueError, "runtime constants"):
            audit.validate_libero_constants(constants)

    def test_external_symlink_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as other:
            target = Path(other) / "external"
            target.write_bytes(b"fixture")
            manifest = manifest_for(self.root)
            link = self.root / "tokenizer.model"
            link.unlink()
            try:
                link.symlink_to(target)
            except OSError:
                self.skipTest("Symlinks are unavailable")
            with self.assertRaisesRegex(ValueError, "Linked or non-regular"):
                audit.audit(self.root, manifest)


if __name__ == "__main__":
    unittest.main()
