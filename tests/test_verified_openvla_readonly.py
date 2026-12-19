import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from acaa_goal03 import oft_checkpoint_audit as audit
from acaa_goal03 import verified_openvla_readonly as entry
from test_oft_checkpoint_audit import make_checkpoint


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + bytes(1) + data).hexdigest()


def lock_for(root):
    files = []
    for name in sorted(audit.REQUIRED):
        data = (root / name).read_bytes()
        files.append({"name": name, "bytes": len(data),
                      "sha256": hashlib.sha256(data).hexdigest() if name in audit.PINNED_LFS_SHA256 else None,
                      "git_blob_sha1": None if name in audit.PINNED_LFS_SHA256 else git_blob(data)})
    return {"repository": audit.REPO_ID, "revision": audit.REVISION, "files": files}


class ReadonlyEntryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "checkpoint"
        self.root.mkdir()
        make_checkpoint(self.root)
        pins = {name: hashlib.sha256((self.root / name).read_bytes()).hexdigest()
                for name in audit.PINNED_LFS_SHA256}
        self.pins = patch.dict(audit.PINNED_LFS_SHA256, pins, clear=True)
        self.pins.start()
        self.addCleanup(self.pins.stop)
        self.lock = self.base / "lock.json"
        self.write_lock(lock_for(self.root))

    def write_lock(self, data):
        self.lock.write_text(json.dumps(data), encoding="utf-8")

    def test_locked_manifest_audits_without_modifying_checkpoint(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        manifest = entry.manifest_from_lock(self.root, self.lock)
        result = audit.audit(self.root, manifest)
        self.assertEqual(result["verified_files"], len(audit.REQUIRED))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_modified_git_blob_is_rejected(self):
        (self.root / "configuration_prismatic.py").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Git blob mismatch"):
            entry.manifest_from_lock(self.root, self.lock)

    def test_modified_lfs_file_is_rejected_by_streaming_audit(self):
        manifest = entry.manifest_from_lock(self.root, self.lock)
        (self.root / "tokenizer.model").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            audit.audit(self.root, manifest)

    def test_duplicate_and_wrong_revision_locks_are_rejected(self):
        lock = lock_for(self.root)
        lock["files"].append(lock["files"][0])
        self.write_lock(lock)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            entry.manifest_from_lock(self.root, self.lock)
        lock = lock_for(self.root)
        lock["revision"] = "0" * 40
        self.write_lock(lock)
        with self.assertRaisesRegex(ValueError, "Unexpected checkpoint lock"):
            entry.manifest_from_lock(self.root, self.lock)

    def test_unlisted_file_is_rejected(self):
        (self.root / "extra.py").write_text("pass", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "differs from manifest"):
            entry.manifest_from_lock(self.root, self.lock)

    def test_output_cannot_modify_or_contain_checkpoint(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        bridge = SimpleNamespace(prepare_overlay=object(), importlib=object())
        with entry.readonly_bridge(bridge):
            for destination in (self.root, self.root / "overlay", self.base):
                with self.assertRaisesRegex(ValueError, "separate"):
                    bridge.prepare_overlay(self.root, destination, self.lock)
                with self.assertRaisesRegex(ValueError, "separate"):
                    entry.require_separate_checkpoint(self.root, destination)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.root.iterdir()})

    def test_cache_environment_is_restored_even_after_failure(self):
        before = {key: os.environ.get(key) for key in entry.CACHE_KEYS}
        with patch.object(entry, "sys", SimpleNamespace(modules={})):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with entry.isolated_cache(self.base / "overlay"):
                    self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                    self.assertTrue(Path(os.environ["HF_MODULES_CACHE"]).is_relative_to(self.base / "overlay")
                                    if hasattr(Path(), "is_relative_to") else
                                    self.base / "overlay" in Path(os.environ["HF_MODULES_CACHE"]).parents)
                    raise RuntimeError("test failure")
        self.assertEqual(before, {key: os.environ.get(key) for key in entry.CACHE_KEYS})

    def test_preimported_huggingface_is_rejected(self):
        with patch.object(entry, "sys", SimpleNamespace(modules={"transformers": object()})):
            with self.assertRaisesRegex(RuntimeError, "fresh process"):
                with entry.isolated_cache(self.base / "overlay"):
                    self.fail("Must not enter")

    def test_bridge_uses_readonly_initializer_and_restores_hooks(self):
        original_init = object()
        module = SimpleNamespace(initialize_model=original_init,
                                 check_unnorm_key=lambda cfg, model: setattr(cfg, "unnorm_key", "libero_spatial_no_noops"))
        original_import = SimpleNamespace(import_module=lambda name, package=None: module)
        original_prepare = object()
        bridge = SimpleNamespace(prepare_overlay=original_prepare, importlib=original_import)
        cfg = SimpleNamespace(model_family="openvla", use_l1_regression=True, use_diffusion=False,
                              use_film=False, use_proprio=True, num_images_in_input=2,
                              load_in_8bit=False, load_in_4bit=False, task_suite_name="libero_spatial")
        result = {"model": object(), "action_head": object(), "proprio_projector": object(),
                  "processor": object(), "unnorm_key": "libero_spatial_no_noops"}
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with entry.readonly_bridge(bridge) as state:
                overlay = self.base / "overlay"
                self.assertEqual(bridge.prepare_overlay(self.root, overlay, self.lock), audit.REVISION)
                self.assertTrue(overlay.is_dir())
                with self.assertRaisesRegex(RuntimeError, "Repeated checkpoint"):
                    bridge.prepare_overlay(self.root, overlay, self.lock)
                self.assertIs(bridge.importlib.import_module(entry.UPSTREAM_EVAL), module)
                with patch.object(entry.loader, "check_upstream_platform"), \
                     patch.object(entry.loader, "check_cache_environment"), \
                     patch.object(entry.loader, "import_dependencies", return_value=object()), \
                     patch.object(entry.loader, "load_offline", return_value=result) as load:
                    components = module.initialize_model(cfg)
                    self.assertEqual(components, (result["model"], result["action_head"],
                                                  result["proprio_projector"], None, result["processor"]))
                    self.assertTrue(state["loaded"])
                    load.assert_called_once()
                    with self.assertRaisesRegex(RuntimeError, "Repeated model"):
                        module.initialize_model(cfg)
                raise RuntimeError("test failure")
        self.assertIs(bridge.prepare_overlay, original_prepare)
        self.assertIs(bridge.importlib, original_import)
        self.assertIs(module.initialize_model, original_init)

    def test_unsupported_configuration_is_rejected_before_loading(self):
        cfg = SimpleNamespace(model_family="openvla", use_l1_regression=True, use_diffusion=False,
                              use_film=False, use_proprio=True, num_images_in_input=1,
                              load_in_8bit=False, load_in_4bit=False)
        with patch.object(entry.loader, "load_offline") as load:
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                entry.initialize_readonly(cfg, {}, None)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
