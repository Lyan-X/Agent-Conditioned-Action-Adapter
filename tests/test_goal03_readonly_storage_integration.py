"""Exercise the read-only OpenVLA launch chain without GPU or server access."""
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from acaa_goal03 import openvla_bridge as bridge
from acaa_goal03 import openvla_bridge_guarded as guard
from acaa_goal03 import verified_openvla_readonly as entry


class ReadonlyStorageIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.project = self.base / "project"
        self.project.mkdir()
        self.checkpoint = self.project / "checkpoint"
        self.checkpoint.mkdir()
        self.overlay = self.project / "overlay"
        self.output = self.project / "output.jsonl"
        self.argv = [
            "run", "--execute", "--arm", "B0",
            "--upstream", str(self.base / "upstream"),
            "--transformers-source", str(self.base / "transformers"),
            "--libero-source", str(self.base / "libero"),
            "--checkpoint", str(self.checkpoint), "--lock", str(self.base / "lock.json"),
            "--overlay", str(self.overlay), "--output", str(self.output),
            "--project-root", str(self.project), "--peer-project-root", str(self.base / "peer"),
            "--reserved-bytes", "0", "--gpu-index", "0", "--egl-index", "0",
        ]

    def test_real_launch_chain_rejects_storage_before_overlay(self):
        original = bridge.check_storage
        with patch.object(sys, "argv", self.argv[:]), \
             patch.object(entry, "isolated_cache", return_value=nullcontext()), \
             patch.object(bridge, "preflight_gpu") as gpu, \
             patch.object(guard, "check_storage", side_effect=RuntimeError("storage gate")) as storage, \
             patch.object(bridge, "prepare_overlay") as prepare:
            with self.assertRaisesRegex(RuntimeError, "storage gate"):
                entry.main()
            gpu.assert_called_once_with(0, 0, [])
            storage.assert_called_once()
            prepare.assert_not_called()
            self.assertIs(bridge.check_storage, original)
        self.assertFalse(self.overlay.exists())
        self.assertFalse(self.output.exists())

    def test_busy_gpu_stops_before_storage_or_writes(self):
        with patch.object(sys, "argv", self.argv[:]), \
             patch.object(bridge, "preflight_gpu", side_effect=RuntimeError("busy")), \
             patch.object(guard, "check_storage") as storage:
            with self.assertRaisesRegex(RuntimeError, "busy"):
                entry.main()
            storage.assert_not_called()
        self.assertFalse(self.overlay.exists())
        self.assertFalse(self.output.exists())

    def test_execution_requires_explicit_flag(self):
        with patch.object(sys, "argv", [a for a in self.argv if a != "--execute"]), \
             patch.object(bridge, "preflight_gpu") as gpu:
            with self.assertRaisesRegex(ValueError, "Explicit execution"):
                entry.main()
            gpu.assert_not_called()


if __name__ == "__main__":
    unittest.main()
