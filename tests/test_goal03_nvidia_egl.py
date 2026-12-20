import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from acaa_goal03 import nvidia_egl


class NvidiaEglTests(unittest.TestCase):
    def test_pci_normalization_and_uniqueness(self):
        self.assertEqual(nvidia_egl.checked_mapping([(0, "00000000:31:00.0")]), {0: "0000:31:00.0"})
        for pairs in ([], [(0, "0000:31:00.0"), (1, "00000000:31:00.0")],
                      [(0, "0000:31:00.0"), (0, "0000:4b:00.0")], [(-1, "0000:31:00.0")]):
            with self.subTest(pairs=pairs), self.assertRaises((ValueError, RuntimeError)):
                nvidia_egl.checked_mapping(pairs)

    def test_mapping_is_cached_and_restored_even_on_error(self):
        original = lambda: {7: "old"}
        bridge = SimpleNamespace(egl_pci_devices=original)
        with patch.dict(os.environ, {nvidia_egl.VENDOR_ENV: "previous"}), \
             patch.object(nvidia_egl, "vendor_file", return_value="vendor.json"), \
             patch.object(nvidia_egl, "isolated_mapping", return_value={0: "0000:31:00.0"}) as query:
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                with nvidia_egl.nvidia_mapping(bridge):
                    self.assertEqual(os.environ[nvidia_egl.VENDOR_ENV], "vendor.json")
                    bridge.egl_pci_devices().clear()
                    self.assertEqual(bridge.egl_pci_devices(), {0: "0000:31:00.0"})
                    raise RuntimeError("test failure")
            self.assertIs(bridge.egl_pci_devices, original)
            self.assertEqual(os.environ[nvidia_egl.VENDOR_ENV], "previous")
            query.assert_called_once_with()

    def test_query_uses_separate_python_process_and_preserves_visibility(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "selected"}), \
             patch.object(nvidia_egl.subprocess, "check_output", return_value='[[0,"0000:31:00.0"]]') as run:
            self.assertEqual(nvidia_egl.isolated_mapping(), {0: "0000:31:00.0"})
        args, kwargs = run.call_args
        self.assertIn("acaa_goal03.nvidia_egl", args[0])
        self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "selected")
        self.assertEqual(kwargs["env"]["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")


if __name__ == "__main__":
    unittest.main()