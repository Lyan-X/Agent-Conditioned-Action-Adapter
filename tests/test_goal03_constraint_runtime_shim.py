import sys
import tempfile
import unittest

from acaa_goal03 import constraint_runtime_shim as shim


class ConstraintRuntimeShimTests(unittest.TestCase):
    def test_only_distributed_jit_is_disabled(self):
        original = tempfile.TemporaryDirectory
        try:
            shim.install()
            scope = {"__name__": shim.TARGET, "tempfile": tempfile}
            exec("directory = tempfile.TemporaryDirectory()", scope)
            directory = scope["directory"]
            self.assertEqual(directory.name, shim.DISABLED_PATH)
            self.assertTrue(directory._goal03_disabled)
            directory.cleanup()
        finally:
            tempfile.TemporaryDirectory = original

    def test_existing_sentinel_is_rejected(self):
        from unittest.mock import patch
        original = tempfile.TemporaryDirectory
        try:
            shim.install()
            scope = {"__name__": shim.TARGET, "tempfile": tempfile}
            with patch.object(shim.os.path, "lexists", return_value=True):
                with self.assertRaises(RuntimeError):
                    exec("tempfile.TemporaryDirectory()", scope)
        finally:
            tempfile.TemporaryDirectory = original
