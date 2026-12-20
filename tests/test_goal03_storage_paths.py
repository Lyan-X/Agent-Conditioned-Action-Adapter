import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from acaa_goal03 import openvla_bridge_guarded as guard


class StoragePathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name) / "data"
        self.personal = self.data / "personal"
        self.own = self.personal / "own"
        self.peer = self.personal / "peer"
        self.own.mkdir(parents=True)
        self.peer.mkdir()
        self.path_patch = patch.object(guard, "Path", side_effect=lambda p:
                                       self.data if p == "/data" else Path(p))
        self.path_patch.start()
        self.addCleanup(self.path_patch.stop)
        self.env_patch = patch.dict(os.environ, {"ACAA_PERSONAL_ROOT": str(self.personal)})
        self.env_patch.start()
        self.addCleanup(self.env_patch.stop)

    def test_live_gate_uses_shared_device_and_only_directory_totals(self):
        with patch.object(guard.subprocess, "check_output", return_value="100\tpath\n") as du, \
             patch.object(guard.shutil, "disk_usage", return_value=SimpleNamespace(
                 free=60 * guard.GIB)) as disk:
            result = guard.check_storage(self.own, self.peer, 1, 2)
        self.assertTrue(result["budget_ok"])
        self.assertTrue(result["shared_reserve_ok"])
        self.assertEqual(du.call_count, 2)
        self.assertEqual(du.call_args_list[0].args[0], ["du", "-sb", "--", str(self.own)])
        disk.assert_called_once_with("/data")

    def test_overlapping_roots_fail_before_du(self):
        with patch.object(guard.subprocess, "check_output") as du:
            with self.assertRaises(ValueError):
                guard.check_storage(self.own, self.own, 0, 0)
            du.assert_not_called()

    def test_outside_personal_root_is_rejected(self):
        with self.assertRaises(ValueError):
            guard.check_storage(self.own, self.data, 0, 0)

    def test_low_shared_space_fails_even_with_budget(self):
        with patch.object(guard.subprocess, "check_output", return_value="100\tpath\n"), \
             patch.object(guard.shutil, "disk_usage", return_value=SimpleNamespace(free=1)):
            with self.assertRaises(RuntimeError):
                guard.check_storage(self.own, self.peer, 0, 0)


if __name__ == "__main__":
    unittest.main()
