import unittest
from unittest.mock import patch

from acaa_goal03 import standard_run


class StandardRunTests(unittest.TestCase):
    def test_missing_mode_fails(self):
        with patch("sys.argv", ["standard_run"]):
            with self.assertRaises(SystemExit):
                standard_run.main()

    def test_help_uses_selected_entry(self):
        with patch("sys.argv", ["standard_run", "replay", "--help"]):
            with patch.object(standard_run.standard_replay, "main") as main:
                standard_run.main()
                main.assert_called_once_with()

    def test_s2_restores_globals_on_failure(self):
        from contextlib import nullcontext
        original = standard_run.standard_s2_plus.CAPTURE_DATA
        argv = ["standard_run", "s2", "--capture-dir", "capture", "--execute"]
        with patch("sys.argv", argv), patch.object(standard_run, "load_capture", return_value={"test": True}), \
             patch.object(standard_run.nvidia_egl, "nvidia_mapping", return_value=nullcontext()), \
             patch.object(standard_run.readonly, "guarded_storage", return_value=nullcontext()), \
             patch.object(standard_run.standard_s2_plus, "main", side_effect=ValueError("test")):
            with self.assertRaises(ValueError):
                standard_run.main()
            self.assertIs(standard_run.standard_s2_plus.CAPTURE_DATA, original)
