import unittest
from unittest.mock import patch

from acaa_goal03 import context_s2, openvla_bridge_guarded, verified_context_s2


class GuardedContextTests(unittest.TestCase):
    def test_installs_current_guard_and_restores_historical_reference(self):
        original = context_s2.check_storage
        with verified_context_s2.guarded_storage(context_s2):
            self.assertIs(context_s2.check_storage, openvla_bridge_guarded.check_storage)
        self.assertIs(context_s2.check_storage, original)

    def test_main_runs_with_guard_and_restores_after_error(self):
        original = context_s2.check_storage

        def fail():
            self.assertIs(context_s2.check_storage, openvla_bridge_guarded.check_storage)
            raise RuntimeError("test failure")

        with patch.object(context_s2, "main", side_effect=fail) as run:
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                verified_context_s2.main()
        run.assert_called_once_with()
        self.assertIs(context_s2.check_storage, original)

    def test_original_bridge_is_untouched(self):
        from acaa_goal03 import openvla_bridge

        original = openvla_bridge.check_storage
        with patch.object(context_s2, "main") as run:
            verified_context_s2.main()
        run.assert_called_once_with()
        self.assertIs(openvla_bridge.check_storage, original)


if __name__ == "__main__":
    unittest.main()