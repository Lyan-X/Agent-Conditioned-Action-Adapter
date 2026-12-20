import sys
import unittest
from unittest.mock import patch

from acaa_goal03 import openvla_bridge_guarded as guard


class StorageAuthorizationTests(unittest.TestCase):
    def test_exact_limits_are_accepted(self):
        r = guard.assess(20 * guard.GIB, 10 * guard.GIB, 65 * guard.GIB,
                         5 * guard.GIB, 10 * guard.GIB)
        self.assertTrue(r["budget_ok"])
        self.assertTrue(r["shared_reserve_ok"])

    def test_one_byte_over_budget_is_rejected(self):
        r = guard.assess(40 * guard.GIB, 10 * guard.GIB, 100 * guard.GIB, 0, 1)
        self.assertFalse(r["budget_ok"])
        self.assertTrue(r["shared_reserve_ok"])

    def test_one_byte_below_shared_reserve_is_rejected(self):
        r = guard.assess(0, 0, 50 * guard.GIB, 0, 1)
        self.assertTrue(r["budget_ok"])
        self.assertFalse(r["shared_reserve_ok"])

    def test_reservation_is_included_in_budget(self):
        self.assertFalse(guard.assess(49 * guard.GIB, 0, 100 * guard.GIB,
                                      guard.GIB, 1)["budget_ok"])

    def test_invalid_counts_fail_closed(self):
        for value in (-1, 1.0, True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                guard.assess(0, 0, 0, 0, value)

    def test_entry_checks_gpu_and_installs_guard(self):
        events = []
        with patch.object(sys, "argv", ["run", "--execute", "--gpu-index", "2",
                                        "--egl-index", "4"]), \
             patch.object(guard.bridge, "preflight_gpu", side_effect=lambda *a: events.append("gpu")), \
             patch.object(guard.bridge, "check_storage", object()), \
             patch.object(guard.bridge, "main", side_effect=lambda: events.append(
                 "guarded" if guard.bridge.check_storage is guard.check_storage else "unguarded")):
            guard.main()
        self.assertEqual(events, ["gpu", "guarded"])

    def test_gpu_failure_prevents_bridge(self):
        with patch.object(sys, "argv", ["run", "--execute", "--gpu-index", "2",
                                        "--egl-index", "4"]), \
             patch.object(guard.bridge, "preflight_gpu", side_effect=RuntimeError("busy")), \
             patch.object(guard.bridge, "main") as main:
            with self.assertRaises(RuntimeError):
                guard.main()
            main.assert_not_called()


if __name__ == "__main__":
    unittest.main()
