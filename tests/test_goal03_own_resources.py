"""Capacity bounds do not infer or read peer-project usage."""
import runpy
from pathlib import Path
import unittest

MODULE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/audit_goal03_own_resources.py"))
bound = MODULE["bound"]
LIMIT = MODULE["LIMIT"]


class OwnResourceBoundTests(unittest.TestCase):
    def test_bound_assumes_zero_peer_only_for_lower_bound(self):
        b = bound({"own_bytes": LIMIT - 100, "filesystem_free_bytes": 30}, 90, 20)
        self.assertEqual(b["maximum_headroom_if_peer_zero_bytes"], 80)
        self.assertEqual(b["minimum_additional_quota_if_peer_zero_bytes"], 10)
        self.assertEqual(b["minimum_physical_shortfall_for_fresh_checkpoint_bytes"], 60)

    def test_no_negative_inputs(self):
        with self.assertRaises(ValueError):
            bound({"own_bytes": 0, "filesystem_free_bytes": -1}, 0, 0)

    def test_invalid_host_and_root_fail_before_ssh(self):
        live = MODULE["live_snapshot"]
        for host, root in (("-option", "/authorized"), ("host;command", "/authorized"),
                           ("host", "/"), ("host", "/authorized/../other"), ("host", "relative")):
            with self.assertRaises(ValueError):
                live(host, root, [])

    def test_over_budget_is_reported(self):
        b = bound({"own_bytes": LIMIT + 5, "filesystem_free_bytes": 10}, 20, 2)
        self.assertEqual(b["maximum_headroom_if_peer_zero_bytes"], 0)
        self.assertEqual(b["minimum_additional_quota_if_peer_zero_bytes"], 27)


if __name__ == "__main__":
    unittest.main()
