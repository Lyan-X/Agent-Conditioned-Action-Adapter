import unittest

from acaa_goal03.paired_dual_input_audit_v2 import exact_wrist_pair


class WristPairTests(unittest.TestCase):
    def test_requires_both_frozen_hashes_and_equal_views(self):
        a = {"wrist_matches_frozen": True, "official_wrist_sha256": "a"}
        self.assertTrue(exact_wrist_pair(a, a))
        self.assertFalse(exact_wrist_pair(a, dict(a, wrist_matches_frozen=False)))
        self.assertFalse(exact_wrist_pair(a, dict(a, official_wrist_sha256="b")))


if __name__ == "__main__":
    unittest.main()
