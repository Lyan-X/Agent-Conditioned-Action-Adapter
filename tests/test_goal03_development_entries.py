import sys
import unittest
from contextlib import nullcontext
from unittest.mock import patch

from acaa_goal03 import development_context, verified_development_openvla, verified_development_s2
from acaa_goal03 import context_s2, openvla_bridge_guarded


class DevelopmentEntryTests(unittest.TestCase):
    def test_openvla_rejects_native_and_locked_arguments_before_gpu(self):
        for args in (["--arm", "B0"], ["--arm", "G", "--exclusion-evidence", "bundle"],
                     ["--arm", "T", "--feasibility-evidence", "evidence"]):
            with self.subTest(args=args), patch.object(sys, "argv", ["entry", *args]):
                with self.assertRaises(ValueError):
                    verified_development_openvla.main()

    def test_s2_installs_and_restores_development_validator_and_guard(self):
        original = context_s2.validate_manifest, context_s2.check_storage
        def fail():
            self.assertIs(context_s2.validate_manifest, development_context.validate_development_manifest)
            self.assertIs(context_s2.check_storage, openvla_bridge_guarded.check_storage)
            raise RuntimeError("test failure")
        with patch.object(sys, "argv", ["entry"]), \
             patch.object(verified_development_s2.nvidia_egl, "nvidia_mapping", return_value=nullcontext()), \
             patch.object(context_s2, "main", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                verified_development_s2.main()
        self.assertEqual((context_s2.validate_manifest, context_s2.check_storage), original)


if __name__ == "__main__":
    unittest.main()