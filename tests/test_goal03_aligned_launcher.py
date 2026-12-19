"""Check launcher code and path rules without contacting a server."""
import runpy
from pathlib import Path
import unittest

M = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/launch_goal03_paired_aligned.py"))


class AlignedLauncherTests(unittest.TestCase):
    def test_remote_program_compiles(self):
        compile(M["REMOTE"], "registered_remote", "exec")
        self.assertEqual(M["PROJECTED"], 8 * 1024 ** 2)

    def test_remote_checks_storage_and_gpu_before_running(self):
        code = M["REMOTE"]
        self.assertLess(code.index("bridge.check_storage"), code.index("runner.main()"))
        self.assertLess(code.index("bridge.preflight_gpu"), code.index("runner.main()"))
        self.assertIn("du\", \"-sb\", \"--\"", code)


if __name__ == "__main__":
    unittest.main()
