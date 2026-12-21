import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_public import inspect


class PublicCheckTests(unittest.TestCase):
    def test_version_pin_is_not_an_address(self):
        self.assertNotIn("private address", inspect("requirements/example.lock", b"nvidia-curand-cu12==" + b"10" + b".3.7.77\n"))

    def test_windows_line_endings_in_lock(self):
        self.assertNotIn("private address", inspect("requirements/example.lock", b"nvidia-curand-cu12==" + b"10" + b".3.7.77\r\n"))

    def test_private_path_is_still_detected(self):
        self.assertIn("private path", inspect("example.md", b"/" + b"data/" + b"person/file"))

    def test_address_in_lock_comment_is_still_detected(self):
        self.assertIn("private address", inspect("requirements/example.lock", b"# host=" + b"10" + b".3.7.77\n"))
        self.assertIn("private address", inspect("research/example.md", b"nvidia-curand-cu12==" + b"10" + b".3.7.77\n"))


if __name__ == "__main__":
    unittest.main()
