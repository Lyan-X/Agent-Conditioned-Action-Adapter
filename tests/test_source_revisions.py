import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from map_source_revisions import normalized_sha


class SourceRevisionTests(unittest.TestCase):
    def test_newlines_and_bom_are_normalized(self):
        self.assertEqual(normalized_sha(b"a\nb\n"), normalized_sha(b"\xef\xbb\xbfa\r\nb\r\n"))
        self.assertNotEqual(normalized_sha(b"a\n"), normalized_sha(b"b\n"))


if __name__ == "__main__":
    unittest.main()
