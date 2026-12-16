import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from publish_milestone import public_paths


class PublishTests(unittest.TestCase):
    def test_public_files_only(self):
        self.assertEqual(public_paths(ROOT, ["README.md", "research/CONCEPT_V0.1.md"]),
                         ["README.md", "research/CONCEPT_V0.1.md"])
        for value in ("GOAL_SOURCE.txt", ".tmp", "../README.md"):
            with self.assertRaises(ValueError):
                public_paths(ROOT, [value])


if __name__ == "__main__":
    unittest.main()
