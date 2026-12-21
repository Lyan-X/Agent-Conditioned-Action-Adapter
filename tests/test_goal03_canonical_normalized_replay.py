import tempfile
from pathlib import Path
import unittest
from acaa_goal03.canonical_normalized_replay import checked_source

class CanonicalNormalizedReplayTest(unittest.TestCase):
    def test_unknown_source_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"s2.jsonl"
            p.write_text("{}",encoding="utf8")
            with self.assertRaises(ValueError):
                checked_source(p)
