import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/goal03_language"


class TextProtocolTest(unittest.TestCase):
    def test_text_protocol_and_source_integrity(self):
        protocol = json.loads((DATA / "CROSS_SKILL_S2_PROTOCOL.json").read_text(encoding="utf-8"))
        for name, expected in protocol["sha256_lf"].items():
            source = (ROOT / name).read_text(encoding="utf-8-sig")
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(), expected, name)
        self.assertEqual(protocol["generations"], 36)


if __name__ == "__main__":
    unittest.main()
