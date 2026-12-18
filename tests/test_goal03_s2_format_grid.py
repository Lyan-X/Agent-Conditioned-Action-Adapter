import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from acaa_goal03 import fast_rua
from acaa_goal03.skill_contexts import make_skill_case
from acaa_goal03.skill_s2_format_grid import FORMAT_HINT, run_format_case

ROOT = Path(__file__).resolve().parents[1]


class FormatGridTests(unittest.TestCase):
    def test_hint_and_restoration(self):
        case = make_skill_case("pick", "C3", 0)
        original = fast_rua.initial_messages
        def fake_run(c, strong, image, processor, model, torch, **kwargs):
            messages = fast_rua.initial_messages(c, image, strong, **kwargs)
            self.assertIn(FORMAT_HINT, messages[0]["content"][0]["text"])
            self.assertIn("<function=lookup_order>", FORMAT_HINT)
            raise RuntimeError("test")
        with patch.object(fast_rua, "run_case", side_effect=fake_run):
            with self.assertRaises(RuntimeError):
                run_format_case(case, False, None, None, None, None)
        self.assertIs(fast_rua.initial_messages, original)

    def test_protocol_hashes(self):
        protocol = json.loads((ROOT / "research/goal03_language/S2_FORMAT_GRID_PROTOCOL.json").read_text())
        for name, expected in protocol["source_sha256_lf"].items():
            actual = hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            self.assertEqual(actual, expected, name)
        self.assertEqual(protocol["tool_format_hint"], FORMAT_HINT)


if __name__ == "__main__":
    unittest.main()
