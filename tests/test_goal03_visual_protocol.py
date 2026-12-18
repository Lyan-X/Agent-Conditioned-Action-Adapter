import base64
import hashlib
import json
from pathlib import Path
import unittest

from scripts.bundle_goal03_skill_image import bundle

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/goal03_language"


class VisualProtocolTest(unittest.TestCase):
    def test_frozen_code_and_images(self):
        protocol = json.loads((DATA / "CROSS_SKILL_VISION_PROTOCOL.json").read_text(encoding="utf-8"))
        for name, expected in protocol["sha256_lf"].items():
            text = (ROOT / name).read_text(encoding="utf-8-sig")
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), expected, name)
        folder = DATA / "figures/cross_skill_capture_001"
        capture = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
        self.assertEqual(capture["libero_commit"], "8f1084e3132a39270c3a13ebe37270a43ece2a01")
        for row in capture["records"]:
            raw = (folder / row["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), protocol["image_sha256"][row["skill"]])

    def test_bundle_compiles_without_executing(self):
        source = base64.b64decode(bundle(ROOT), validate=False)
        compile(source, "<visual-bundle>", "exec")
        self.assertIn(b"module.CAPTURE_DATA", source)


if __name__ == "__main__":
    unittest.main()
