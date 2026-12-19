import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("language_runner", ROOT / "scripts/run_goal03_procedural_language_s2.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
PLAN = json.loads((ROOT / "research/goal03_language/PROCEDURAL_LANGUAGE_DIAG_PROTOCOL.json").read_bytes())
CAPTURE = ROOT / "research/goal03_language/figures/procedural_context_008"
DIAG = ROOT / "research/goal03_language/figures/procedural_relation_diag_009"


class ProceduralLanguageTests(unittest.TestCase):
    def test_retains_all_layouts_and_failure(self):
        manifest, images = runner.build_inputs(PLAN, "test", CAPTURE, DIAG)
        self.assertEqual([r["task"] for r in manifest["records"]], [3, 5, 6, 7])
        self.assertEqual([r["physical_pair_valid"] for r in manifest["records"]], [True, True, False, True])
        self.assertFalse(manifest["official_initial_states_opened"])
        for row in manifest["records"]:
            raw = base64.b64decode(images[str(row["task"])]["png"], validate=True)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), row["image_sha256"])
        self.assertIsNone(manifest["records"][2]["full_pixels"])

    def test_rejects_changed_evidence(self):
        plan = dict(PLAN, diagnosis_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "Changed retained evidence"):
            runner.build_inputs(plan, "test", CAPTURE, DIAG)

    def test_rejects_reclassified_pair(self):
        plan = dict(PLAN, original_pair_valid=[True, True, True, True])
        with self.assertRaisesRegex(ValueError, "Changed original validity"):
            runner.build_inputs(plan, "test", CAPTURE, DIAG)


if __name__ == "__main__":
    unittest.main()
