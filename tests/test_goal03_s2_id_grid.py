import hashlib
import json
from pathlib import Path
import unittest

from acaa_goal03.skill_contexts import make_skill_case, structured
from acaa_goal03.skill_s2_id_grid import SEEDS, linked_trace

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/goal03_language"


class SkillIdGridTests(unittest.TestCase):
    def test_linked_lookup_arguments(self):
        for seed in SEEDS:
            for skill in ("pick", "drawer", "push"):
                case = make_skill_case(skill, "C3", 0, seed=seed)
                _, _, tools = structured(case)
                row = {"status": "completed", "tools": [dict(t, error=None) for t in tools]}
                self.assertTrue(linked_trace(row, case))
                row["tools"][1]["arguments"] = {"product_id": "wrong"}
                self.assertFalse(linked_trace(row, case))

    def test_frozen_source_hashes(self):
        protocol = json.loads((DATA / "S2_ID_GRID_PROTOCOL.json").read_text(encoding="utf8"))
        self.assertEqual(protocol["seeds"], list(SEEDS))
        self.assertEqual(protocol["planned_generations"], 48)
        for name, digest in protocol["source_sha256_lf"].items():
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            self.assertEqual(hashlib.sha256(data).hexdigest(), digest, name)


if __name__ == "__main__":
    unittest.main()
