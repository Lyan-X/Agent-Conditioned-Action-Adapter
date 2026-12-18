import json
from pathlib import Path
import unittest

from acaa_goal03.fast_rua import MODEL_REVISION, MODEL_SHA256
from acaa_goal03.skill_contexts import SPECS, make_skill_case, reference, structured
from acaa_goal03.skill_s2_id_grid import SEEDS
from acaa_goal03.skill_s2_id_review import review


class GridReviewTests(unittest.TestCase):
    def fixture(self):
        protocol = json.loads((Path(__file__).resolve().parents[1] /
                               "research/goal03_language/S2_ID_GRID_PROTOCOL.json").read_text())
        rows = [{"record_type": "session", "model_revision": MODEL_REVISION,
                 "model_sha256": MODEL_SHA256, "seeds": list(SEEDS),
                 "image_sha256": protocol["image_sha256"]}]
        for seed in SEEDS:
            for skill in SPECS:
                for variant in (0, 1):
                    case = make_skill_case(skill, "C3", variant, seed=seed)
                    _, _, tools = structured(case)
                    for arm in ("G", "G+"):
                        rows.append({"record_type": "generation", "context_seed": seed,
                            "skill": skill, "variant": variant, "arm": arm, "case": case.key,
                            "image_sha256": protocol["image_sha256"][skill],
                            "reference": reference(skill, variant), "status": "completed",
                            "tools": [dict(t, error=None) for t in tools], "linked_trace": True,
                            "final_text": "synthetic test", "model_seconds": 0, "tool_seconds": 0})
        return protocol, rows

    def encode(self, rows):
        return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()

    def test_complete_and_missing(self):
        protocol, rows = self.fixture()
        self.assertTrue(review(self.encode(rows), protocol)["complete"])
        self.assertFalse(review(self.encode(rows[:-1]), protocol)["complete"])

    def test_duplicate_or_wrong_link_rejected(self):
        protocol, rows = self.fixture()
        with self.assertRaises(ValueError):
            review(self.encode(rows + [rows[-1]]), protocol)
        rows[1]["tools"][1]["arguments"] = {"product_id": "wrong"}
        with self.assertRaises(ValueError):
            review(self.encode(rows), protocol)


if __name__ == "__main__":
    unittest.main()
