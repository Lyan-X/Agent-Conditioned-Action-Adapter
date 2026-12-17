import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_replicate_stage1 import ARMS, SEEDS, TASKS, plan


class ReplicationPlanTests(unittest.TestCase):
    def test_plan_uses_frozen_splits_and_new_seeds(self):
        config = {"tasks": {str(t): {"demos": f"d{t}", "contexts": f"c{t}"} for t in TASKS},
                  "grounded_dir": "g"}
        audit = {"holdouts": {f"t{t}": {"task": t, "diagnostic_image_overlap": [3, 9]} for t in (2, 8)}}
        jobs = plan(config, audit, "sim", Path("outputs"), 0)
        self.assertEqual(len(jobs), 2 * (1 + len(TASKS) * len(ARMS)))
        self.assertEqual(len({j["name"] for j in jobs}), len(jobs))
        for job in jobs:
            command = job["command"]
            if job["name"].startswith("train"):
                self.assertIn("--seed", command)
                self.assertIn(command[command.index("--seed") + 1], {"19", "31"})
            elif job["name"].startswith(("t2_", "t8_")):
                self.assertEqual(command[command.index("--exclude-scenes") + 1:], ["3", "9"])
            else:
                self.assertNotIn("--exclude-scenes", command)

    def test_holdout_mismatch_is_rejected(self):
        config = {"tasks": {str(t): {"demos": "d", "contexts": "c"} for t in TASKS}, "grounded_dir": "g"}
        audit = {"holdouts": {"t2": {"task": 8}, "t8": {"task": 8}}}
        with self.assertRaises(ValueError):
            plan(config, audit, "sim", Path("outputs"), 0)


if __name__ == "__main__":
    unittest.main()
