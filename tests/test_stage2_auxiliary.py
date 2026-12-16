"""Check Stage 2 auxiliary plans and reported denominators."""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stage2_auxiliary import plan
from stage2_summarize_export import summarize


class Stage2AuxiliaryTests(unittest.TestCase):
    def test_plans_keep_fixed_tasks_and_seeds(self):
        config = json.loads((ROOT / "research/stage2/run_matrix.json").read_text())
        args = SimpleNamespace(phase="anchored", sim_python="sim", model="model")
        jobs = plan(args, config)
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({n for n, _, _, _ in jobs}), 12)
        self.assertTrue(all("stage2_anchored.py" in command[1] for _, command, _, _ in jobs))
        self.assertTrue(all(marker.name == "report.json" for _, _, _, marker in jobs))

    def test_noguard_repeats_other_training_seeds(self):
        config = json.loads((ROOT / "research/stage2/run_matrix.json").read_text())
        args = SimpleNamespace(phase="noguard", sim_python="sim", model="model")
        jobs = plan(args, config)
        physical = [(name, command) for name, command, _, _ in jobs if "physical" in name]
        self.assertEqual(len(physical), 4)
        self.assertTrue(all("--no-guard" in command for _, command in physical))
        self.assertEqual(len(jobs), 12)

    def test_relative_holdout_requires_audit_and_has_matched_seeds(self):
        config = json.loads((ROOT / "research/stage2/run_matrix.json").read_text())
        args = SimpleNamespace(phase="relative_holdout", sim_python="sim", model="model", audit=None)
        with self.assertRaises(ValueError):
            plan(args, config)
        args.audit = ROOT / "research/stage2/runs/stage2_holdout_audit_001.json"
        jobs = plan(args, config)
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len([n for n, _, _, _ in jobs if n.startswith("original_oracle")]), 6)

    def test_counts_use_pairs_or_episodes_as_appropriate(self):
        descriptors = ("closer to the plate", "farther from the plate")
        pair = {d: {"success": i == 0, "first_lift_correct": i == 0, "approached": True,
                    "transported": i == 0, "released_after_transport": False}
                for i, d in enumerate(descriptors)}
        groups = {(0, "clean", True, "anchored_tool"): {"7": {(30, "tool"): pair}}}
        with patch("stage2_summarize_export.bootstrap", return_value=[0.0, 1.0]):
            result = summarize(groups)[0]["metrics"]
        self.assertEqual(result["paired_success"]["raw_per_seed"]["7"], {"numerator": 0, "denominator": 1})
        self.assertEqual(result["episode_success"]["raw_per_seed"]["7"], {"numerator": 1, "denominator": 2})


if __name__ == "__main__":
    unittest.main()
