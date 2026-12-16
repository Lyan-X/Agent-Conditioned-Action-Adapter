import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree
import copy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_stage1_views import METHODS, LIVE, FAMILIES, csv_data, latex_results, latency_svg, success_svg
from merge_diagnostics import merge
from summarize_results import wilson_interval
from assemble_stage1 import public_report


def sample_report():
    return {"arm": "current", "split": "test", "swap_context": False, "checkpoint_sha256": "abc",
            "max_steps": 180, "replan_steps": 1, "release_guard": True, "stable_checks": 10,
            "episodes": [{"key": "000_near_tool", "initial": 0, "family": "tool", "steps": 10,
                "outcome": {"success": True, "xy_error": 0.01, "height_difference": 0.02},
                "wrong_target": False, "first_action": [0.1] * 7, "wall_seconds": 1,
                "policy_latency_seconds": [0.01], "video": None}]}


def view_fixture():
    e = {"both_success": 10, "pairs": 20, "pair_success": 0.5, "pair_success_ci95": [0.2, 0.8], "pair_success_wilson_ci95": [0.3, 0.7],
         "episodes": 40, "successes": 25, "wrong_target": 0, "lift_proxy": None,
         "paired_first_action_mean_absolute_change": 0.1, "policy_step_seconds": {"p50": 0.01, "p95": 0.02}}
    comparison = {"pair_success_difference": 0.0, "ci95": [-0.1, 0.1]}
    tasks = [{"summaries": {m: {f: copy.deepcopy(e) for f in FAMILIES} for m in METHODS},
              "latent_minus": {m: {f: comparison for f in FAMILIES} for m in (*METHODS, "latent_swap")}}
             for _ in (0, 1)]
    timing = {"summary": {m: {"observation_to_action_seconds": {"n": 10, "p50": 1.0, "p95": 2.0}}
                          for m in LIVE}}
    return tasks, timing


class ReportingTests(unittest.TestCase):
    def test_wilson_interval_handles_boundary_counts(self):
        low, high = wilson_interval(0, 20)
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.1611, places=3)
        self.assertAlmostEqual(wilson_interval(20, 20)[0], 1 - high)
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)

    def test_diagnostics_require_equivalent_replay(self):
        original = sample_report()
        replay = copy.deepcopy(original)
        replay["diagnostic_version"] = "lift-proxy-v1"
        replay["episodes"][0]["lift_diagnostics"] = {"target_lifted": True}
        result = merge(copy.deepcopy(original), replay)
        self.assertTrue(result["episodes"][0]["lift_diagnostics"]["target_lifted"])
        replay["episodes"][0]["outcome"]["success"] = False
        with self.assertRaises(ValueError):
            merge(original, replay)

    def test_public_reduction_omits_raw_latencies(self):
        report = public_report(sample_report(), "test")
        self.assertNotIn("policy_latency_seconds", report["episodes"][0])
        self.assertEqual(report["episodes"][0]["policy_latency"]["n"], 1)

    def test_graphics_and_tables(self):
        tasks, timing = view_fixture()
        ElementTree.fromstring(success_svg(tasks))
        ElementTree.fromstring(latency_svg(timing))
        self.assertIn(r"\begin{tabular}", latex_results(tasks, timing))
        self.assertEqual(len(csv_data(tasks)[1]), 2 * len(METHODS) * len(FAMILIES))


if __name__ == "__main__":
    unittest.main()
