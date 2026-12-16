"""Regression tests for matched Stage 2 comparisons."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stage2_compare import compare, values


def pair(success):
    return {d: {"success": success, "first_lift_correct": success, "approached": True,
                "transported": success, "released_after_transport": success}
            for d in ("closer to the plate", "farther from the plate")}


class Stage2ComparisonTests(unittest.TestCase):
    def test_crossed_bootstrap_matches_original_draws(self):
        import numpy as np
        from stage2_statistics import bootstrap
        x = np.array([[0., 1., 0.5], [1., 0., 1.]])
        rng = np.random.default_rng(913)
        draws = []
        for _ in range(200):
            seeds = rng.integers(0, x.shape[0], x.shape[0])
            scenes = rng.integers(0, x.shape[1], x.shape[1])
            draws.append(x[np.ix_(seeds, scenes)].mean())
        self.assertTrue(np.allclose(bootstrap(x, repeats=200), np.quantile(draws, [0.025, 0.975])))
        self.assertEqual(bootstrap([[1., 1.]], repeats=200), [1., 1.])
        with self.assertRaises(ValueError):
            bootstrap([])

    def test_wilson_boundary_intervals(self):
        from stage2_statistics import wilson_interval
        self.assertAlmostEqual(wilson_interval(0, 20)[1], 0.161125, places=5)
        self.assertAlmostEqual(wilson_interval(20, 20)[0], 0.838875, places=5)
        with self.assertRaises(ValueError):
            wilson_interval(1, 0)

    def test_fixed_reference_and_shared_pairs(self):
        left = {str(s): {(1, "tool"): pair(True), (2, "tool"): pair(False)} for s in (7, 19)}
        right = {"fixed": {(1, "shared"): pair(False), (2, "shared"): pair(False)}}
        result = compare(left, right)[0]
        self.assertEqual(result["scenes"], [1, 2])
        self.assertTrue(result["right_fixed"])
        self.assertEqual(result["metrics"]["paired_success"]["difference"], 0.5)
        self.assertEqual(result["metrics"]["correct_first_lift"]["difference"], 0.5)

    def test_intersection_and_seed_mismatch(self):
        left = {"7": {(1, "history"): pair(True), (2, "history"): pair(True)}}
        right = {"7": {(2, "history"): pair(False)}}
        self.assertEqual(compare(left, right)[0]["scenes"], [2])
        with self.assertRaises(ValueError):
            compare(left, {"19": right["7"]})

    def test_wrong_lift_is_separate(self):
        p = pair(False)
        list(p.values())[0]["first_lift_correct"] = False
        list(p.values())[1]["first_lift_correct"] = None
        self.assertEqual(values(p)[3], 0.5)
        self.assertEqual(values(p)[4], 0.5)


if __name__ == "__main__":
    unittest.main()
