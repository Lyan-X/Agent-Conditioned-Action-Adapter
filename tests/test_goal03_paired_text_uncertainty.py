"""Unit tests for shared-seed paired text uncertainty."""
import unittest

from acaa_goal03.paired_text_uncertainty import build, summarize_blocks


class PairedTextUncertaintyTests(unittest.TestCase):
    def test_shared_seed_bootstrap_and_direction(self):
        result = summarize_blocks({1: [(True, False), (True, True)],
                                   2: [(False, True), (False, False)]})
        self.assertEqual((result["n"], result["gplus"], result["g"]), (4, 2, 2))
        self.assertEqual((result["wins"], result["losses"], result["ties"]), (1, 1, 2))
        self.assertEqual(result["mean_difference"], 0)
        self.assertEqual(result["ordered_bootstrap_draws"], 4)
        self.assertEqual(result["leave_one_seed_out"], {"1": -0.5, "2": 0.5})

    def test_unequal_or_nonboolean_blocks_rejected(self):
        for blocks in ({1: [(True, False)], 2: []},
                       {1: [(True, False)], 2: [(True, False), (False, False)]},
                       {1: [(1, False)], 2: [(False, False)]}):
            with self.assertRaises(ValueError):
                summarize_blocks(blocks)

    def test_archived_matrix_matches_prior_counts(self):
        result = build()["results"]
        self.assertEqual(result["complete"]["individual_outputs"]["n"], 72)
        self.assertEqual(result["complete"]["both_variants"]["n"], 36)
        self.assertEqual(result["complete"]["individual_outputs"]["g"], 51)
        self.assertEqual(result["complete"]["individual_outputs"]["gplus"], 51)
        self.assertEqual(result["complete_and_clean"]["both_variants"]["g"], 9)
        self.assertEqual(result["complete_and_clean"]["both_variants"]["gplus"], 9)


if __name__ == "__main__":
    unittest.main()
