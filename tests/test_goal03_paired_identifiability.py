"""Tests for the frozen paired-input identifiability audit."""
import unittest

from acaa_goal03.paired_identifiability import same_fields, summarize


class PairedIdentifiabilityTests(unittest.TestCase):
    def test_hash_comparison(self):
        self.assertTrue(same_fields({"a": "x"}, {"a": "x"}, ("a",)))
        self.assertFalse(same_fields({"a": "x"}, {"a": "y"}, ("a",)))
        with self.assertRaises(KeyError):
            same_fields({}, {"a": "x"}, ("a",))
        with self.assertRaises(KeyError):
            same_fields({"a": 1}, {"a": 2}, ("a", "b"))

    def test_frozen_context_pairs(self):
        result = summarize()["by_family"]
        self.assertEqual(set(result), {"C1", "C3", "C5"})
        for counts in result.values():
            self.assertEqual(counts["pairs"], 12)
            for field in ("verified_U_same_input", "U_matches_current_instruction",
                          "different_reference", "F_different_tokens", "T_different_tokens",
                          "F_same_visual_state", "T_same_visual_state",
                          "F_matches_reference", "T_matches_reference"):
                self.assertEqual(counts[field], 12, field)


if __name__ == "__main__":
    unittest.main()
