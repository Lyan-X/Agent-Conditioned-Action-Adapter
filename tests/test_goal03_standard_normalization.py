import unittest
from acaa_goal03.standard_language_normalization import normalize


class StandardNormalizationTests(unittest.TestCase):
    def test_grammar_preserves_descriptors(self):
        self.assertEqual(normalize("Pick up the bowl located next to the box, then place it on the white plate."),
                         "pick up the bowl next to the box and place it on the white plate")

    def test_preserves_ambiguous_or_conflicting_text(self):
        for text in ("Do not pick up the bowl.", "Open the drawer.", "Move the bowl to the plate."):
            self.assertEqual(normalize(text), text)

    def test_saved_replays_match_their_recorded_policy_text(self):
        from pathlib import Path
        from acaa_goal03.standard_evidence import analyze
        directory = Path(__file__).resolve().parents[1] / "research/goal03_language"
        for normalized in (False, True):
            result = analyze(directory, normalized=normalized)
            self.assertEqual(result["counts"]["attempts"], 20)
            self.assertEqual(result["counts"]["token_mismatches"], 0)

    def test_center_paraphrase(self):
        self.assertEqual(normalize("Pick up the bowl located in the center of the table, then place it on the plate."),
                         "pick up the bowl from table center and place it on the plate")


if __name__ == "__main__":
    unittest.main()
