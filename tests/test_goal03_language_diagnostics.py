import unittest

from acaa_goal03.language_diagnostics import diagnostic, audit


class LanguageDiagnosticsTest(unittest.TestCase):
    def row(self, text, variant=1, status="completed"):
        return {"case": "C1:test:1", "family": "C1", "arm": "G", "variant": variant,
                "status": status, "final_text": text, "record_type": "generation"}

    def test_ambiguous_placement_is_separate(self):
        original = "Move the black bowl farther from the plate to the plate."
        row = self.row(original)
        result = diagnostic(row)
        self.assertEqual(row["final_text"], original)
        self.assertEqual(result["original"], original)
        self.assertEqual(result["repair_status"], "appended_explicit_placement")
        self.assertTrue(result["placement_only_repair"].startswith(original))

    def test_wrong_target_and_missing_are_not_repaired(self):
        wrong = self.row("Move the black bowl closer to the plate onto the plate.")
        self.assertIsNone(diagnostic(wrong)["placement_only_repair"])
        missing = self.row("", status="turn_limit")
        self.assertEqual(diagnostic(missing)["repair_status"], "ineligible_target_or_no_output")

    def test_explicit_and_audit(self):
        row = self.row("Move the black bowl farther from the plate onto the plate.")
        self.assertEqual(diagnostic(row)["repair_status"], "already_explicit")
        self.assertEqual(len(audit([row])["rows"]), 1)
