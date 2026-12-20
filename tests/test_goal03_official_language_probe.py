import unittest
from acaa_goal03.official_language_probe import official_text, official_reference
from acaa_goal03.libero_cases import make_case


class OfficialLanguageProbeTests(unittest.TestCase):
    def test_matches_official_reference_wording(self):
        for task in (3, 5, 6, 7):
            for family in ("C1", "C3", "C5"):
                for variant in (0, 1):
                    case = make_case(task, 0, family, variant)
                    self.assertEqual(official_reference(case, "F"), official_reference(case, "T"))
        self.assertEqual(official_reference(make_case(3, 0, "C1", 0), "F"),
                         "pick up the black bowl on the cookie box and place it on the plate")

    def test_rejects_unsupported_destination(self):
        with self.assertRaises(ValueError):
            official_text("the bowl", "the cup")
        with self.assertRaises(ValueError):
            official_reference(make_case(3, 0, "C1", 0), "G")