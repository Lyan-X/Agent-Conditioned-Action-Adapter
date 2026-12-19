import unittest
from acaa_goal03.drawer_layouts import translated_cabinet


class DrawerLayoutTests(unittest.TestCase):
    def test_translation_preserves_size_and_other_regions(self):
        text="(cabinet_region (:target main_table) (:ranges ((0.02 -0.25 0.04 -0.23))) )"
        changed=translated_cabinet(text,.03,-.01)
        self.assertIn("0.050000000 -0.260000000 0.070000000 -0.240000000",changed)
        self.assertIn("(:target main_table)",changed)

    def test_ambiguous_or_missing_region_rejected(self):
        text="(cabinet_region (:target main_table) (:ranges ((0.02 -0.25 0.04 -0.23))))"
        for value in ("",text+text):
            with self.assertRaises(ValueError):
                translated_cabinet(value,1,1)


if __name__=="__main__":
    unittest.main()
