import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location("analyzer",Path(__file__).resolve().parents[1]/"scripts/analyze_goal03_procedural_language.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class DestinationScreenTests(unittest.TestCase):
    def test_placement_phrases(self):
        for s in ("Move the bowl to the plate.", "Move the bowl onto the plate.",
                  "Move the bowl next to the plate onto the plate."):
            self.assertTrue(module.has_plate_destination(s),s)
    def test_reference_is_not_destination(self):
        self.assertFalse(module.has_plate_destination("Move the bowl next to the plate."))


if __name__ == "__main__":
    unittest.main()
