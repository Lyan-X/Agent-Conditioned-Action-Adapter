import unittest

from acaa_goal03.context_suite import DEV_SEEDS, FAMILIES, make_pair, resolve
from acaa_goal03.context_suite_text import build_baseline, parse, render


class SuiteTextTests(unittest.TestCase):
    def test_all_constraints_roundtrip(self):
        self.assertEqual(len(build_baseline()["records"]), 64)
        for family in FAMILIES:
            for case in make_pair(family, DEV_SEEDS[0]):
                goal, _ = resolve(case)
                self.assertEqual(parse(render(goal), case["scene"]), goal)

    def test_unknown_object_rejected(self):
        case = make_pair("C1", DEV_SEEDS[0])[0]
        with self.assertRaises(ValueError):
            parse("Move green cup to left tray.", case["scene"])
