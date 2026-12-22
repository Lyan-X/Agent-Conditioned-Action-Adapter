import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

class PortalTests(unittest.TestCase):
    def test_links_and_media(self):
        module("portal_check", "scripts/check_portal.py").static()

    def test_trace_figures_match_recorded_data(self):
        draw = module("portal_trace", "scripts/render_portal_trace.py")
        rows = draw.records()
        self.assertEqual(len(rows), 2)
        for zh in (False, True):
            for mobile in (False, True):
                name = "portal-execution" + ("-zh" if zh else "") + ("-mobile" if mobile else "") + ".svg"
                self.assertEqual((draw.OUT / name).read_text(encoding="utf-8"), draw.render(rows, zh, mobile))

if __name__ == "__main__":
    unittest.main()
