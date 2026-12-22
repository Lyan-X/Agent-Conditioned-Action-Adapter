import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("project_page_check", ROOT / "scripts/check_project_page.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)

class ProjectPageTests(unittest.TestCase):
    def test_static_page_and_evidence(self):
        checks.static()

if __name__ == "__main__":
    unittest.main()
