import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_comparison_video import caption, panel_filter


class ComparisonVideoTests(unittest.TestCase):
    def test_caption_requires_actual_expected_tool_record(self):
        trace = {"tool": "lookup_assignment", "arguments": {"order_id": "current"},
                 "result": {"assigned_bowl": "farther from the plate"}}
        labels = caption(trace, "latent", True)
        self.assertIn("stable success", labels[0])
        self.assertIn("farther", labels[2])
        trace["result"]["assigned_bowl"] = "unknown"
        with self.assertRaises(ValueError):
            caption(trace, "latent", True)

    def test_filter_has_one_panel(self):
        value = panel_filter(0, 12.0, "font.ttf", ("Text", "Tool", "Result"))
        self.assertIn("[0:v]", value)
        self.assertIn("[p0]", value)
        self.assertEqual(value.count("drawtext="), 3)


if __name__ == "__main__":
    unittest.main()
