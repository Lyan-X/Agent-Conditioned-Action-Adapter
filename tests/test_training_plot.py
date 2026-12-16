import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_training_plot import COLORS, training_svg


class TrainingPlotTests(unittest.TestCase):
    def test_recorded_curve_is_valid_svg(self):
        arms = {arm: {"history": [{"epoch": 1, "train_loss": 0.1, "validation_loss": 0.08},
                                 {"epoch": 60, "train_loss": 0.01, "validation_loss": 0.02}]}
                for arm in COLORS}
        svg = training_svg(arms)
        ElementTree.fromstring(svg)
        self.assertEqual(svg.count("<polyline"), 2 * len(COLORS))


if __name__ == "__main__":
    unittest.main()
