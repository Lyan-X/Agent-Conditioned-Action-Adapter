import sys,unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_stage1_views import LIVE, latency_breakdown, timing_components
from xml.etree import ElementTree


class LatencyTests(unittest.TestCase):
    def test_generation_is_not_double_counted(self):
        row = dict(agent_seconds=1, tool_seconds=0.1, interface_seconds=0.5,
                   subgoal_generation_seconds=0.4, action_seconds=0.1,
                   observation_to_action_seconds=1.8)
        self.assertAlmostEqual(sum(timing_components(row)), 1.8)
        self.assertAlmostEqual(timing_components(row)[2], 0.1)
        svg = latency_breakdown({"records": [dict(row, arm=arm) for arm in LIVE]})
        ElementTree.fromstring(svg)


if __name__ == "__main__":
    unittest.main()
