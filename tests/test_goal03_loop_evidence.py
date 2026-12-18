import json
from pathlib import Path
import unittest

from acaa_goal03.openvla_bridge import compare_traces

DATA = Path(__file__).resolve().parents[1] / "research/goal03_language"


class LoopEvidenceTests(unittest.TestCase):
    def test_procedural_loop_record(self):
        record = json.loads((DATA / "OFT_LOOP_INTEGRATION_002.json").read_text(encoding="utf8"))
        self.assertFalse(record["pretrained_model_loaded"])
        self.assertFalse(record["official_initial_states_opened"])
        self.assertEqual(record["trace_steps"], 26)
        self.assertEqual(record["query_count"], 2)
        self.assertIsNone(compare_traces(record["b0_trace"], record["b1_trace"]))
        self.assertTrue(record["first_block_equal"])
        self.assertEqual(len(record["b0_trace"]), record["trace_steps"])

    def test_public_template_comparison(self):
        record = json.loads((DATA / "SCENE_TEMPLATE_AUDIT.json").read_text(encoding="utf8"))
        self.assertEqual(len(record["comparisons"]), 20)
        for pair in record["comparisons"]:
            self.assertEqual(pair["equal_sections"], ["domain", "regions", "fixtures", "objects"])


if __name__ == "__main__":
    unittest.main()
