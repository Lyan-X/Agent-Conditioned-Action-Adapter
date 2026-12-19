import hashlib
import json
import math
from pathlib import Path
import unittest

from acaa_goal03.openvla_bridge import compare_traces

DATA = Path(__file__).resolve().parents[1] / "research/goal03_language"


class CPUContextSmokeEvidenceTests(unittest.TestCase):
    def test_evidence_and_scope(self):
        raw = (DATA / "runs/g03_20261219_oft_context_cpu_smoke_002.json").read_bytes()
        record = json.loads(raw)
        summary = json.loads((DATA / "OFT_CONTEXT_CPU_SMOKE_SUMMARY.json").read_bytes())
        protocol = (DATA / "OFT_CONTEXT_CPU_SMOKE_PROTOCOL.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), summary["raw_sha256"])
        self.assertEqual(hashlib.sha256(protocol).hexdigest(), record["protocol_sha256"])
        self.assertEqual(record["protocol_sha256"], summary["protocol_sha256"])
        self.assertFalse(json.loads(protocol)["pretrained_vlm"])
        self.assertEqual(record["status"], "pass")
        self.assertEqual(record["parity"], summary["parity"])
        self.assertTrue(all(record["parity"].values()))
        left, right = record["episodes"]
        self.assertEqual([left["arm"], right["arm"]], ["F", "T"])
        self.assertEqual(left["text"], right["text"])
        self.assertIsNone(compare_traces(left["trace"], right["trace"]))
        self.assertEqual(left["result"]["first_block"], right["result"]["first_block"])
        self.assertEqual(left["result"]["first_observation_sha256"],
                         right["result"]["first_observation_sha256"])
        for episode in (left, right):
            block = episode["result"]["first_block"]
            self.assertEqual(len(block), 8)
            self.assertTrue(all(len(a) == 7 and all(math.isfinite(v) for v in a) for a in block))
            self.assertEqual(len(episode["trace"]), 18)
            self.assertTrue(all("objects" in step for step in episode["trace"]))
            self.assertEqual(len(episode["processor_calls"]), 1)
            self.assertEqual(len(episode["processor_calls"][0]), 2)
            self.assertTrue(all(view["matches_untruncated_text"]
                                for view in episode["processor_calls"][0]))

    def test_startup_failure_is_retained(self):
        record = json.loads((DATA / "runs/g03_20261219_oft_context_cpu_smoke_001_failure.json").read_bytes())
        self.assertFalse(record["simulation_started"])
        self.assertEqual(record["status"], "failed_before_simulation")


if __name__ == "__main__":
    unittest.main()
