import hashlib
import json
from pathlib import Path
import unittest

from acaa_goal03.oft_native_loop_parity import protocol_data

ROOT=Path(__file__).resolve().parents[1]
PROTOCOL=ROOT/"research/goal03_language/OFT_NATIVE_LOOP_PARITY_PROTOCOL.json"


class NativeLoopParityProtocolTests(unittest.TestCase):
    def test_locked_scope(self):
        plan,digest=protocol_data(PROTOCOL)
        self.assertEqual(digest,hashlib.sha256(PROTOCOL.read_bytes()).hexdigest())
        self.assertFalse(plan["pretrained_model"])
        self.assertEqual(plan["dtype"],"bfloat16")
        self.assertEqual(plan["wait_steps"],10)
        self.assertEqual(plan["control_steps"] % 8,0)
        self.assertEqual([r["task_id"] for r in plan["tasks"]],list(range(10)))
        self.assertEqual(len({r["bddl_sha256_lf"] for r in plan["tasks"]}),10)


if __name__=="__main__":unittest.main()
