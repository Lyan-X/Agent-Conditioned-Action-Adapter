import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from acaa_goal03.openvla_bridge import (action_values, canonical_pci, compare_traces,
                                        run_thin, TraceEnv, verify_checkpoint)


class ImageLike:
    def tobytes(self):
        return b"test"


class FakeEnv:
    def reset(self):
        self.n = 0

    def set_init_state(self, state):
        return {"robot0_eef_pos": [0, 0, 0]}

    def step(self, action):
        self.n += 1
        return {"robot0_eef_pos": [self.n, 0, 0]}, 0, self.n == 4, {}


class BridgeTests(unittest.TestCase):
    def test_actions_and_pci(self):
        self.assertEqual(canonical_pci("00000000:0a:01.0"), "0000:0a:01.0")
        with self.assertRaises(ValueError):
            action_values([0] * 6)
        with self.assertRaises(ValueError):
            action_values([float("nan")] * 7)

    def test_thin_chunk_and_trace(self):
        cfg = SimpleNamespace(num_steps_wait=1, model_family="openvla", num_open_loop_steps=2)
        env = TraceEnv(FakeEnv())
        calls = []
        def infer(obs, text):
            calls.append(text)
            return [[0] * 7, [1] * 7]
        prepare = lambda obs: ({k: ImageLike() for k in ("full_image", "wrist_image", "state")}, None)
        result = run_thin(cfg, env, None, "test", prepare, infer, lambda a, _: a,
                          lambda _: [0] * 7, 10)
        self.assertTrue(result["success"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(env.trace), 4)
        self.assertEqual(len(result["first_block"]), 2)
        self.assertIsNone(compare_traces(env.trace, env.trace))
        changed = [dict(x) for x in env.trace]
        changed[2] = dict(changed[2], action=[2] * 7)
        self.assertEqual(compare_traces(env.trace, changed), {"step": 2, "field": "action"})

    def test_bad_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "lock.json"
            lock.write_text('{"revision":"wrong","files":[]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_checkpoint(tmp, lock)


if __name__ == "__main__":
    unittest.main()
