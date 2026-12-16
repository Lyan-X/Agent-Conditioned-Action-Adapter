import sys
import unittest
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from policy_runtime import context_bank, generated_tokens, vocabulary
from waypoint_runtime import WaypointPolicy

class GeneratedSubgoalTests(unittest.TestCase):
    def test_empty_and_nonempty_generated_contexts(self):
        rows = [{"text": "tool: assigned", "generated_subgoal": "Move nearer."},
                {"text": "tool: assigned", "generated_subgoal": ""}]
        vocab = vocabulary(rows, include_generated=True)
        bank, mask = context_bank(rows, "generated", Path("."), vocab)
        self.assertEqual(generated_tokens(rows[1]), ["<empty>"])
        self.assertEqual(bank[1, 0].item(), vocab["<empty>"])
        self.assertEqual(mask[1].sum().item(), bank.shape[1] - 1)
        model = WaypointPolicy("generated", len(vocab)).eval()
        with torch.no_grad():
            output = model(torch.zeros(2, 3, 64, 64), torch.zeros(2, 11), bank, mask)
        self.assertEqual(tuple(output.shape), (2, 8, 7))
        self.assertTrue(torch.isfinite(output).all())

if __name__ == "__main__":
    unittest.main()
