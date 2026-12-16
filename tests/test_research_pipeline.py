"""CPU checks for the experimental policy interface."""
import unittest
import torch
from scripts.policy_runtime import Policy, eligible_records, gripper_history, tokens


class PipelineTests(unittest.TestCase):
    def test_observable_gripper_history(self):
        actions = [[0] * 6 + [x] for x in (-1, -1, 1, 1, -1)]
        self.assertEqual(gripper_history(actions),
                         [[-1, 0], [-1, 1/12], [-1, 2/12], [1, 1/12], [1, 2/12]])

    def test_pairs_require_both_contexts(self):
        rows = [{"initial": 0, "family": "tool", "structured_descriptor": d}
                for d in ("closer to the plate", "farther from the plate")]
        self.assertEqual(len(eligible_records({"records": rows})), 2)
        self.assertEqual(eligible_records({"records": rows[:1]}), [])

    def test_policy_arms(self):
        torch.set_num_threads(1)
        image = torch.zeros(2, 3, 64, 64, dtype=torch.uint8)
        state = torch.zeros(2, 11)
        for arm, ctx in (("current", None), ("structured", torch.zeros(2, 1, dtype=torch.long)),
                         ("text", torch.zeros(2, 3, dtype=torch.long)),
                         ("latent", torch.zeros(2, 4, 3, 16))):
            model = Policy(arm, vocab_size=4, width=32, hidden_size=16)
            out = model(image, state, ctx)
            self.assertEqual(tuple(out.shape), (2, 8, 7))
            self.assertTrue(torch.isfinite(out).all())

    def test_text_tokens(self):
        self.assertEqual(tokens("Move the bowl."), ["move", "the", "bowl", "."])


if __name__ == "__main__":
    unittest.main()
