import unittest

import torch

from acaa.adapter import ActionAdapter

torch.set_num_threads(1)


def make_adapter():
    torch.manual_seed(5)
    return ActionAdapter(
        hidden_size=32,
        vision_size=24,
        state_size=8,
        action_dim=7,
        horizon=8,
        width=64,
        heads=4,
        decoder_layers=2,
        max_context_layers=4,
    )


class AdapterTests(unittest.TestCase):
    def test_adapter_outputs_finite_action_chunk_from_multiple_layers(self):
        model = make_adapter()
        states = [torch.randn(2, 11, 32), torch.randn(2, 11, 32)]
        vision = torch.randn(2, 6, 24)
        proprio = torch.randn(2, 8)

        output = model(states, vision, proprio)

        self.assertEqual(tuple(output.shape), (2, 8, 7))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_adapter_accepts_no_agent_context_baseline(self):
        model = make_adapter()
        output = model(None, torch.randn(1, 4, 24), torch.randn(1, 8))
        self.assertEqual(tuple(output.shape), (1, 8, 7))
        self.assertTrue(torch.isfinite(output).all().item())

    def test_gradient_updates_adapter_parameters(self):
        model = make_adapter()
        hidden = torch.randn(2, 2, 11, 32)
        vision = torch.randn(2, 6, 24)
        proprio = torch.randn(2, 8)
        target = torch.randn(2, 8, 7)

        prediction = model(hidden, vision, proprio)
        loss = (prediction - target).abs().mean()
        loss.backward()

        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(grads)
        self.assertTrue(all(g is not None and torch.isfinite(g).all().item() for g in grads))


if __name__ == "__main__":
    unittest.main()
