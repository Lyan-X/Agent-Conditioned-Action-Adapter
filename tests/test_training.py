from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from acaa.policy.training import (
    extract_frozen_hidden_states,
    load_adapter_checkpoint,
    masked_l1_action_loss,
    save_adapter_checkpoint,
)

torch.set_num_threads(1)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 5)

    def forward(self, input_values, output_hidden_states, use_cache):
        first = self.projection(input_values)
        second = first + 1.0
        return SimpleNamespace(hidden_states=(input_values, first, second))


class TrainingTests(unittest.TestCase):
    def test_extract_freezes_backbone_and_returns_detached_requested_layers(self):
        model = TinyBackbone()
        inputs = torch.randn(2, 4, 3, requires_grad=True)

        selected = extract_frozen_hidden_states(model, {"input_values": inputs}, [1, 2])

        self.assertEqual([tuple(t.shape) for t in selected], [(2, 4, 5), (2, 4, 5)])
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertTrue(all(not t.requires_grad for t in selected))
        self.assertIsNone(inputs.grad)

    def test_masked_action_loss_and_empty_mask_validation(self):
        prediction = torch.tensor([[[0.0, 2.0], [3.0, 4.0]]])
        target = torch.zeros_like(prediction)
        mask = torch.tensor([[True, False]])

        loss = masked_l1_action_loss(prediction, target, mask)
        self.assertTrue(torch.isclose(loss, torch.tensor(1.0)).item())

        with self.assertRaisesRegex(ValueError, "at least one"):
            masked_l1_action_loss(prediction, target, torch.zeros_like(mask))

    def test_checkpoint_round_trip(self):
        original = nn.Linear(4, 2)
        sample = torch.randn(3, 4)
        expected = original(sample)
        output_dir = Path(__file__).resolve().parents[1] / "outputs"
        with TemporaryDirectory(dir=str(output_dir)) as temp_dir:
            path = Path(temp_dir) / "adapter.pt"
            save_adapter_checkpoint(str(path), original, {"seed": 13, "run": "P0_smoke"})
            restored = nn.Linear(4, 2)
            metadata = load_adapter_checkpoint(str(path), restored)

        self.assertEqual(metadata, {"seed": 13, "run": "P0_smoke"})
        self.assertTrue(torch.equal(restored(sample), expected))


if __name__ == "__main__":
    unittest.main()
