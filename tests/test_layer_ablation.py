import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from policy_runtime import context_bank


class LayerAblationTests(unittest.TestCase):
    def test_last_layer_is_selected(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            path = Path(directory)
            states = torch.arange(4 * 3 * 5).reshape(4, 3, 5)
            torch.save({"states": states}, path / "sample.pt")
            rows = [{"key": "sample"}]
            full, _ = context_bank(rows, "latent", path, {})
            last, mask = context_bank(rows, "latent_last", path, {})
            self.assertTrue(torch.equal(last[0, 0], full[0, -1]))
            self.assertFalse(mask.any())


if __name__ == "__main__":
    unittest.main()
