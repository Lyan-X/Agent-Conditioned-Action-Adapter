"""Tests for recorded tool-span selection."""
import tempfile
import unittest
from pathlib import Path

import torch

from stage2_anchored import pool


class AnchoredTests(unittest.TestCase):
    def test_tool_and_final_are_distinct_and_layer_selection_is_explicit(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            positions = [2, 3, 4, 10, 11]
            layers = [8, 16, 24, 32]
            states = torch.arange(4 * 5 * 3).reshape(4, 5, 3).float()
            row = {"key": "test", "positions": positions, "layers": layers, "tool_span": [2, 5]}
            torch.save({"states": states, "positions": positions, "layers": layers}, folder / "test.pt")
            self.assertTrue(torch.equal(pool(folder, row, "tool", "all"), states[:, :3].mean(1).flatten()))
            self.assertTrue(torch.equal(pool(folder, row, "tool", "last"), states[-1, :3].mean(0)))
            self.assertTrue(torch.equal(pool(folder, row, "final", "last"), states[-1, 3:].mean(0)))
            with self.assertRaises(ValueError):
                pool(folder, {**row, "tool_span": [2, 6]}, "tool", "all")

    def test_reject_misaligned_span_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            torch.save({"states": torch.ones(1, 1, 2), "positions": [2], "layers": [32]}, folder / "test.pt")
            row = {"key": "test", "positions": [3], "layers": [32], "tool_span": [2, 3]}
            with self.assertRaises(ValueError):
                pool(folder, row, "tool", "all")


if __name__ == "__main__":
    unittest.main()
