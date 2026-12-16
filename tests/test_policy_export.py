import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from export_policies import export
from waypoint_runtime import WaypointPolicy


class ExportTests(unittest.TestCase):
    def test_export_removes_optimizer_and_preserves_policy(self):
        torch.set_num_threads(2)
        config = dict(arm="current", vocab_size=2, width=32, hidden_size=2560)
        model = WaypointPolicy(**config)
        (ROOT / ".tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / ".tmp") as directory:
            source = Path(directory) / "source.pt"
            output = Path(directory) / "current.pt"
            torch.save({"kind": "waypoint", "model": model.state_dict(), "config": config,
                        "vocab": {"<pad>": 0, "<unk>": 1}, "epoch": 1, "seed": 7,
                        "optimizer": {"state": {}}}, source)
            result = export(source, output, "current")
            self.assertEqual(result["strict_load_and_cpu_probe"], "identical")
            self.assertNotIn("optimizer", torch.load(output, weights_only=True))
            with self.assertRaises(FileExistsError):
                export(source, output, "current")


if __name__ == "__main__":
    unittest.main()
