"""Fit the same clean linear context readout on frozen text-only features."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from train_stage2_grounded import train_context


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contexts", required=True, type=Path)
    p.add_argument("--features", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 31])
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    rows = [r for r in json.loads((a.contexts / "manifest.json").read_text())["records"]
            if r["split"] == "train"]
    features = torch.load(a.features, map_location="cpu", weights_only=True)
    x = torch.stack([features[r["key"]] for r in rows])
    y = torch.tensor([r["structured_descriptor"].startswith("farther") for r in rows], dtype=torch.float32)
    report = []
    for seed in a.seeds:
        torch.manual_seed(seed)
        model, loss = train_context((x, y, x.unsqueeze(0)), "cpu", seed, False)
        file = a.output / f"seed_{seed}.pt"
        torch.save({"seed": seed, "model": model.state_dict()}, file)
        report.append({"seed": seed, "training_loss": loss,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
    (a.output / "report.json").write_text(json.dumps({"training_rows": len(rows),
        "reports": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
