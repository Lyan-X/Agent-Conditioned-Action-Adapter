"""Export independently trained waypoint policies without optimizer state.

The exported policies contain the learned sidecar only. They do not contain
the frozen agent, simulator assets, demonstrations, or private paths.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from waypoint_runtime import WaypointPolicy


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(config):
    generator = torch.Generator().manual_seed(7)
    image = torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8, generator=generator)
    state = torch.zeros(1, 11)
    arm = config["arm"]
    mask = None
    if arm in ("latent", "latent_last"):
        layers = 4 if arm == "latent" else 1
        context = torch.randn(1, layers, 3, config["hidden_size"], generator=generator)
        mask = torch.zeros(1, 3, dtype=torch.bool)
    elif arm in ("text", "subgoal", "generated"):
        context = torch.ones(1, 3, dtype=torch.long)
        mask = torch.zeros(1, 3, dtype=torch.bool)
    elif arm == "structured":
        context = torch.zeros(1, 1, dtype=torch.long)
    else:
        context = None
    return image, state, context, mask


def export(source, output, name):
    if output.exists():
        raise FileExistsError(output)
    original = torch.load(source, map_location="cpu", weights_only=True)
    if original.get("kind") != "waypoint" or original["config"]["arm"] != name:
        raise ValueError("Checkpoint does not match the requested waypoint arm")
    minimal = {key: original[key] for key in ("kind", "model", "config", "vocab", "epoch", "seed")}
    reference = WaypointPolicy(**minimal["config"]).eval()
    reference.load_state_dict(minimal["model"], strict=True)
    with output.open("xb") as stream:
        torch.save(minimal, stream)
    restored = torch.load(output, map_location="cpu", weights_only=True)
    if set(restored) != set(minimal):
        raise ValueError("Unexpected export keys")
    model = WaypointPolicy(**restored["config"]).eval()
    model.load_state_dict(restored["model"], strict=True)
    with torch.inference_mode():
        inputs = probe(minimal["config"])
        if not torch.equal(reference(*inputs), model(*inputs)):
            raise ValueError("Export changed policy outputs")
    return {"source_sha256": sha256(source), "export_sha256": sha256(output),
            "bytes": output.stat().st_size, "seed": minimal["seed"],
            "epoch": minimal["epoch"], "config": minimal["config"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "strict_load_and_cpu_probe": "identical"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", nargs="+", required=True, help="arm=training-checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    entries = [value.split("=", 1) for value in args.checkpoint]
    names = [name for name, _ in entries]
    allowed = {"current", "subgoal", "generated", "text", "structured", "latent", "latent_last"}
    if len(names) != len(set(names)) or set(names) - allowed:
        raise ValueError("Use unique supported arm names")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    manifest = {name: export(Path(source), args.output / (name + ".pt"), name)
                for name, source in entries}
    with (args.output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump({"format": "ACAA waypoint inference sidecar v1", "policies": manifest},
                  stream, indent=2)
        stream.write("\n")
    print("Exported", len(manifest), "verified inference policies")


if __name__ == "__main__":
    main()
