"""Evaluate fixed tool-span readouts on diagnostic tasks without simulating.

This measures descriptor decoding, not closed-loop success or causal use.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from stage2_anchored import CONFIGS, pool
from stage2_grounded import ContextReadout, pool_context

VARIANTS = ("clean", "metadata", "format", "paraphrase", "history", "position",
            "distractor_tool", "distractor_object")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", nargs="+", required=True, help="task=clean_directory,variant_directory")
    p.add_argument("--anchored", type=Path, required=True)
    p.add_argument("--grounded", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    seeds = (7, 19, 31)
    anchored, grounded = {}, {}
    for seed in seeds:
        anchored[seed] = torch.load(a.anchored / f"seed_{seed}.pt", weights_only=True)["models"]
        grounded[seed] = torch.load(a.grounded / f"seed_{seed}.pt", weights_only=True)["robust"]
    results = []
    for spec in a.task:
        task, paths = spec.split("=", 1)
        clean, variants = map(Path, paths.split(",", 1))
        for variant in VARIANTS:
            folder = clean if variant == "clean" else variants / variant
            rows = [r for r in read(folder / "manifest.json")["records"] if r["split"] == "test"]
            labels = torch.tensor([r["structured_descriptor"].startswith("farther") for r in rows])
            features = {(span, layers): torch.stack([pool(folder, r, span, layers) for r in rows])
                        for span, layers in {(v[0], v[1]) for v in CONFIGS.values()}}
            final = torch.stack([pool_context(folder, r) for r in rows])
            for mode in (*CONFIGS, "latent_invariant"):
                x = final if mode == "latent_invariant" else features[CONFIGS[mode][:2]]
                per_seed = {}
                for seed in seeds:
                    state = grounded[seed] if mode == "latent_invariant" else anchored[seed][mode]
                    model = ContextReadout(x.shape[-1])
                    model.load_state_dict(state)
                    with torch.inference_mode():
                        correct = (model(x) >= 0) == labels
                    counts = {"all": {"correct": int(correct.sum()), "n": len(rows)}}
                    for family in sorted({r["family"] for r in rows}):
                        indices = [i for i, r in enumerate(rows) if r["family"] == family]
                        counts[family] = {"correct": int(correct[indices].sum()), "n": len(indices)}
                    per_seed[str(seed)] = counts
                results.append({"task": int(task), "variant": variant, "mode": mode, "per_seed": per_seed,
                                "manifest_sha256": digest(folder / "manifest.json")})
    report = {"scope": "Diagnostic descriptor decoding; not causal utilization or closed-loop success",
              "results": results}
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
