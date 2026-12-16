"""Materialize paired context evaluations from measured grounded trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from policy_runtime import eligible_records
from stage2_evaluate import load_grounded, source_digest, summarize
from stage2_grounded import ContextReadout, pool_context

DESCRIPTORS = ("closer to the plate", "farther from the plate")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for key in ("rollouts", "checkpoint", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--contexts", required=True, nargs="+", help="variant=directory")
    p.add_argument("--text-features", type=Path)
    p.add_argument("--text-readout", type=Path)
    p.add_argument("--modes", nargs="+", choices=("latent_plain", "latent_invariant", "pretrained_text"))
    a = p.parse_args()
    torch.set_num_threads(1)
    rr = json.loads((a.rollouts / "report.json").read_text())
    if rr["run"]["checkpoint_sha256"] != digest(a.checkpoint):
        raise ValueError("Checkpoint differs from physical rollouts")
    cache = {}
    for line in (a.rollouts / "rollouts.jsonl").read_text().splitlines():
        row = json.loads(line)
        key = (row["initial"], row["commanded_descriptor"])
        if key in cache:
            raise ValueError("Duplicate physical rollout")
        cache[key] = row
    _, _, plain, robust, _, seed = load_grounded(a.checkpoint, "cpu")
    if rr["seed"] != seed:
        raise ValueError("Seed mismatch")
    if bool(a.text_features) != bool(a.text_readout):
        raise ValueError("Text features and readout must be supplied together")
    modes = a.modes or (["latent_plain", "latent_invariant"] + (["pretrained_text"] if a.text_features else []))
    if "pretrained_text" in modes and not a.text_features:
        raise ValueError("Pretrained text mode requires text features and readout")
    if a.text_features and len(a.contexts) != 1:
        raise ValueError("Text features must match a single context source")
    a.output.mkdir(parents=True, exist_ok=False)
    for spec in a.contexts:
        variant, source = spec.split("=", 1)
        if not variant.replace("_", "").isalnum():
            raise ValueError("Invalid variant name")
        folder = Path(source)
        manifest = json.loads((folder / "manifest.json").read_text())
        all_rows = [r for r in eligible_records(manifest) if r["split"] == "test"]
        rows = [r for r in all_rows if all((r["initial"], d) in cache for d in DESCRIPTORS)]
        if not rows:
            raise ValueError("No context rows match physical rollouts")
        features = torch.stack([pool_context(folder, r) for r in rows])
        with torch.inference_mode():
            logits = {"latent_plain": plain(features).numpy(), "latent_invariant": robust(features).numpy()}
        if a.text_features:
            saved = torch.load(a.text_readout, map_location="cpu", weights_only=True)
            if saved["seed"] != seed:
                raise ValueError("Text and grounded seeds differ")
            features = torch.load(a.text_features, map_location="cpu", weights_only=True)
            readout = ContextReadout(saved["model"]["mean"].numel())
            readout.load_state_dict(saved["model"])
            with torch.inference_mode():
                logits["pretrained_text"] = readout(torch.stack([features[r["key"]] for r in rows])).numpy()
        for mode, scores in logits.items():
            if mode not in modes:
                continue
            episodes = []
            for row, score in zip(rows, scores):
                choice = DESCRIPTORS[int(score >= 0)]
                physical = cache[(row["initial"], choice)]
                outcome = physical["outcomes"][row["structured_descriptor"]]
                episodes.append({"initial": row["initial"], "family": row["family"],
                    "descriptor": row["structured_descriptor"], **outcome,
                    "first_action": physical["first_action"], "predicted_far": bool(score >= 0),
                    "selected_descriptor": choice, "selected_target": physical["selected_target"],
                    "predicted_pixels": physical["predicted_pixels"],
                    "rollout_key": [row["initial"], choice]})
            dest = a.output / (variant + "_" + mode)
            dest.mkdir()
            run = {"mode": mode, "split": "test", "task": rr["run"]["task"], "guard": rr["run"]["guard"],
                "checkpoint_sha256": digest(a.checkpoint), "context_sha256": digest(folder / "manifest.json"),
                "rollouts_sha256": digest(a.rollouts / "rollouts.jsonl"),
                "materialization_source_sha256": source_digest(Path(__file__)),
                "text_features_sha256": digest(a.text_features) if a.text_features else None,
                "text_readout_sha256": digest(a.text_readout) if a.text_readout else None,
                "variant": variant, "unmatched_context_rows": len(all_rows) - len(rows),
                "trajectory_reuse": "Exact binary-choice controller input, scored for the intended target"}
            (dest / "run.json").write_text(json.dumps(run, indent=2) + "\n")
            (dest / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
            report = {"seed": seed, "run": run, "summary": summarize(episodes), "episodes": len(episodes)}
            (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print("materialized", variant, mode, seed, len(episodes), flush=True)


if __name__ == "__main__":
    main()
