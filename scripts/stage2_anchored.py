"""Compare tool-return and final-token conditioning with a fixed grounded controller.

Train only on Stage 1 Task 0 training scenes. Tool spans are recorded by the
actual replay, and select the first task tool response before any archive call.
The selector uses tool identity/order, never the target descriptor at inference.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from policy_runtime import eligible_records
from stage2_evaluate import source_digest, summarize
from stage2_grounded import ContextReadout, pool_context
from train_stage2_grounded import train_context

DESCRIPTORS = ("closer to the plate", "farther from the plate")
CONFIGS = {
    "anchored_tool": ("tool", "all", True),
    "anchored_tool_clean": ("tool", "all", False),
    "anchored_tool_last": ("tool", "last", True),
    "anchored_final_last": ("final", "last", True),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pool(path, row, span, layers):
    if span == "final":
        value = pool_context(path, row).reshape(len(row["layers"]), -1)
    elif span == "tool":
        saved = torch.load(path / (row["key"] + ".pt"), map_location="cpu", weights_only=True)
        if saved["layers"] != row["layers"] or saved["positions"] != row["positions"]:
            raise ValueError("Inconsistent token or layer metadata")
        begin, end = row["tool_span"]
        indices = [i for i, position in enumerate(saved["positions"]) if begin <= position < end]
        if len(indices) != end - begin or not indices:
            raise ValueError("Incomplete actual tool-return span")
        value = saved["states"][:, indices, :].float().mean(1)
    else:
        raise ValueError("Unknown span")
    if layers == "last":
        if row["layers"][-1] != 32:
            raise ValueError("Expected final recorded layer 32")
        value = value[-1:]
    elif layers != "all":
        raise ValueError("Unknown layer selection")
    return value.flatten()


def train(args):
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [r for r in read(args.contexts / "manifest.json")["records"] if r["split"] == "train"]
    if not rows or any(r["task"] != 0 for r in rows if "task" in r):
        raise ValueError("Expected Task 0 training records")
    augmented = []
    for folder in args.augmented:
        mapping = {r["key"]: r for r in read(folder / "manifest.json")["records"]}
        if any(r["key"] not in mapping or mapping[r["key"]]["structured_descriptor"] != r["structured_descriptor"]
               for r in rows):
            raise ValueError("Unaligned augmentation")
        augmented.append((folder, [mapping[r["key"]] for r in rows]))
    labels = torch.tensor([r["structured_descriptor"].startswith("farther") for r in rows], dtype=torch.float32)
    features = {}
    for span, layers in {(x[0], x[1]) for x in CONFIGS.values()}:
        clean = torch.stack([pool(args.contexts, r, span, layers) for r in rows])
        aug = torch.stack([torch.stack([pool(folder, r, span, layers) for r in rs])
                           for folder, rs in augmented])
        features[(span, layers)] = (clean, labels, aug)
    reports = []
    for seed in args.seeds:
        models, losses = {}, {}
        for mode, (span, layers, robust) in CONFIGS.items():
            torch.manual_seed(seed)
            model, loss = train_context(features[(span, layers)], "cpu", seed, robust)
            models[mode] = model.state_dict()
            losses[mode] = loss
        path = args.output / f"seed_{seed}.pt"
        torch.save({"seed": seed, "models": models}, path)
        reports.append({"seed": seed, "losses": losses, "sha256": digest(path)})
    result = {"training_scenes": sorted({r["initial"] for r in rows}), "records": len(rows),
              "configurations": CONFIGS, "epochs": 120, "regularization": 0.01,
              "consistency_weight": 0.2, "augmentation": ["metadata", "format"],
              "source_sha256": source_digest(Path(__file__)), "seeds": reports}
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def evaluate(args):
    torch.set_num_threads(1)
    rr = read(args.rollouts / "report.json")
    if rr["run"]["checkpoint_sha256"] != digest(args.checkpoint):
        raise ValueError("Grounded controller differs from physical rollouts")
    saved = torch.load(args.readout, map_location="cpu", weights_only=True)
    if saved["seed"] != rr["seed"]:
        raise ValueError("Readout seed mismatch")
    cache = {}
    for line in (args.rollouts / "rollouts.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = (row["initial"], row["commanded_descriptor"])
        if key in cache:
            raise ValueError("Duplicate physical rollout")
        cache[key] = row
    args.output.mkdir(parents=True, exist_ok=False)
    for spec in args.contexts:
        variant, folder = spec.split("=", 1)
        if not variant.replace("_", "").isalnum():
            raise ValueError("Invalid variant")
        folder = Path(folder)
        all_rows = [r for r in eligible_records(read(folder / "manifest.json")) if r["split"] == "test"]
        rows = [r for r in all_rows if all((r["initial"], d) in cache for d in DESCRIPTORS)]
        if not rows:
            raise ValueError("No matching test scenes")
        features = {(span, layers): torch.stack([pool(folder, r, span, layers) for r in rows])
                    for span, layers in {(v[0], v[1]) for v in CONFIGS.values()}}
        for mode, (span, layers, _) in CONFIGS.items():
            x = features[(span, layers)]
            model = ContextReadout(x.shape[-1])
            model.load_state_dict(saved["models"][mode])
            with torch.inference_mode():
                scores = model(x).tolist()
            episodes = []
            for row, score in zip(rows, scores):
                choice = DESCRIPTORS[int(score >= 0)]
                physical = cache[(row["initial"], choice)]
                episodes.append({"initial": row["initial"], "family": row["family"],
                    "descriptor": row["structured_descriptor"],
                    **physical["outcomes"][row["structured_descriptor"]],
                    "first_action": physical["first_action"], "predicted_far": score >= 0,
                    "selected_descriptor": choice, "selected_target": physical["selected_target"],
                    "predicted_pixels": physical["predicted_pixels"], "rollout_key": [row["initial"], choice]})
            dest = args.output / (variant + "_" + mode)
            dest.mkdir()
            run = {"mode": mode, "split": "test", "task": rr["run"]["task"], "guard": rr["run"]["guard"],
                   "checkpoint_sha256": digest(args.checkpoint), "readout_sha256": digest(args.readout),
                   "context_sha256": digest(folder / "manifest.json"),
                   "rollouts_sha256": digest(args.rollouts / "rollouts.jsonl"),
                   "materialization_source_sha256": source_digest(Path(__file__)), "variant": variant,
                   "unmatched_context_rows": len(all_rows) - len(rows),
                   "trajectory_reuse": "Exact binary-choice controller input, scored for the intended target"}
            (dest / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
            (dest / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes), encoding="utf-8")
            report = {"seed": rr["seed"], "run": run, "summary": summarize(episodes), "episodes": len(episodes)}
            (dest / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print("materialized", variant, mode, rr["seed"], len(episodes), flush=True)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train")
    for key in ("contexts", "output"):
        t.add_argument("--" + key, type=Path, required=True)
    t.add_argument("--augmented", type=Path, nargs="+", required=True)
    t.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    e = commands.add_parser("evaluate")
    for key in ("rollouts", "checkpoint", "readout", "output"):
        e.add_argument("--" + key, type=Path, required=True)
    e.add_argument("--contexts", nargs="+", required=True)
    args = parser.parse_args()
    (train if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()
