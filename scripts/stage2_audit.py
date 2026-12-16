"""Audit Stage 1 manifests, cached states and expert actions without a GPU."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from waypoint_runtime import recover_goals

DESCRIPTORS = ("closer to the plate", "farther from the plate")
NAMES = {"akita_black_bowl_1", "akita_black_bowl_2"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(demos, contexts, nuisance=None):
    manifest = read(demos / "manifest.json")
    context = read(contexts / "manifest.json")
    issues, scenes, counts = [], {}, Counter()
    records = manifest["records"]
    lookup = {}
    for row in records:
        key = (row["initial"], row["descriptor"])
        if key in lookup:
            issues.append("duplicate_demo")
        lookup[key] = row
        if row["descriptor"] not in DESCRIPTORS or row["target"] not in NAMES:
            issues.append("invalid_target")
        image = np.asarray(Image.open(demos / "scenes" / f'{row["initial"]:03}.png').convert("RGB"))
        if hashlib.sha256(image.tobytes()).hexdigest() != row["image_sha256"]:
            issues.append("scene_hash")
        with np.load(demos / "demos" / row["demo"], allow_pickle=False) as data:
            states, actions, images, phases = (data[k] for k in ("states", "actions", "images", "phases"))
            if not np.isfinite(states).all() or not np.isfinite(actions).all() or np.abs(actions).max() > 1.00001:
                issues.append("invalid_action_or_state")
            try:
                goals = recover_goals(states, actions, phases)
            except ValueError:
                issues.append("goal_recovery")
                goals = np.zeros((len(actions), 3))
            scenes.setdefault(str(row["initial"]), {})[row["descriptor"]] = {
                "target": row["target"], "split": row["split"], "success": row["outcome"]["success"],
                "initial_state": states[0].tolist(), "first_action": actions[0].tolist(),
                "first_goal": goals[0].tolist(), "initial_rgb_sha256": hashlib.sha256(images[0].tobytes()).hexdigest()}
        counts["demos"] += 1
    for pair in scenes.values():
        if set(pair) != set(DESCRIPTORS):
            issues.append("incomplete_manifest_pair")
            continue
        a, b = (pair[d] for d in DESCRIPTORS)
        if a["target"] == b["target"]:
            issues.append("same_object")
        if a["initial_rgb_sha256"] != b["initial_rgb_sha256"] or not np.allclose(
                a["initial_state"], b["initial_state"], atol=1e-6):
            issues.append("pair_initial_mismatch")
        if a["split"] != b["split"]:
            issues.append("pair_split_mismatch")
        counts["pairs"] += 1
    variants = [(contexts, context)]
    if nuisance:
        variants.append((nuisance, read(nuisance / "manifest.json")))
    for folder, data in variants:
        if data["layers"] != [8, 16, 24, 32]:
            issues.append("layer_indices")
        for row in data["records"]:
            descriptor = row["structured_descriptor"]
            demo = lookup.get((row["initial"], descriptor))
            if not demo or row["demo"] != demo["demo"] or row["split"] != demo["split"]:
                issues.append("context_demo_alignment")
            result_descriptor = row["result"].get("assigned_bowl", row["result"].get("inspected_bowl"))
            if result_descriptor != descriptor:
                issues.append("tool_result_alignment")
            saved = torch.load(folder / (row["key"] + ".pt"), map_location="cpu", weights_only=True)
            pos, ids, states = saved["positions"], saved["token_ids"], saved["states"]
            begin, end = row["tool_span"]
            if (pos != row["positions"] or len(pos) != len(ids) or states.shape != (4, len(pos), 2560)
                    or saved["layers"] != data["layers"] or not set(range(begin, end)).issubset(pos)
                    or not torch.isfinite(states).all()):
                issues.append("feature_contract")
            counts["feature_records"] += 1
            counts["feature_" + row["family"]] += 1
    return {"task": manifest["task"], "counts": dict(counts), "issues": dict(Counter(issues)),
            "context_failures": len(context["failures"]), "scenes": scenes}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--nuisance", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    result = audit(args.demos, args.contexts, args.nuisance)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "scenes"}))
    if result["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
