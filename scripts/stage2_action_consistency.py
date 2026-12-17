"""Measure initial action and waypoint consistency on recorded context pairs.

This CPU-only analysis uses fixed initial observations. It does not measure
closed-loop success. The goal proxy is evaluated against the expert approach
waypoint, with the same offset used in the Stage 2 causal diagnostics.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from policy_runtime import context_bank, eligible_records
from stage2_anchored import pool
from stage2_evaluate import load_grounded
from stage2_grounded import ContextReadout, keypoints, pool_context, select_world
from stage2_relative_control import RelativeController
from waypoint_runtime import WaypointPolicy

VARIANTS = ("clean", "metadata", "format", "paraphrase", "history", "position",
            "distractor_tool", "distractor_object")
DESCRIPTORS = ("closer to the plate", "farther from the plate")
OFFSET = np.array([0., 0.04, 0.12])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def action_from_goal(goal, state, grip):
    delta = ((goal - state[:3]) / 0.05).clamp(-1, 1)
    return torch.cat((delta, torch.zeros_like(delta), grip.reshape(1)))


def distance(left, right):
    return float(np.linalg.norm(np.asarray(left) - np.asarray(right)))


def response(near, far):
    expected = np.asarray(far["expert_goal"]) - np.asarray(near["expert_goal"])
    observed = np.asarray(far["goal"]) - np.asarray(near["goal"])
    return {"goal_change_m": float(np.linalg.norm(observed)),
            "goal_change_error_m": float(np.linalg.norm(observed - expected)),
            "action_change_l2": distance(near["action"], far["action"]),
            "both_nearest_correct": near["nearest_correct"] and far["nearest_correct"]}


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["task"], row["variant"], row["mode"], row["seed"], row["family"])].append(row)
    output = []
    for group, rows in sorted(groups.items()):
        by_scene = defaultdict(dict)
        for row in rows:
            by_scene[row["initial"]][row["descriptor"]] = row
        paired = [response(x[DESCRIPTORS[0]], x[DESCRIPTORS[1]])
                  for x in by_scene.values() if set(x) == set(DESCRIPTORS)]
        nuisance = [r for r in rows if r["variant"] != "clean"]
        def mean(values):
            return float(np.mean(values)) if values else None
        output.append({"group": list(group), "assignments": len(rows), "scene_pairs": len(paired),
            "nearest_correct": sum(r["nearest_correct"] for r in rows),
            "mean_goal_error_m": mean([r["goal_error_m"] for r in rows]),
            "nuisance_mean_goal_change_m": mean([r["clean_goal_change_m"] for r in nuisance]),
            "nuisance_mean_action_change_l2": mean([r["clean_action_change_l2"] for r in nuisance]),
            "nuisance_identical_actions": sum(r["clean_action_change_l2"] <= 1e-6 for r in nuisance),
            "relevant_mean_goal_change_m": mean([r["goal_change_m"] for r in paired]),
            "relevant_mean_goal_change_error_m": mean([r["goal_change_error_m"] for r in paired]),
            "relevant_mean_action_change_l2": mean([r["action_change_l2"] for r in paired]),
            "relevant_both_nearest_correct": sum(r["both_nearest_correct"] for r in paired)})
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", nargs="+", required=True, help="id=demos,clean,variant_root,scene_report")
    for name in ("grounded", "anchored", "relative", "stage1", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError("Use a new output")
    started, cpu_started = time.perf_counter(), time.process_time()
    torch.set_num_threads(1)
    ck = torch.load(a.stage1, map_location="cpu", weights_only=True)
    stage1 = WaypointPolicy(**ck["config"]).eval()
    stage1.load_state_dict(ck["model"])
    models = {}
    for seed in (7, 19, 31):
        visual, controller, plain, robust, matrix, _ = load_grounded(a.grounded / f"seed_{seed}.pt", "cpu")
        anchor = torch.load(a.anchored / f"seed_{seed}.pt", map_location="cpu", weights_only=True)["models"]
        readouts = {}
        for mode in ("anchored_tool", "anchored_tool_clean", "anchored_tool_last"):
            model = ContextReadout(anchor[mode]["mean"].numel()).eval()
            model.load_state_dict(anchor[mode])
            readouts[mode] = model
        rel = torch.load(a.relative / f"seed_{seed}.pt", map_location="cpu", weights_only=True)
        relative = RelativeController().eval()
        relative.load_state_dict(rel["controller"])
        models[seed] = (visual, controller, plain, robust, matrix, readouts, relative)
    records, sources = [], {}
    with torch.inference_mode():
        for spec in a.task:
            task, paths = spec.split("=", 1)
            demos, clean, variants, scene_report = map(Path, paths.split(","))
            truth = {(r["initial"], r["descriptor"]): r for r in read(scene_report)["rows"]}
            sources[task] = {"scene_report_sha256": digest(scene_report)}
            baseline = {}
            for variant in VARIANTS:
                folder = clean if variant == "clean" else variants / variant
                manifest = folder / "manifest.json"
                sources[task][variant + "_manifest_sha256"] = digest(manifest)
                rows = [r for r in eligible_records(read(manifest)) if r["split"] == "test"]
                bank, mask = context_bank(rows, "latent", folder, ck["vocab"])
                final = torch.stack([pool_context(folder, r) for r in rows])
                tool = torch.stack([pool(folder, r, "tool", "all") for r in rows])
                tool_last = torch.stack([pool(folder, r, "tool", "last") for r in rows])
                for i, row in enumerate(rows):
                    desc = row["structured_descriptor"]
                    other = DESCRIPTORS[1 - DESCRIPTORS.index(desc)]
                    with np.load(demos / "demos" / row["demo"], allow_pickle=False) as demo:
                        image, state = demo["images"][0], demo["states"][0]
                    x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
                    s = torch.tensor([*state.tolist(), -1., 0.])
                    target = np.asarray(truth[(row["initial"], desc)]["target_world"])
                    alternate = np.asarray(truth[(row["initial"], other)]["target_world"])
                    candidates = []
                    raw = stage1.predict(x, s[None], bank[i:i+1].float(), mask[i:i+1])[0, 0]
                    candidates.append(("stage1_latent", 0, raw[:3] * stage1.goal_scale + stage1.goal_center,
                                       torch.tanh(raw[3] / 2)))
                    for seed, (visual, control, plain, robust, matrix, readouts, relative) in models.items():
                        scores = {"latent_plain": plain(final[i:i+1])[0],
                                  "latent_invariant": robust(final[i:i+1])[0],
                                  "anchored_tool": readouts["anchored_tool"](tool[i:i+1])[0],
                                  "anchored_tool_clean": readouts["anchored_tool_clean"](tool[i:i+1])[0],
                                  "anchored_tool_last": readouts["anchored_tool_last"](tool_last[i:i+1])[0]}
                        scores["relative_anchored"] = scores["anchored_tool"]
                        pixels = keypoints(visual(x))[0]
                        for mode, score in scores.items():
                            goal_target, plate = select_world(pixels, matrix, bool(score >= 0))
                            t, q = torch.from_numpy(goal_target)[None], torch.from_numpy(plate)[None]
                            model = relative if mode == "relative_anchored" else control
                            raw = model(s[None], t, q)[0]
                            goal = (s[:3] + raw[:3] * model.scale if mode == "relative_anchored"
                                    else raw[:3] * model.scale + model.center)
                            candidates.append((mode, seed, goal, torch.tanh(raw[3] / 2)))
                    for mode, seed, goal, grip in candidates:
                        action = action_from_goal(goal, s, grip).numpy().tolist()
                        goal = goal.numpy().tolist()
                        key = (row["initial"], row["family"], desc, mode, seed)
                        if variant == "clean":
                            baseline[key] = (goal, action)
                        if key not in baseline:
                            raise ValueError("Unmatched clean context")
                        projected = np.asarray(goal) - OFFSET
                        records.append({"task": int(task), "variant": variant, "mode": mode, "seed": seed,
                            "initial": row["initial"], "family": row["family"], "descriptor": desc,
                            "goal": goal, "action": action, "expert_goal": (target + OFFSET).tolist(),
                            "goal_error_m": distance(goal, target + OFFSET),
                            "nearest_correct": bool(distance(projected[:2], target[:2]) < distance(projected[:2], alternate[:2])),
                            "clean_goal_change_m": distance(goal, baseline[key][0]),
                            "clean_action_change_l2": distance(action, baseline[key][1])})
    report = {"scope": "Fixed initial observation. Action differences use normalized 7D commands. "
              "Waypoint errors use the expert approach offset. This is offline analysis.",
              "source_sha256": digest(Path(__file__)), "sources": sources,
              "resources": {"wall_seconds": time.perf_counter() - started,
                            "process_cpu_seconds": time.process_time() - cpu_started,
                            "gpu_used": False, "torch_threads": 1},
              "summary": summarize(records), "records": records}
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
