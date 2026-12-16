"""Simulate both possible grounded choices and score both intended targets.

The candidate's context enters its controller only through a binary choice.
These physical trajectories can therefore be reused for every context that
produces the same choice, with scoring against the actual intended target.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from evaluate_policy import decode
from lift_diagnostics import LiftDetector
from stage2_evaluate import Stage2Simulator, load_grounded, source_digest, source_hashes
from stage2_grounded import keypoints, select_world
from waypoint_runtime import ReleaseGuard


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def success_at(position, plate):
    delta = np.asarray(position) - np.asarray(plate)
    return bool(np.linalg.norm(delta[:2]) < 0.06 and -0.01 < delta[2] < 0.10)


def main():
    p = argparse.ArgumentParser()
    for key in ("demos", "checkpoint", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--exclude-scenes", type=int, nargs="*", default=[])
    p.add_argument("--max-pairs", type=int)
    p.add_argument("--no-guard", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    dm = json.loads((a.demos / "manifest.json").read_text())
    by_scene = defaultdict(dict)
    for row in dm["records"]:
        if row["split"] == "test" and row["outcome"]["success"] and row["initial"] not in a.exclude_scenes:
            by_scene[row["initial"]][row["descriptor"]] = row["target"]
    scenes = sorted(i for i, pair in by_scene.items() if len(pair) == 2)
    if a.max_pairs:
        scenes = scenes[:a.max_pairs]
    if not scenes:
        raise ValueError("No complete expert pairs")
    fingerprint = {"task": dm["task"], "guard": not a.no_guard, "scenes": scenes, "max_steps": 180,
        "stable_checks": 10, "demo_sha256": digest(a.demos / "manifest.json"),
        "checkpoint_sha256": digest(a.checkpoint), "source_sha256": source_digest(Path(__file__)),
        "sim_source_sha256": source_digest(Path(__file__).with_name("stage2_sim_server.py")),
        "source_files_sha256": source_hashes()}
    if a.resume:
        if json.loads((a.output / "run.json").read_text()) != fingerprint:
            raise ValueError("Resume configuration differs")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output / "run.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    journal = a.output / "rollouts.jsonl"
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    keys = [(i, d) for i in scenes for d in sorted(by_scene[i])]
    if [(r["initial"], r["commanded_descriptor"]) for r in previous] != keys[:len(previous)]:
        raise ValueError("Resume journal does not match scenes")
    visual, controller, _, _, matrix, seed = load_grounded(a.checkpoint, "cpu")
    sim = Stage2Simulator(a.sim_python, a.output / "simulator.stderr.log", dm["task"])
    try:
        with journal.open("a" if a.resume else "x") as stream, torch.inference_mode():
            for k, (initial, command) in enumerate(keys):
                if k < len(previous):
                    continue
                mapping = by_scene[initial]
                obs = sim.call("reset", initial=initial, target=mapping[command])
                image, state = decode(obs)
                pixels = keypoints(visual(torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)))[0]
                target, plate = select_world(pixels, matrix, command.startswith("farther"))
                guard = None if a.no_guard else ReleaseGuard()
                tracks = {}
                for desc, name in mapping.items():
                    pos = np.asarray(obs["evaluation_positions"][name])
                    tracks[desc] = {"name": name, "initial_distance": np.linalg.norm(
                        pos[:2] - np.asarray(obs["evaluation_plate"])[:2]),
                        "detector": LiftDetector(obs["evaluation_positions"], name),
                        "initial_target": pos, "stable": 0, "done": False,
                        "approached": False, "transported": False, "released_after_transport": False}
                prev_grip, age, first_action = -1., 0, None
                started = time.perf_counter()
                for step in range(1, 181):
                    s = np.concatenate((state, np.asarray([prev_grip, min(age, 12) / 12], dtype=np.float32)))
                    action = controller.action(torch.from_numpy(s).unsqueeze(0),
                        torch.from_numpy(target).unsqueeze(0), torch.from_numpy(plate).unsqueeze(0))[0].numpy()
                    if guard:
                        action = guard.apply(action, state)
                    if first_action is None:
                        first_action = action.tolist()
                    current = 1. if action[6] > 0 else -1.
                    age = age + 1 if current == prev_grip else 1
                    prev_grip = current
                    obs = sim.call("step", actions=[action.tolist()])
                    _, state = decode(obs)
                    q = np.asarray(obs["evaluation_plate"])
                    for desc, track in tracks.items():
                        if track["done"]:
                            continue
                        pos = np.asarray(obs["evaluation_positions"][track["name"]])
                        good = success_at(pos, q)
                        if desc == command and good != obs["outcome"]["success"]:
                            raise ValueError("Scoring predicate differs from simulator")
                        detector = track["detector"]
                        detector.update(obs["evaluation_positions"], state, current, step)
                        track["approached"] |= bool(np.linalg.norm(state[:3] - pos - [0, 0.04, 0.025]) < 0.055)
                        track["transported"] |= bool(track["name"] in detector.lifted and
                            np.linalg.norm(pos[:2] - q[:2]) < track["initial_distance"] - 0.03)
                        track["released_after_transport"] |= bool(track["transported"] and current < 0)
                        track["stable"] = track["stable"] + 1 if good and current < 0 else 0
                        track["done"] = track["stable"] >= 10
                        track["last_step"] = step
                    if all(t["done"] for t in tracks.values()):
                        break
                outcomes = {}
                for desc, t in tracks.items():
                    lift = t["detector"].result(t["done"])
                    outcomes[desc] = {"success": t["done"], "steps": t["last_step"],
                        "first_lift_correct": lift["first_lift_correct"], "target_lifted": lift["target_lifted"],
                        "first_lift_step": lift["first_lift_step"], "failure_type": lift["failure_type"],
                        "approached": t["approached"], "transported": t["transported"],
                        "released_after_transport": t["released_after_transport"],
                        "target_error_m": float(np.linalg.norm(target - t["initial_target"]))}
                record = {"initial": initial, "commanded_descriptor": command, "first_action": first_action,
                    "selected_target": target.tolist(), "predicted_pixels": pixels.tolist(),
                    "outcomes": outcomes, "seconds": time.perf_counter() - started}
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                print("rolled", initial, command, flush=True)
    finally:
        sim.close()
    (a.output / "report.json").write_text(json.dumps({"seed": seed, "run": fingerprint,
        "physical_rollouts": len(keys), "scored_targets_per_rollout": 2}, indent=2) + "\n")


if __name__ == "__main__":
    main()
