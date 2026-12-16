"""Evaluate grounded policies and layered oracles in a real LIBERO loop."""
import argparse
import hashlib
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from evaluate_policy import Simulator, decode, encode_video
from lift_diagnostics import LiftDetector
from policy_runtime import context_bank, eligible_records
from stage2_grounded import (ContextReadout, GroundedController, VisualKeypoints, keypoints,
                             pool_context, project_pixels, select_world, unproject_pixels)
from waypoint_runtime import ReleaseGuard, WaypointPolicy
from stage2_trace import FailureTrace, first_action_and_goal


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_digest(path):
    data = path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n") + b"\n"
    return hashlib.sha256(data).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ("scripts/stage2_evaluate.py", "scripts/stage2_trace.py", "scripts/stage2_sim_server.py",
             "scripts/stage2_grounded.py", "scripts/stage2_spatial.py", "scripts/policy_runtime.py",
             "scripts/waypoint_runtime.py", "scripts/libero_runtime.py", "scripts/lift_diagnostics.py",
             "src/acaa/adapter/model.py")
    return {name: source_digest(root / name) for name in names}


class Stage2Simulator(Simulator):
    def __init__(self, python, log, task):
        self.log = log.open("w")
        self.proc = subprocess.Popen([python, str(Path(__file__).with_name("stage2_sim_server.py")), "--task", str(task)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)


class OracleWaypoint:
    """The Stage 1 scripted expert phase schedule with true initial poses."""
    def __init__(self, target, plate):
        self.target, self.plate = np.asarray(target), np.asarray(plate)
        self.phase, self.age = "approach", 0

    def action(self, state):
        eef = state[:3]
        offset = np.array([0, 0.04, 0])
        if self.phase == "approach":
            goal, grip = self.target + offset + [0, 0, 0.12], -1
            if np.linalg.norm(eef - goal) < 0.012:
                self.phase, self.age = "descend", 0
        elif self.phase == "descend":
            goal, grip = self.target + offset + [0, 0, 0.025], -1
            if np.linalg.norm(eef - goal) < 0.015 or self.age >= 40:
                self.phase, self.age = "grasp", 0
        elif self.phase == "grasp":
            goal, grip = self.target + offset + [0, 0, 0.025], 1
            if self.age >= 12:
                self.phase, self.age = "lift", 0
        elif self.phase == "lift":
            goal, grip = self.target + offset + [0, 0, 0.16], 1
            if np.linalg.norm(eef - goal) < 0.015:
                self.phase, self.age = "transfer", 0
        elif self.phase == "transfer":
            goal, grip = self.plate + offset + [0, 0, 0.16], 1
            if np.linalg.norm(eef - goal) < 0.015:
                self.phase, self.age = "place", 0
        elif self.phase == "place":
            goal, grip = self.plate + offset + [0, 0, 0.045], 1
            if np.linalg.norm(eef - goal) < 0.01 or self.age >= 40:
                self.phase, self.age = "release", 0
        else:
            goal, grip = self.plate + offset + [0, 0, 0.045], -1
        self.age += 1
        return np.asarray([*np.clip((goal - eef) / 0.05, -1, 1), 0, 0, 0, grip], dtype=np.float32)


def load_grounded(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    visual, controller = VisualKeypoints().to(device), GroundedController().to(device)
    plain, robust = ContextReadout().to(device), ContextReadout().to(device)
    for model, key in ((visual, "visual"), (controller, "controller"), (plain, "plain"), (robust, "robust")):
        model.load_state_dict(ckpt[key], strict=True)
        model.eval()
    return visual, controller, plain, robust, ckpt["matrix"].numpy(), ckpt["seed"]


def summarize(episodes):
    groups = defaultdict(list)
    for e in episodes:
        groups[e["family"]].append(e)
    output = {}
    for family, rows in groups.items():
        pairs = defaultdict(list)
        for r in rows:
            pairs[r["initial"]].append(r["success"])
        output[family] = {"episodes": len(rows), "successes": sum(r["success"] for r in rows),
            "complete_pairs": sum(len(v) == 2 for v in pairs.values()),
            "paired_successes": sum(len(v) == 2 and all(v) for v in pairs.values()),
            "correct_first_lifts": sum(r["first_lift_correct"] is True for r in rows),
            "wrong_first_lifts": sum(r["first_lift_correct"] is False for r in rows),
            "no_first_lift": sum(r["first_lift_correct"] is None for r in rows),
            "approached": sum(r["approached"] for r in rows), "transported": sum(r["transported"] for r in rows),
            "released_after_transport": sum(r["released_after_transport"] for r in rows)}
    return output


def main():
    p = argparse.ArgumentParser()
    for key in ("demos", "contexts", "checkpoint", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage1-checkpoint", type=Path)
    p.add_argument("--text-features", type=Path)
    p.add_argument("--text-readout", type=Path)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--mode", choices=("latent_plain", "latent_invariant", "oracle_identity", "oracle_pixel",
        "oracle_position", "oracle_waypoint", "pretrained_text", "stage1_latent", "stage1_text", "stage1_structured", "stage1_subgoal", "stage1_generated", "current_only"), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--split", choices=("validation", "test"), default="test")
    p.add_argument("--max-pairs", type=int)
    p.add_argument("--exclude-scenes", type=int, nargs="*", default=[])
    p.add_argument("--no-guard", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--video-initial", type=int)
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    if a.trace and not a.mode.startswith("stage1_"):
        raise ValueError("Detailed traces require a Stage 1 policy")
    torch.set_num_threads(1)
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Select one checked idle GPU")
    dm = json.loads((a.demos / "manifest.json").read_text())
    cm = json.loads((a.contexts / "manifest.json").read_text())
    rows = sorted([r for r in eligible_records(cm) if r["split"] == a.split],
                  key=lambda r: (r["initial"], r["family"], r["structured_descriptor"]))
    rows = [r for r in rows if r["initial"] not in a.exclude_scenes]
    if a.max_pairs:
        chosen = set(sorted({r["initial"] for r in rows})[:a.max_pairs])
        rows = [r for r in rows if r["initial"] in chosen]
    shared = a.mode.startswith("oracle_") or a.mode in ("stage1_structured", "stage1_subgoal", "current_only")
    if shared:
        unique = {}
        for r in rows:
            unique.setdefault((r["initial"], r["structured_descriptor"]), r)
        rows = list(unique.values())
    if not rows:
        raise ValueError("No evaluation rows")
    targets = {(r["initial"], r["descriptor"]): r["target"] for r in dm["records"]}
    fingerprint = {"mode": a.mode, "split": a.split, "task": dm["task"], "guard": not a.no_guard,
        "max_pairs": a.max_pairs, "exclude_scenes": sorted(a.exclude_scenes), "trace": a.trace, "checkpoint_sha256": digest(a.checkpoint),
        "context_sha256": digest(a.contexts / "manifest.json"), "demo_sha256": digest(a.demos / "manifest.json"),
        "stage1_checkpoint_sha256": digest(a.stage1_checkpoint) if a.stage1_checkpoint else None,
        "text_features_sha256": digest(a.text_features) if a.text_features else None,
        "text_readout_sha256": digest(a.text_readout) if a.text_readout else None,
        "source_sha256": source_digest(Path(__file__)), "source_files_sha256": source_hashes(),
        "max_steps": 180, "stable_checks": 10}
    if a.resume:
        if json.loads((a.output / "run.json").read_text()) != fingerprint:
            raise ValueError("Resume configuration differs")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output / "run.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
    journal = a.output / "episodes.jsonl"
    previous = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    keys = [(r["initial"], "shared" if shared else r["family"], r["structured_descriptor"]) for r in rows]
    if [(r["initial"], r["family"], r["descriptor"]) for r in previous] != keys[:len(previous)]:
        raise ValueError("Resume journal does not match the requested rows")
    trace_path = a.output / "traces.jsonl"
    if a.resume and a.trace and len(trace_path.read_text().splitlines()) != len(previous):
        raise ValueError("Trace journal does not match completed episodes")
    visual, controller, plain, robust, matrix, seed = load_grounded(a.checkpoint, a.device)
    stage1, bank, mask = None, None, None
    if a.mode.startswith("stage1_") or a.mode == "current_only":
        if not a.stage1_checkpoint:
            raise ValueError("A Stage 1 checkpoint is required")
        ck = torch.load(a.stage1_checkpoint, map_location="cpu", weights_only=True)
        stage1 = WaypointPolicy(**ck["config"]).to(a.device).eval()
        stage1.load_state_dict(ck["model"], strict=True)
        bank, mask = context_bank(rows, stage1.arm, a.contexts, ck["vocab"])
        bank = bank.to(a.device) if bank is not None else None
        mask = mask.to(a.device) if mask is not None else None
    with torch.inference_mode():
        if a.mode in ("latent_plain", "latent_invariant"):
            readout = plain if a.mode == "latent_plain" else robust
            logits = readout(torch.stack([pool_context(a.contexts, r) for r in rows]).to(a.device)).cpu().numpy()
        elif a.mode == "pretrained_text":
            if not a.text_features or not a.text_readout:
                raise ValueError("Text features and a matching readout are required")
            saved = torch.load(a.text_readout, map_location="cpu", weights_only=True)
            if saved["seed"] != seed:
                raise ValueError("Text readout and grounded checkpoint seeds must match")
            features = torch.load(a.text_features, map_location="cpu", weights_only=True)
            readout = ContextReadout(saved["model"]["mean"].numel()).to(a.device)
            readout.load_state_dict(saved["model"])
            logits = readout(torch.stack([features[r["key"]] for r in rows]).to(a.device)).cpu().numpy()
        else:
            logits = np.zeros(len(rows))
    sim = Stage2Simulator(a.sim_python, a.output / "simulator.stderr.log", dm["task"])
    results = list(previous)
    trace_stream = trace_path.open("a" if a.resume else "x", encoding="utf-8") if a.trace else None
    try:
        with journal.open("a" if a.resume else "x", encoding="utf-8") as stream, torch.inference_mode():
            for i, row in enumerate(rows):
                if i < len(previous):
                    continue
                descriptor = row["structured_descriptor"]
                target_name = targets[(row["initial"], descriptor)]
                obs = sim.call("reset", initial=row["initial"], target=target_name)
                image, state = decode(obs)
                true_target = np.asarray(obs["evaluation_positions"][target_name])
                true_plate = np.asarray(obs["evaluation_plate"])
                trace = None
                if a.trace:
                    with np.load(a.demos / "demos" / row["demo"], allow_pickle=False) as demo:
                        expert_action = demo["actions"][0].copy()
                    trace = FailureTrace(row["initial"], descriptor, row["family"], target_name, obs, expert_action)
                far = bool(logits[i] >= 0) if a.mode in ("latent_plain", "latent_invariant", "pretrained_text") else descriptor.startswith("farther")
                predicted_pixels, selected_target, selected_plate = None, None, None
                if a.mode in ("latent_plain", "latent_invariant", "pretrained_text", "oracle_identity"):
                    x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(a.device)
                    predicted_pixels = keypoints(visual(x))[0]
                    selected_target, selected_plate = select_world(predicted_pixels, matrix, far)
                elif a.mode == "oracle_pixel":
                    pixels = project_pixels(np.stack((true_target, true_plate)), np.asarray(obs["evaluation_camera"]))
                    selected_target = unproject_pixels(pixels[:1], matrix, 0.8984)[0].astype(np.float32)
                    selected_plate = unproject_pixels(pixels[1:], matrix, 0.9025)[0].astype(np.float32)
                elif a.mode == "oracle_position":
                    selected_target, selected_plate = true_target.astype(np.float32), true_plate.astype(np.float32)
                oracle = OracleWaypoint(true_target, true_plate) if a.mode == "oracle_waypoint" else None
                guard = None if a.no_guard else ReleaseGuard()
                detector = LiftDetector(obs["evaluation_positions"], target_name)
                prev_grip, age, stable = -1., 0, 0
                approached = transported = released = False
                initial_distance = np.linalg.norm(true_target[:2] - true_plate[:2])
                first_action = None
                record = a.video_initial == row["initial"] and (shared or row["family"] == "tool")
                frames = [image.copy()] if record else []
                started = time.perf_counter()
                for step in range(1, 181):
                    state11 = np.concatenate((state, np.asarray([prev_grip, min(age, 12) / 12], dtype=np.float32)))
                    if oracle:
                        action = oracle.action(state)
                    elif stage1 is not None:
                        x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).to(a.device)
                        s = torch.from_numpy(state11).unsqueeze(0).to(a.device)
                        ctx = bank[i:i + 1] if bank is not None else None
                        m = mask[i:i + 1] if mask is not None else None
                        if trace:
                            action, goal = first_action_and_goal(stage1, x, s, ctx, m)
                        else:
                            action = stage1(x, s, ctx, m)[0, 0].clamp(-1, 1).cpu().numpy()
                    else:
                        s = torch.from_numpy(state11).unsqueeze(0).to(a.device)
                        t = torch.as_tensor(selected_target, dtype=torch.float32, device=a.device).unsqueeze(0)
                        q = torch.as_tensor(selected_plate, dtype=torch.float32, device=a.device).unsqueeze(0)
                        action = controller.action(s, t, q)[0].cpu().numpy()
                    raw_action = action.copy() if trace else None
                    before = state.copy() if trace else None
                    if guard:
                        action = guard.apply(action, state)
                    if first_action is None:
                        first_action = action.tolist()
                    current = 1. if action[6] > 0 else -1.
                    age = age + 1 if current == prev_grip else 1
                    prev_grip = current
                    obs = sim.call("step", actions=[action.tolist()])
                    image, state = decode(obs)
                    detector.update(obs["evaluation_positions"], state, current, step)
                    if trace:
                        trace.update(step, before, raw_action, action, goal, obs, state, detector)
                    pos = np.asarray(obs["evaluation_positions"][target_name])
                    plate = np.asarray(obs["evaluation_plate"])
                    approached |= bool(np.linalg.norm(state[:3] - pos - [0, 0.04, 0.025]) < 0.055)
                    transported |= bool(target_name in detector.lifted and np.linalg.norm(pos[:2] - plate[:2]) < initial_distance - 0.03)
                    released |= bool(transported and current < 0)
                    stable = stable + 1 if obs["outcome"]["success"] and current < 0 else 0
                    if record and step % 2 == 0:
                        frames.append(image.copy())
                    if stable >= 10:
                        break
                success = stable >= 10
                lift = detector.result(success)
                episode = {"initial": row["initial"], "family": "shared" if shared else row["family"],
                    "descriptor": descriptor, "success": success, "steps": step,
                    "first_lift_correct": lift["first_lift_correct"], "target_lifted": lift["target_lifted"],
                    "first_lift_step": lift["first_lift_step"], "failure_type": lift["failure_type"],
                    "approached": approached, "transported": transported, "released_after_transport": released,
                    "first_action": first_action, "predicted_far": far if a.mode.startswith("latent_") or a.mode == "pretrained_text" else None,
                    "selected_target": selected_target.tolist() if selected_target is not None else None,
                    "target_error_m": float(np.linalg.norm(selected_target - true_target)) if selected_target is not None else None,
                    "predicted_pixels": predicted_pixels.tolist() if predicted_pixels is not None else None,
                    "seconds": time.perf_counter() - started}
                if record:
                    encode_video(a.output / "videos" / (row["key"] + ".mp4"), frames, 10)
                stream.write(json.dumps(episode) + "\n")
                stream.flush()
                if trace:
                    trace_stream.write(json.dumps(trace.finish(success, lift, approached, transported, released)) + "\n")
                    trace_stream.flush()
                results.append(episode)
                print(a.mode, row["key"], "success", success, flush=True)
    finally:
        sim.close()
        if trace_stream:
            trace_stream.close()
    report = {"seed": seed, "run": fingerprint, "summary": summarize(results), "episodes": len(results)}
    with (a.output / "report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
