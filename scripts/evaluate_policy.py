"""Evaluate reloaded adapters in a real LIBERO closed loop."""
import argparse
import base64
import hashlib
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from policy_runtime import Policy, context_bank, eligible_records, gripper_history
from waypoint_runtime import ReleaseGuard, WaypointPolicy
from lift_diagnostics import LiftDetector


class Simulator:
    def __init__(self, python, error_log, task):
        self.log = error_log.open("w")
        self.proc = subprocess.Popen([python, str(Path(__file__).with_name("sim_server.py")), "--task", str(task)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)

    def call(self, op, **kwargs):
        self.proc.stdin.write(json.dumps({"op": op, **kwargs}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Simulator stopped. Inspect its stderr log.")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self):
        try:
            self.call("close")
        finally:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
            self.log.close()


def decode(obs):
    return np.frombuffer(base64.b64decode(obs["image"]), dtype=np.uint8).reshape(64, 64, 3).copy(), np.asarray(obs["state"], dtype=np.float32)


def encode_video(path, frames, fps):
    """Encode actual simulator RGB observations without generating new frames."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "64x64", "-r", str(fps), "-i", "pipe:0",
        "-vf", "scale=256:256:flags=neighbor", "-c:v", "libx264", "-pix_fmt",
        "yuv420p", "-movflags", "+faststart", str(path)],
        input=b"".join(frame.tobytes() for frame in frames), check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--swap-context", action="store_true")
    p.add_argument("--execute-steps", type=int, default=8)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--release-guard", action="store_true")
    p.add_argument("--stable-checks", type=int, default=1)
    p.add_argument("--record-initial", type=int, nargs="+", default=[])
    p.add_argument("--record-family", choices=["tool", "history"], default="tool")
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--limit-pairs", type=int)
    p.add_argument("--max-steps", type=int, default=180)
    args = p.parse_args()
    project = Path(__file__).resolve().parents[1]
    source_files = ("scripts/evaluate_policy.py", "scripts/sim_server.py", "scripts/libero_runtime.py",
                    "scripts/waypoint_runtime.py", "scripts/policy_runtime.py", "scripts/lift_diagnostics.py",
                    "src/acaa/adapter/model.py")
    source_hashes = {name: hashlib.sha256((project / name).read_text(encoding="utf-8-sig").encode()).hexdigest()
                     for name in source_files}
    args.output.mkdir(parents=True, exist_ok=False)
    if not 1 <= args.execute_steps <= 8:
        raise ValueError("execute-steps must be between one and eight")
    if args.stable_checks < 1:
        raise ValueError("stable-checks must be positive")
    if args.release_guard and args.execute_steps != 1:
        raise ValueError("Release guard requires single-step replanning")
    if args.trace:
        (args.output / "traces").mkdir()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one checked idle CUDA device")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    policy_type = WaypointPolicy if ckpt.get("kind") == "waypoint" else Policy
    model = policy_type(**ckpt["config"]).cuda().eval()
    model.load_state_dict(ckpt["model"], strict=True)
    rows = eligible_records(json.loads((args.contexts / "manifest.json").read_text()))
    rows = sorted([r for r in rows if r["split"] == args.split], key=lambda r: (r["initial"], r["family"], r["key"]))
    if args.limit_pairs is not None:
        selected = sorted({r["initial"] for r in rows})[:args.limit_pairs]
        rows = [r for r in rows if r["initial"] in selected]
    bank, mask = context_bank(rows, model.arm, args.contexts, ckpt["vocab"])
    context_indices = list(range(len(rows)))
    if args.swap_context:
        for i, row in enumerate(rows):
            context_indices[i] = next(j for j, other in enumerate(rows)
                if other["initial"] == row["initial"] and other["family"] == row["family"]
                and other["structured_descriptor"] != row["structured_descriptor"])
    if bank is not None:
        bank = bank.cuda()
    if mask is not None:
        mask = mask.cuda()
    demo_manifest = json.loads((args.demos / "manifest.json").read_text())
    demos = demo_manifest["records"]
    targets = {(r["initial"], r["descriptor"]): r["target"] for r in demos}
    sim = Simulator(args.sim_python, args.output / "simulator.stderr.log", demo_manifest["task"])
    results = []
    try:
        for i, row in enumerate(rows):
            obs = sim.call("reset", initial=row["initial"])
            image, state = decode(obs)
            target_name = targets[(row["initial"], row["structured_descriptor"])]
            detector = LiftDetector(obs["evaluation_positions"], target_name)
            previous, age, steps, stable = -1.0, 0, 0, 0
            latencies = []
            trace = []
            guard = ReleaseGuard() if args.release_guard else None
            record_video = row["initial"] in args.record_initial and row["family"] == args.record_family
            frames = [image.copy()] if record_video else []
            with np.load(args.demos / "demos" / row["demo"]) as demonstration:
                if not np.array_equal(image, demonstration["images"][0]) or not np.allclose(state, demonstration["states"][0], atol=1e-6):
                    raise RuntimeError("Evaluation initial observation differs from demonstration")
            outcome = None
            first_action = None
            started = time.perf_counter()
            while steps < args.max_steps:
                augmented = np.concatenate([state, np.asarray([previous, min(age, 12) / 12.0], dtype=np.float32)])
                t = time.perf_counter()
                x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0).cuda()
                s = torch.from_numpy(augmented).unsqueeze(0).cuda()
                j = context_indices[i]
                ctx = bank[j:j + 1] if bank is not None else None
                m = mask[j:j + 1] if mask is not None else None
                torch.cuda.synchronize()
                with torch.inference_mode():
                    action = model(x, s, ctx, m)[0].clamp(-1, 1).cpu().numpy()
                torch.cuda.synchronize()
                latencies.append(time.perf_counter() - t)
                action = action[:min(args.execute_steps, args.max_steps - steps)]
                if guard is not None:
                    action[0] = guard.apply(action[0], state)
                if first_action is None:
                    first_action = action[0].tolist()
                if args.trace:
                    trace.append({"step": steps, "state": state.tolist(), "action": action.tolist()})
                for a in action:
                    current = 1.0 if a[6] > 0 else -1.0
                    age = age + 1 if current == previous else 1
                    previous = current
                obs = sim.call("step", actions=action.tolist())
                image, state = decode(obs)
                steps += len(action)
                detector.update(obs["evaluation_positions"], state, previous, steps)
                if record_video and steps % 2 == 0:
                    frames.append(image.copy())
                outcome = sim.call("evaluate", target=targets[(row["initial"], row["structured_descriptor"])])
                stable = stable + 1 if outcome["success"] and previous < 0 else 0
                outcome["success"] = bool(stable >= args.stable_checks)
                if outcome["success"]:
                    break
            if args.trace:
                (args.output / "traces" / (row["key"] + ".json")).write_text(json.dumps(trace, indent=2) + "\n")
            other = next(r for r in demos if r["initial"] == row["initial"] and r["descriptor"] != row["structured_descriptor"])
            wrong = sim.call("evaluate", target=other["target"])
            video = None
            if record_video:
                video = "videos/" + row["key"] + ".mp4"
                encode_video(args.output / video, frames, 10)
            results.append({"video": video, "lift_diagnostics": detector.result(outcome["success"]),
                "wrong_target": bool(wrong["success"] and not outcome["success"]), "initial": row["initial"], "family": row["family"], "key": row["key"],
                "steps": steps, "outcome": outcome, "first_action": first_action, "wall_seconds": time.perf_counter() - started,
                "policy_latency_seconds": latencies})
            (args.output / "partial.json").write_text(json.dumps(results, indent=2) + "\n")
            print(model.arm, row["key"], outcome, flush=True)
    finally:
        sim.close()
    report = {"arm": model.arm, "split": args.split, "swap_context": args.swap_context, "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "max_steps": args.max_steps, "replan_steps": args.execute_steps, "release_guard": args.release_guard, "stable_checks": args.stable_checks, "diagnostic_version": "lift-proxy-v1",
              "source_sha256_normalized_utf8": source_hashes, "episodes": results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
