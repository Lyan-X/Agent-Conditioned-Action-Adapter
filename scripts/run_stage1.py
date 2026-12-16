"""Run the fixed Stage 1 evaluation matrix with per-job resource records.

Completed jobs can be verified and skipped with --resume. An interrupted job is
never overwritten. Use a new output root to rerun it.
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    result = []
    for task in (0, 1):
        for arm in ("current", "subgoal", "text", "structured", "latent"):
            result.append((f"G14_t{task}_{arm}", task, arm, "normal", True))
    for task in (0, 1):
        result.append((f"G15_t{task}_latent_swap", task, "latent", "swap", True))
    for arm in ("text", "structured"):
        result.append((f"G15_t0_{arm}_swap", 0, arm, "swap", True))
    result.append(("G15_t0_nuisance", 0, "latent", "nuisance", True))
    for task in (0, 1):
        result.append((f"G16_t{task}_last", task, "latent_last", "normal", True))
    result.append(("G16_t0_noguard", 0, "latent", "normal", False))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task0-demos", type=Path, required=True)
    p.add_argument("--task0-contexts", type=Path, required=True)
    p.add_argument("--task1-demos", type=Path, required=True)
    p.add_argument("--task1-contexts", type=Path, required=True)
    p.add_argument("--nuisance-contexts", type=Path, required=True)
    p.add_argument("--checkpoints", nargs="+", required=True, help="arm=checkpoint")
    p.add_argument("--sim-python", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reuse-from", type=Path, help="Reuse verified completed jobs from a preserved earlier run")
    p.add_argument("--video", action="store_true")
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    checkpoints = {k: Path(v) for k, v in (s.split("=", 1) for s in a.checkpoints)}
    required = {"current", "subgoal", "text", "structured", "latent", "latent_last"}
    if set(checkpoints) != required:
        raise ValueError("Provide exactly the six matching checkpoints")
    matrix = jobs()
    if a.only:
        if set(a.only) - {j[0] for j in matrix}:
            raise ValueError("Unknown job label")
        matrix = [j for j in matrix if j[0] in a.only]
    if a.output.exists() and not a.resume:
        raise FileExistsError(a.output)
    if a.reuse_from and a.reuse_from.resolve() == a.output.resolve():
        raise ValueError("Reuse requires a different output root")
    a.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root.parent / "src") + os.pathsep + env.get("PYTHONPATH", "")
    for label, task, arm, variant, guard in matrix:
        out = a.output / label
        report = out / "report.json"
        if report.exists() and a.resume:
            old = json.loads(report.read_text())
            expected = {"arm": arm, "split": "test", "checkpoint_sha256": sha(checkpoints[arm]),
                        "swap_context": variant == "swap", "release_guard": guard,
                        "stable_checks": 10, "replan_steps": 1, "max_steps": 180}
            if any(old.get(k) != v for k, v in expected.items()):
                raise ValueError("Completed job does not match the requested protocol: " + label)
            print("verified", label, flush=True)
            continue
        if a.reuse_from and not out.exists():
            prior = a.reuse_from / label
            prior_report = prior / "report.json"
            prior_resource = a.reuse_from / (label + ".resources.json")
            if prior_report.is_file() and prior_resource.is_file():
                old = json.loads(prior_report.read_text(encoding="utf-8"))
                expected = {"arm": arm, "split": "test", "checkpoint_sha256": sha(checkpoints[arm]),
                    "swap_context": variant == "swap", "release_guard": guard,
                    "stable_checks": 10, "replan_steps": 1, "max_steps": 180}
                if any(old.get(k) != v for k, v in expected.items()) or len(old["episodes"]) != 80:
                    raise ValueError("Prior job does not match protocol " + label)
                if a.video and variant == "normal" and guard and arm in ("text", "latent"):
                    videos = [ep.get("video") for ep in old["episodes"] if ep.get("video")]
                    if len(videos) != 4 or not all((prior / v).is_file() for v in videos):
                        raise ValueError("Prior job lacks required videos " + label)
                shutil.copytree(prior, out)
                shutil.copy2(prior_resource, a.output / (label + ".resources.json"))
                if sha(report) != sha(prior_report):
                    raise RuntimeError("Copied report differs " + label)
                (a.output / (label + ".reused.json")).write_text(json.dumps(
                    {"source_report_sha256": sha(prior_report)}, indent=2) + "\n", encoding="utf-8")
                print("reused", label, flush=True)
                continue
        if out.exists() or (a.output / (label + ".log")).exists():
            raise FileExistsError("Preserving interrupted job " + label + ". Use a new output root.")
        demos = a.task0_demos if task == 0 else a.task1_demos
        contexts = a.task0_contexts if task == 0 else a.task1_contexts
        if variant == "nuisance":
            contexts = a.nuisance_contexts
        command = [sys.executable, str(root / "resource_run.py"), "--gpu", str(a.gpu),
                   "--record", str(a.output / (label + ".private.json")),
                   "--public-report", str(a.output / (label + ".resources.json")), "--",
                   sys.executable, str(root / "evaluate_policy.py"), "--demos", str(demos),
                   "--contexts", str(contexts), "--checkpoint", str(checkpoints[arm]),
                   "--sim-python", a.sim_python, "--output", str(out), "--split", "test",
                   "--execute-steps", "1", "--stable-checks", "10"]
        if guard:
            command.append("--release-guard")
        if variant == "swap":
            command.append("--swap-context")
        if a.video and variant == "normal" and guard and arm in ("text", "latent"):
            command += ["--record-initial", *map(str, (30, 31) if task == 0 else (0, 1)),
                        "--record-family", "tool"]
        print("starting", label, flush=True)
        with (a.output / (label + ".log")).open("x", encoding="utf-8") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not report.exists():
            raise RuntimeError("Missing completed report " + label)
        print("finished", label, flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
