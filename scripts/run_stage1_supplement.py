"""Complete the separately tracked Stage 1 comparisons after the fixed matrix.

Jobs run sequentially behind the same idle-GPU gate as the primary matrix.
Completed jobs are checked on resume. Interrupted jobs are never overwritten.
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

from run_stage1 import jobs, sha
from resource_run import snapshot


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--task0-demos", type=Path, required=True)
    parser.add_argument("--task0-contexts", type=Path, required=True)
    parser.add_argument("--task1-demos", type=Path, required=True)
    parser.add_argument("--task1-contexts", type=Path, required=True)
    parser.add_argument("--nuisance-contexts", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sim-python", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-primary", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reuse-from", type=Path, help="Copy verified completed steps from a preserved earlier run")
    a = parser.parse_args()
    checkpoints = {name: Path(path) for name, path in (v.split("=", 1) for v in a.checkpoints)}
    if set(checkpoints) != {"current", "subgoal", "text", "structured", "latent", "latent_last"}:
        raise ValueError("Six original checkpoints are required")
    matrix = jobs()
    expected = [a.primary / label / "report.json" for label, *_ in matrix]
    deadline = time.monotonic() + 6 * 60 * 60
    while not all(p.is_file() for p in expected):
        if not a.wait_primary or time.monotonic() >= deadline:
            raise RuntimeError("The fixed primary matrix is incomplete")
        log = a.primary.with_suffix(".log")
        if log.is_file() and "Traceback (most recent call last)" in log.read_text(encoding="utf-8", errors="replace")[-12000:]:
            raise RuntimeError("The primary matrix logged an error. Inspect it before resuming.")
        time.sleep(30)
    for (label, task, arm, variant, guard), path in zip(matrix, expected):
        report = json.loads(path.read_text(encoding="utf-8"))
        checks = {"arm": arm, "split": "test", "checkpoint_sha256": sha(checkpoints[arm]),
                  "swap_context": variant == "swap", "release_guard": guard,
                  "stable_checks": 10, "replan_steps": 1, "max_steps": 180}
        if any(report.get(k) != v for k, v in checks.items()) or len(report["episodes"]) != 80:
            raise ValueError("Unexpected primary report " + label)
    if a.reuse_from and a.reuse_from.resolve() == a.output.resolve():
        raise ValueError("Reuse requires a different output root")
    if a.output.exists() and not a.resume:
        raise FileExistsError(a.output)
    a.output.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent
    env = os.environ.copy()
    env["PYTHONPATH"] = str(script.parent / "src") + os.pathsep + env.get("PYTHONPATH", "")
    py = sys.executable

    def run(label, command, result):
        command = [str(v) for v in command]
        receipt = a.output / (label + ".receipt.json")
        log = a.output / (label + ".log")
        private = a.output / (label + ".private.json")
        public = a.output / (label + ".resources.json")
        fingerprint = hashlib.sha256(json.dumps(command).encode()).hexdigest()
        if receipt.is_file() and a.resume:
            prior = json.loads(receipt.read_text(encoding="utf-8"))
            if prior["command_sha256"] != fingerprint or not result.is_file() or prior["result_sha256"] != sha(result):
                raise ValueError("Completed step changed " + label)
            print("verified", label, flush=True)
            return
        if a.reuse_from:
            prior_receipt = a.reuse_from / (label + ".receipt.json")
            prior_result = a.reuse_from / result.relative_to(a.output)
            if prior_receipt.is_file() and prior_result.is_file():
                prior = json.loads(prior_receipt.read_text(encoding="utf-8"))
                old_command = [v.replace(str(a.output), str(a.reuse_from)) for v in command]
                old_fingerprint = hashlib.sha256(json.dumps(old_command).encode()).hexdigest()
                if prior["command_sha256"] != old_fingerprint or prior["result_sha256"] != sha(prior_result):
                    raise ValueError("Prior step differs " + label)
                if result.parent == a.output:
                    shutil.copy2(prior_result, result)
                else:
                    shutil.copytree(prior_result.parent, result.parent)
                for suffix, destination in ((".resources.json", public), (".private.json", private)):
                    source = a.reuse_from / (label + suffix)
                    if source.is_file():
                        shutil.copy2(source, destination)
                write_new(receipt, {"command_sha256": fingerprint, "result_sha256": sha(result),
                                    "reused_result_sha256": prior["result_sha256"]})
                print("reused", label, flush=True)
                return
        if any(p.exists() for p in (receipt, log, private, public, result.parent / (result.name + ".partial"))):
            raise FileExistsError("Preserving interrupted step " + label + ". Use a new output root.")
        if result.exists():
            raise FileExistsError(result)
        deadline = time.monotonic() + 6 * 60 * 60
        while True:
            gpu = snapshot(a.gpu)
            if not gpu["compute_apps"] and (gpu["memory_mib"] or 0) <= 256 and (gpu["utilization_pct"] or 0) <= 5:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Idle GPU did not become available for " + label)
            print("waiting for idle GPU", label, flush=True)
            time.sleep(60)
        print("starting", label, flush=True)
        wrapped = [py, script / "resource_run.py", "--gpu", a.gpu, "--record", private,
                   "--public-report", public, "--", *command]
        with log.open("x", encoding="utf-8") as stream:
            subprocess.run([str(v) for v in wrapped], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if not result.is_file():
            raise RuntimeError("Missing result " + label)
        write_new(receipt, {"command_sha256": fingerprint, "result_sha256": sha(result)})
        print("finished", label, flush=True)

    demos = [a.task0_demos, a.task1_demos]
    contexts = [a.task0_contexts, a.task1_contexts]
    specs = [name + "=" + str(path) for name, path in checkpoints.items()]
    for task in (0, 1):
        result = a.output / ("G17_t" + str(task) + "_offline.json")
        run("G17_t" + str(task), [py, script / "evaluate_offline.py", "--demos", demos[task],
            "--contexts", contexts[task], "--checkpoints", *specs, "--output", result], result)

    for (label, task, arm, variant, guard), path in zip(matrix, expected):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("diagnostic_version") == "lift-proxy-v1":
            continue
        out = a.output / ("G18_" + label)
        context = a.nuisance_contexts if variant == "nuisance" else contexts[task]
        command = [py, script / "evaluate_policy.py", "--demos", demos[task], "--contexts", context,
            "--checkpoint", checkpoints[arm], "--sim-python", a.sim_python, "--output", out,
            "--split", "test", "--execute-steps", "1", "--stable-checks", "10"]
        if guard:
            command.append("--release-guard")
        if variant == "swap":
            command.append("--swap-context")
        run("G18_" + label, command, out / "report.json")

    generated = []
    for task in (0, 1):
        out = a.output / ("G" + str(19 + task) + "_generated_contexts")
        run("G" + str(19 + task), [py, script / "capture_subgoals.py", "--model", a.model,
            "--demos", demos[task], "--contexts", contexts[task], "--output", out], out / "manifest.json")
        generated.append(out)
    trained = a.output / "G21_generated_training"
    run("G21", [py, script / "train_waypoint.py", "--demos", demos[0], "--contexts", generated[0],
        "--output", trained, "--arms", "generated", "--epochs", "60", "--batch-size", "64",
        "--stride", "4", "--seed", "7"], trained / "report.json")
    generated_checkpoint = trained / "generated" / "best.pt"
    timing = a.output / "G22_live_interfaces"
    original_five = [name + "=" + str(checkpoints[name]) for name in
                     ("current", "subgoal", "text", "structured", "latent")]
    run("G22", [py, script / "measure_interfaces.py", "--model", a.model, "--demos", demos[0],
        "--contexts", generated[0], "--checkpoints", *original_five,
        "generated=" + str(generated_checkpoint), "--output", timing, "--trials-per-family", "5"],
        timing / "report.json")
    for task in (0, 1):
        out = a.output / ("G23_t" + str(task) + "_generated")
        run("G23_t" + str(task), [py, script / "evaluate_policy.py", "--demos", demos[task],
            "--contexts", generated[task], "--checkpoint", generated_checkpoint, "--sim-python", a.sim_python,
            "--output", out, "--split", "test", "--execute-steps", "1", "--stable-checks", "10",
            "--release-guard"], out / "report.json")
        offline = a.output / ("G24_t" + str(task) + "_offline.json")
        run("G24_t" + str(task), [py, script / "evaluate_offline.py", "--demos", demos[task],
            "--contexts", generated[task], "--checkpoints", "generated=" + str(generated_checkpoint),
            "--output", offline], offline)
    print("Stage 1 supplemental comparisons complete", flush=True)


if __name__ == "__main__":
    main()
