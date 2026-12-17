"""Replicate the Stage 1 latent, text and structured baselines at two new seeds.

Runs use the frozen Stage 1 training recipe. Normalized exports preserve their
source reports and never modify the original simulations or checkpoints.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ARMS = ("latent", "text", "structured")
SEEDS = (7, 19, 31)
TASKS = (0, 1, 2, 8)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def plan(config, audit, sim_python, root, gpu):
    jobs = []
    for seed in (19, 31):
        dest = root / f"stage2_replicated_train_s{seed}_001"
        jobs.append({"name": f"train_s{seed}", "report": str(dest / "report.json"),
            "command": [sys.executable, "scripts/train_waypoint.py", "--demos", config["tasks"]["0"]["demos"],
                "--contexts", config["tasks"]["0"]["contexts"], "--output", str(dest),
                "--arms", *ARMS, "--seed", str(seed), "--epochs", "60", "--batch-size", "64",
                "--stride", "4", "--lr", "0.0003"]})
        for task in TASKS:
            spec = config["tasks"][str(task)]
            excluded = []
            if task in (2, 8):
                item = audit["holdouts"][f"t{task}"]
                if item["task"] != task:
                    raise ValueError("Holdout task mismatch")
                excluded = item["diagnostic_image_overlap"]
            for arm in ARMS:
                out = root / "stage2_replicated_raw_001" / f"t{task}_s{seed}_{arm}"
                command = [sys.executable, "scripts/stage2_evaluate.py", "--demos", spec["demos"],
                    "--contexts", spec["contexts"], "--sim-python", sim_python,
                    "--checkpoint", str(Path(config["grounded_dir"]) / "seed_7.pt"),
                    "--stage1-checkpoint", str(dest / arm / "best.pt"), "--mode", "stage1_" + arm,
                    "--device", "cuda", "--output", str(out)]
                if excluded:
                    command += ["--exclude-scenes", *map(str, excluded)]
                jobs.append({"name": out.name, "report": str(out / "report.json"), "command": command})
    return jobs


def run_jobs(jobs, root, gpu, budget, resume):
    logs = root / "stage2_aux_replicas_001_logs"
    manifest = {"jobs": jobs, "gpu": gpu, "budget_gib": budget, "source_sha256": digest(Path(__file__))}
    if resume:
        if read(logs / "plan.json") != manifest:
            raise ValueError("Replication plan changed")
    else:
        logs.mkdir(parents=True, exist_ok=False)
        write_new(logs / "plan.json", manifest)
    journal = logs / "completed.jsonl"
    completed = {}
    if journal.exists():
        for line in journal.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["name"] in completed:
                raise ValueError("Duplicate journal entry")
            completed[row["name"]] = row["report_sha256"]
    for job in jobs:
        report = Path(job["report"])
        if job["name"] in completed:
            if not report.exists() or digest(report) != completed[job["name"]]:
                raise ValueError("Completed report changed")
            continue
        if report.parent.exists():
            raise ValueError("Unjournaled output needs inspection before retry")
        used = int(subprocess.check_output(["du", "-sB1", "."], text=True).split()[0])
        if used >= budget * 1024 ** 3:
            raise RuntimeError("Project storage budget reached")
        attempt = 1
        while (logs / (job["name"] + f"_{attempt:03}.log")).exists():
            attempt += 1
        tag = job["name"] + f"_{attempt:03}"
        command = [sys.executable, "scripts/resource_run.py", "--gpu", str(gpu),
            "--record", str(logs / (tag + ".private.json")),
            "--public-report", str(logs / (tag + ".resource.json")), "--", *job["command"]]
        print("starting", job["name"], flush=True)
        with (logs / (tag + ".log")).open("x", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not report.exists():
            raise RuntimeError("Missing job report")
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"name": job["name"], "report_sha256": digest(report)}) + "\n")
        print("completed", job["name"], flush=True)


def collect(config, root):
    import torch
    out = root / "stage2_replicated_eval_001"
    if out.exists():
        raise ValueError("Normalized output already exists")
    sources = []
    for seed in SEEDS:
        for task in TASKS:
            for arm in ARMS:
                if seed == 7:
                    src = root / "stage2_matrix_baselines_001" / f"t{task}_stage1_{arm}"
                    checkpoint = Path(config["stage1_sidecars"]) / (arm + ".pt")
                else:
                    src = root / "stage2_replicated_raw_001" / f"t{task}_s{seed}_{arm}"
                    checkpoint = root / f"stage2_replicated_train_s{seed}_001" / arm / "best.pt"
                report = read(src / "report.json")
                ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
                if ck["seed"] != seed or ck["config"]["arm"] != arm:
                    raise ValueError("Checkpoint identity mismatch")
                run = report["run"]
                if (run["mode"] != "stage1_" + arm or run["task"] != task or
                        run["stage1_checkpoint_sha256"] != digest(checkpoint) or not run["guard"]):
                    raise ValueError("Source run mismatch")
                sources.append((seed, task, arm, src, report))
    out.mkdir(parents=True)
    for seed, task, arm, src, report in sources:
        dest = out / f"t{task}_s{seed}_{arm}"
        dest.mkdir()
        original_hash = digest(src / "report.json")
        run = report["run"]
        run["source_mode"] = run["mode"]
        run["mode"] = "replica_" + arm
        run["source_report_sha256"] = original_hash
        run["source_seed_field"] = report["seed"]
        run["seed_source"] = "stage1_checkpoint"
        report["seed"] = seed
        write_new(dest / "report.json", report)
        shutil.copyfile(src / "episodes.jsonl", dest / "episodes.jsonl")
    print("normalized", len(sources), "verified runs", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--budget-gib", type=float, default=20)
    p.add_argument("--phase", choices=("run", "collect"), default="run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    config, audit = read(a.config), read(a.audit)
    jobs = plan(config, audit, a.sim_python, a.root, a.gpu)
    if a.dry_run:
        print(json.dumps(jobs, indent=2))
    elif a.phase == "run":
        run_jobs(jobs, a.root, a.gpu, a.budget_gib, a.resume)
    else:
        collect(config, a.root)


if __name__ == "__main__":
    main()
