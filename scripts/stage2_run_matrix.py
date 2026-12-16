"""Run preregistered Stage 2 experiments with per-job resource checks."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs(config, phase, tasks, audit, sim_python, root):
    plans = []
    for task in tasks:
        spec = config["tasks"][str(task)]
        excluded = []
        if task in (2, 8):
            if not audit:
                raise ValueError("Holdout audit is required")
            item = audit["holdouts"]["t" + str(task)]
            if item["task"] != task:
                raise ValueError("Holdout task mismatch")
            excluded = item["diagnostic_image_overlap"]
        base = ["--demos", spec["demos"], "--contexts", spec["contexts"],
                "--sim-python", sim_python, "--checkpoint", str(Path(config["grounded_dir"]) / "seed_7.pt")]
        if excluded:
            base += ["--exclude-scenes", *map(str, excluded)]
        def add(name, script, args):
            destination = root / ("t" + str(task) + "_" + name)
            plans.append({"name": destination.name, "destination": str(destination),
                          "command": [sys.executable, "scripts/" + script, *args, "--output", str(destination)]})
        if phase == "oracle":
            for mode in ("oracle_identity", "oracle_pixel", "oracle_position", "oracle_waypoint"):
                add(mode, "stage2_evaluate.py", [*base, "--mode", mode, "--device", "cpu"])
        elif phase in ("grounded", "noguard"):
            seeds = (7, 19, 31) if phase == "grounded" else (7,)
            for seed in seeds:
                args = ["--demos", spec["demos"], "--checkpoint", str(Path(config["grounded_dir"]) / f"seed_{seed}.pt"),
                        "--sim-python", sim_python]
                if excluded:
                    args += ["--exclude-scenes", *map(str, excluded)]
                if phase == "noguard":
                    args += ["--no-guard"]
                add("grounded_s" + str(seed), "stage2_grounded_rollouts.py", args)
            if phase == "noguard":
                for mode in ("stage1_latent", "oracle_position", "oracle_waypoint"):
                    args = [*base, "--mode", mode, "--device", "cuda" if mode.startswith("stage1") else "cpu", "--no-guard"]
                    if mode.startswith("stage1"):
                        args += ["--stage1-checkpoint", str(Path(config["stage1_sidecars"]) / "latent.pt")]
                    if task == 1 and mode == "stage1_latent":
                        args += ["--trace"]
                    add(mode, "stage2_evaluate.py", args)
        elif phase == "baselines":
            arms = (("stage1_latent", "latent"), ("stage1_latent_last", "latent_last"),
                    ("stage1_text", "text"), ("stage1_structured", "structured"),
                    ("current_only", "current"), ("stage1_subgoal", "subgoal"),
                    ("stage1_generated", "generated"))
            for name, arm in arms:
                mode = "stage1_latent" if name == "stage1_latent_last" else name
                args = [*base, "--mode", mode, "--device", "cuda",
                        "--stage1-checkpoint", str(Path(config["stage1_sidecars"]) / (arm + ".pt"))]
                if task == 1 and name == "stage1_latent":
                    args += ["--trace"]
                if arm == "generated":
                    args[args.index("--contexts") + 1] = spec["generated"]
                add(name, "stage2_evaluate.py", args)
        else:
            raise ValueError(phase)
    return plans


def disk_used():
    return int(subprocess.check_output(["du", "-sB1", "."], text=True).split()[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--phase", choices=("oracle", "grounded", "noguard", "baselines"), required=True)
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--budget-gib", type=float, default=20)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    audit = json.loads(a.audit.read_text()) if a.audit else None
    plan = jobs(config, a.phase, a.tasks, audit, a.sim_python, a.output)
    manifest = {"phase": a.phase, "tasks": a.tasks, "gpu": a.gpu, "budget_gib": a.budget_gib,
                "source_sha256": digest(Path(__file__)), "jobs": plan}
    if a.dry_run:
        print(json.dumps(manifest, indent=2))
        return
    if a.resume:
        if json.loads((a.output / "plan.json").read_text()) != manifest:
            raise ValueError("Resume plan differs")
    else:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (a.output / "logs").mkdir(exist_ok=True)
    completed = {}
    journal = a.output / "completed.jsonl"
    if journal.exists():
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            completed[row["name"]] = row["report_sha256"]
    for job in plan:
        dest = Path(job["destination"])
        report = dest / "report.json"
        if job["name"] in completed:
            if not report.exists() or digest(report) != completed[job["name"]]:
                raise ValueError("Completed report changed")
            continue
        if report.exists():
            raise ValueError("Unjournaled completed report needs inspection")
        if disk_used() >= a.budget_gib * 1024 ** 3:
            raise RuntimeError("Project storage budget reached")
        subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                        "--format=csv,noheader"], check=True)
        attempt = 1
        while (a.output / "logs" / (job["name"] + f"_{attempt:03}.log")).exists():
            attempt += 1
        tag = job["name"] + f"_{attempt:03}"
        command = list(job["command"])
        if dest.exists():
            command.append("--resume")
        wrapped = [sys.executable, "scripts/resource_run.py", "--gpu", str(a.gpu),
            "--record", str(a.output / "logs" / (tag + ".private.json")),
            "--public-report", str(a.output / "logs" / (tag + ".resource.json")), "--", *command]
        print("starting", job["name"], "attempt", attempt, flush=True)
        with (a.output / "logs" / (tag + ".log")).open("x") as log:
            subprocess.run(wrapped, stdout=log, stderr=subprocess.STDOUT, check=True)
        if not report.exists():
            raise RuntimeError("Job did not create a report")
        with journal.open("a") as stream:
            stream.write(json.dumps({"name": job["name"], "report_sha256": digest(report)}) + "\n")
        print("completed", job["name"], flush=True)


if __name__ == "__main__":
    main()
