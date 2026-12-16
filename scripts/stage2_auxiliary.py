"""Run the Stage 2 text, generated-context, spatial and video controls.

Each job checks the project budget and uses the same idle-GPU resource wrapper
as the main matrix. Completed jobs are fingerprinted. Partial outputs are
preserved and require inspection before a retry.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(a, config):
    jobs = []
    py, sim = sys.executable, a.sim_python
    root = Path("outputs")
    tasks = config["tasks"]
    def add(name, command, destination, marker):
        jobs.append((name, list(map(str, command)), Path(destination), Path(destination) / marker))
    if a.phase == "generated":
        for task in (0, 1, 2, 8):
            spec = tasks[str(task)]
            dest = Path(spec["generated"])
            add(f"generate_t{task}", [py, "scripts/capture_subgoals.py", "--model", a.model,
                "--demos", spec["demos"], "--contexts", spec["contexts"], "--output", dest],
                dest, "manifest.json")
    elif a.phase == "text":
        features = root / "stage2_text_features_001"
        sources = [f"t{t}={tasks[str(t)]['contexts']}" for t in (0, 1, 2, 8)]
        add("text_features", [py, "scripts/stage2_text_features.py", "--model", a.model,
            "--source", *sources, "--output", features], features, "report.json")
        readouts = root / "stage2_text_readouts_001"
        add("text_train", [py, "scripts/train_stage2_text.py", "--contexts", tasks["0"]["contexts"],
            "--features", features / "t0.pt", "--output", readouts], readouts, "report.json")
        for task in (0, 1, 2, 8):
            for seed in (7, 19, 31):
                dest = root / f"stage2_materialized_text_t{task}_s{seed}_001"
                add(f"text_t{task}_s{seed}", [py, "scripts/stage2_materialize.py",
                    "--rollouts", root / f"stage2_matrix_grounded_001/t{task}_grounded_s{seed}",
                    "--checkpoint", Path(config["grounded_dir"]) / f"seed_{seed}.pt",
                    "--contexts", "clean=" + tasks[str(task)]["contexts"],
                    "--text-features", features / f"t{task}.pt",
                    "--text-readout", readouts / f"seed_{seed}.pt", "--modes", "pretrained_text",
                    "--output", dest], dest, "clean_pretrained_text/report.json")
    elif a.phase in ("relative_diagnostic", "relative_holdout"):
        tasks_to_run = (0, 1) if a.phase == "relative_diagnostic" else (2, 8)
        audit = read(a.audit) if a.phase == "relative_holdout" and a.audit else None
        if a.phase == "relative_holdout" and not audit:
            raise ValueError("The preregistered holdout audit is required")
        for task in tasks_to_run:
            spec = tasks[str(task)]
            excluded = audit["holdouts"][f"t{task}"]["diagnostic_image_overlap"] if audit else []
            exclusion = ["--exclude-scenes", *map(str, excluded)] if excluded else []
            contexts = ["clean=" + spec["contexts"]]
            if task in (0, 1):
                contexts += [v + "=" + str(root / f"stage2_context_test_t{task}_001" / v)
                             for v in ("metadata", "format", "paraphrase", "history", "position",
                                       "distractor_tool", "distractor_object")]
            for seed in (7, 19, 31):
                checkpoint = root / f"stage2_relative_train_002/seed_{seed}.pt"
                physical = root / f"stage2_relative_rollouts_t{task}_s{seed}_001"
                add(f"relative_rollouts_t{task}_s{seed}", [py, "scripts/stage2_relative_control.py", "rollouts",
                    "--demos", spec["demos"], "--checkpoint", checkpoint, "--sim-python", sim,
                    *exclusion, "--output", physical], physical, "report.json")
                dest = root / f"stage2_relative_materialized_t{task}_s{seed}_001"
                add(f"relative_context_t{task}_s{seed}", [py, "scripts/stage2_relative_control.py", "materialize",
                    "--rollouts", physical, "--checkpoint", checkpoint, "--contexts", *contexts,
                    "--output", dest], dest, "clean_relative_anchored/report.json")
                oracle = root / f"stage2_relative_oracle_t{task}_s{seed}_001"
                add(f"relative_oracle_t{task}_s{seed}", [py, "scripts/stage2_relative_control.py", "evaluate",
                    "--mode", "oracle", "--demos", spec["demos"], "--contexts", spec["contexts"],
                    "--checkpoint", checkpoint, "--sim-python", sim, *exclusion, "--output", oracle],
                    oracle, "report.json")
                if task in (2, 8) or seed != 7:
                    original = root / f"stage2_original_oracle_t{task}_s{seed}_001"
                    add(f"original_oracle_t{task}_s{seed}", [py, "scripts/stage2_evaluate.py",
                        "--mode", "oracle_position", "--device", "cpu", "--demos", spec["demos"],
                        "--contexts", spec["contexts"], "--checkpoint", Path(config["grounded_dir"]) / f"seed_{seed}.pt",
                        "--sim-python", sim, *exclusion, "--output", original], original, "report.json")
    elif a.phase == "noguard":
        for task in (0, 1):
            for seed in (19, 31):
                physical = root / f"stage2_noguard_extra_t{task}_s{seed}_001"
                checkpoint = Path(config["grounded_dir"]) / f"seed_{seed}.pt"
                add(f"noguard_physical_t{task}_s{seed}", [py, "scripts/stage2_grounded_rollouts.py",
                    "--demos", tasks[str(task)]["demos"], "--checkpoint", checkpoint,
                    "--sim-python", sim, "--no-guard", "--output", physical], physical, "report.json")
                dest = root / f"stage2_noguard_extra_materialized_t{task}_s{seed}_001"
                add(f"noguard_context_t{task}_s{seed}", [py, "scripts/stage2_materialize.py",
                    "--rollouts", physical, "--checkpoint", checkpoint,
                    "--contexts", "clean=" + tasks[str(task)]["contexts"], "--output", dest],
                    dest, "clean_latent_invariant/report.json")
                anchored = root / f"stage2_noguard_anchor_t{task}_s{seed}_001"
                add(f"noguard_anchor_t{task}_s{seed}", [py, "scripts/stage2_anchored.py", "evaluate",
                    "--rollouts", physical, "--checkpoint", checkpoint,
                    "--readout", root / f"stage2_anchored_train_001/seed_{seed}.pt",
                    "--contexts", "clean=" + tasks[str(task)]["contexts"], "--output", anchored],
                    anchored, "clean_anchored_tool/report.json")
    elif a.phase == "anchored":
        for task in (0, 1, 2, 8):
            for seed in (7, 19, 31):
                dest = root / f"stage2_materialized_anchor_t{task}_s{seed}_001"
                contexts = ["clean=" + tasks[str(task)]["contexts"]]
                if task in (0, 1):
                    contexts += [v + "=" + str(root / f"stage2_context_test_t{task}_001" / v)
                                 for v in ("metadata", "format", "paraphrase", "history", "position",
                                           "distractor_tool", "distractor_object")]
                add(f"anchor_t{task}_s{seed}", [py, "scripts/stage2_anchored.py", "evaluate",
                    "--rollouts", root / f"stage2_matrix_grounded_001/t{task}_grounded_s{seed}",
                    "--checkpoint", Path(config["grounded_dir"]) / f"seed_{seed}.pt",
                    "--readout", root / f"stage2_anchored_train_001/seed_{seed}.pt",
                    "--contexts", *contexts, "--output", dest], dest, "clean_anchored_tool/report.json")
    elif a.phase == "spatial":
        identity = root / "stage2_spatial_identity_v5_001"
        add("identity_layout", [sim, "scripts/stage2_spatial_v5.py", "--task", "0", "--first", "30",
            "--last", "50", "--variants", "identity_swap", "--validate-expert", "--output", identity],
            identity, "identity_swap/manifest.json")
        layouts = {"identity_swap": identity, "translate": root / "stage2_spatial_v5_001",
                   "bowl_shift": root / "stage2_spatial_v4_001"}
        for variant, layout in layouts.items():
            dest = root / f"stage2_layout_{variant}_001"
            add(f"layout_{variant}", [sim, "scripts/stage2_layout_images_v5.py", "--layouts", layout,
                "--variant", variant, "--output", dest], dest, "manifest.json")
            ctx = root / f"stage2_layout_context_{variant}_001"
            add(f"context_{variant}", [py, "scripts/capture_context.py", "--model", a.model,
                "--demos", dest, "--first", "30", "--last", "50", "--output", ctx], ctx, "manifest.json")
            result = root / f"stage2_spatial_policy_{variant}_001.json"
            add(f"policy_{variant}", [py, "scripts/stage2_spatial_policy.py", "--layout", layout / variant,
                "--contexts", ctx, "--grounded", Path(config["grounded_dir"]) / "seed_7.pt",
                "--stage1-checkpoints", *[Path(config["stage1_sidecars"]) / (n + ".pt")
                    for n in ("latent", "text", "structured")], "--context-source", "fresh",
                "--output", result], result.parent, result.name)
        layout = root / "stage2_visual_layout_001"
        add("visual_layout", [sim, "scripts/stage2_visual_layout.py", "--source",
            root / "stage2_visual_distractor_001", "--output", layout], layout, "manifest.json")
        result = root / "stage2_spatial_policy_visual_001.json"
        add("visual_policy", [py, "scripts/stage2_spatial_policy.py", "--layout", layout,
            "--contexts", root / "stage2_visual_context_001", "--grounded",
            Path(config["grounded_dir"]) / "seed_7.pt", "--stage1-checkpoints",
            *[Path(config["stage1_sidecars"]) / (n + ".pt") for n in ("latent", "text", "structured")],
            "--context-source", "fresh", "--output", result], result.parent, result.name)
    elif a.phase == "video":
        for task, mode in ((0, "latent_invariant"), (1, "stage1_latent")):
            spec = tasks[str(task)]
            rows = [r for r in read(Path(spec["contexts"]) / "manifest.json")["records"]
                    if r["split"] == "test"]
            initial = min(r["initial"] for r in rows)
            dest = root / f"stage2_video_t{task}_001"
            command = [py, "scripts/stage2_evaluate.py", "--demos", spec["demos"], "--contexts", spec["contexts"],
                "--checkpoint", Path(config["grounded_dir"]) / "seed_7.pt", "--sim-python", sim,
                "--mode", mode, "--device", "cuda" if task == 1 else "cpu",
                "--max-pairs", "1", "--video-initial", str(initial), "--output", dest]
            if task == 1:
                command += ["--stage1-checkpoint", Path(config["stage1_sidecars"]) / "latent.pt"]
            add(f"video_t{task}", command, dest, "report.json")
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("generated", "text", "anchored", "noguard", "relative_diagnostic", "relative_holdout", "spatial", "video"), required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--sim-python", required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--budget-gib", type=float, default=20)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    jobs = plan(a, read(a.config))
    if a.dry_run:
        print(json.dumps([{"name": n, "command": c, "marker": str(m)} for n, c, _, m in jobs], indent=2))
        return
    folder = Path("outputs") / f"stage2_aux_{a.phase}_001_logs"
    folder.mkdir(exist_ok=True)
    journal = folder / "completed.jsonl"
    done = {}
    if journal.exists():
        done = {r["name"]: r for r in map(json.loads, journal.read_text().splitlines())}
    source_hash = digest(Path(__file__))
    for name, command, destination, marker in jobs:
        fingerprint = hashlib.sha256(json.dumps(command).encode()).hexdigest()
        if name in done:
            entry = done[name]
            if entry["source_sha256"] != source_hash or entry["command_sha256"] != fingerprint or not marker.is_file() or entry["result_sha256"] != digest(marker):
                raise RuntimeError("Completed job differs: " + name)
            continue
        if marker.exists() or (destination.is_dir() and destination.name != "outputs"):
            raise RuntimeError("Inspect partial output before retrying: " + name)
        used = int(subprocess.check_output(["du", "-sB1", "."], text=True).split()[0])
        if used >= a.budget_gib * 1024 ** 3:
            raise RuntimeError("Project storage budget reached")
        attempt = 1
        while (folder / f"{name}_{attempt:03}.log").exists():
            attempt += 1
        tag = f"{name}_{attempt:03}"
        wrapped = [sys.executable, "scripts/resource_run.py", "--gpu", str(a.gpu),
                   "--record", str(folder / (tag + ".private.json")),
                   "--public-report", str(folder / (tag + ".resource.json")), "--", *command]
        print("starting", name, flush=True)
        with (folder / (tag + ".log")).open("x") as stream:
            subprocess.run(wrapped, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if not marker.is_file():
            raise RuntimeError("Missing output marker: " + name)
        entry = {"name": name, "source_sha256": source_hash, "command_sha256": fingerprint,
                 "result_sha256": digest(marker)}
        with journal.open("a") as stream:
            stream.write(json.dumps(entry) + "\n")
        print("completed", name, flush=True)


if __name__ == "__main__":
    main()
