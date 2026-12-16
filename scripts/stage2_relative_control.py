"""Test a horizontally translation-invariant learned execution controller.

Training uses the same expert trajectories, validation split, seeds and loss
weights as the grounded controller. The visual and context models are frozen.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F

import stage2_evaluate
from stage2_anchored import pool
from stage2_evaluate import source_digest
from stage2_grounded import ContextReadout, VisualKeypoints
from train_stage2_grounded import load_data, read

SCALE = (0.2, 0.2, 0.15)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RelativeController(nn.Module):
    """Use target and plate offsets from the end effector and omit world XY."""
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(9))
        self.register_buffer("std", torch.ones(9))
        self.register_buffer("scale", torch.tensor(SCALE))
        self.net = nn.Sequential(nn.Linear(15, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(),
                                 nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 4))

    def forward(self, state, target, plate):
        other = (state[:, 2:] - self.mean) / self.std.clamp_min(0.02)
        return self.net(torch.cat((other, (target - state[:, :3]) / self.scale,
                                   (plate - state[:, :3]) / self.scale), dim=-1))

    def action(self, state, target, plate):
        raw = self(state, target, plate)
        delta = (raw[:, :3] * self.scale / 0.05).clamp(-1, 1)
        return torch.cat((delta, torch.zeros_like(delta), torch.tanh(raw[:, 3:4] / 2)), dim=-1)


def train_controller(data, seed, epochs):
    torch.manual_seed(seed)
    model = RelativeController()
    train, val = data["train"], data["validation"]
    model.mean.copy_(train[0][:, 2:].mean(0))
    model.std.copy_(train[0][:, 2:].std(0).clamp_min(0.02))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    gen = torch.Generator().manual_seed(seed)
    def loss_for(batch):
        state, target, plate, goal, grip = batch
        raw = model(state, target, plate)
        return F.mse_loss(raw[:, :3], (goal - state[:, :3]) / model.scale) + 0.15 * F.binary_cross_entropy_with_logits(raw[:, 3], grip)
    best, selected, history = float("inf"), None, []
    for _ in range(epochs):
        model.train()
        for ids in torch.randperm(len(train[0]), generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            loss = loss_for(tuple(x[ids] for x in train))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            opt.step()
        model.eval()
        with torch.no_grad():
            value = float(loss_for(val))
        history.append(value)
        if value < best:
            best = value
            selected = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(selected)
    return model, {"best_validation_loss": best, "validation_history": history}


def train(a):
    import numpy as np
    torch.set_num_threads(2)
    a.output.mkdir(parents=True, exist_ok=False)
    matrix = np.asarray(read(a.calibration)["matrix"])
    _, data, _ = load_data(a.demos, a.scene_report, matrix, a.contexts, a.augmented)
    reports = []
    for seed in (7, 19, 31):
        started = time.perf_counter()
        model, history = train_controller(data, seed, 100)
        base_path = a.grounded / f"seed_{seed}.pt"
        anchor_path = a.anchored / f"seed_{seed}.pt"
        base = torch.load(base_path, map_location="cpu", weights_only=True)
        anchor = torch.load(anchor_path, map_location="cpu", weights_only=True)
        if base["seed"] != seed or anchor["seed"] != seed:
            raise ValueError("Checkpoint seed mismatch")
        ck = {"seed": seed, "matrix": base["matrix"], "visual": base["visual"],
              "controller": model.state_dict(), "readout": anchor["models"]["anchored_tool"],
              "grounded_sha256": digest(base_path), "anchored_sha256": digest(anchor_path),
              "training_source_sha256": source_digest(Path(__file__))}
        out = a.output / f"seed_{seed}.pt"
        torch.save(ck, out)
        reports.append({"seed": seed, "seconds": time.perf_counter() - started, "controller": history,
                        "sha256": digest(out), "grounded_sha256": digest(base_path),
                        "anchored_sha256": digest(anchor_path)})
        print("trained relative controller", seed, history["best_validation_loss"], flush=True)
    result = {"epochs": 100, "training_samples": len(data["train"][0]),
              "validation_samples": len(data["validation"][0]), "reports": reports,
              "scene_report_sha256": digest(a.scene_report), "calibration_sha256": digest(a.calibration)}
    (a.output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def load_relative(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    visual, controller = VisualKeypoints().to(device).eval(), RelativeController().to(device).eval()
    readout = ContextReadout(ck["readout"]["mean"].numel()).to(device).eval()
    visual.load_state_dict(ck["visual"])
    controller.load_state_dict(ck["controller"])
    readout.load_state_dict(ck["readout"])
    return visual, controller, readout, readout, ck["matrix"].numpy(), ck["seed"]


def evaluate(a):
    # Reuse the Stage 2 simulator and scoring code without changing its source.
    stage2_evaluate.load_grounded = load_relative
    stage2_evaluate.pool_context = lambda path, row: pool(path, row, "tool", "all")
    base_mode = "oracle_position" if a.mode == "oracle" else "latent_invariant"
    sys.argv = ["stage2_evaluate.py", "--demos", str(a.demos), "--contexts", str(a.contexts),
                "--checkpoint", str(a.checkpoint), "--sim-python", a.sim_python, "--mode", base_mode,
                "--device", "cpu", "--output", str(a.output)]
    if a.exclude_scenes:
        sys.argv += ["--exclude-scenes", *map(str, a.exclude_scenes)]
    stage2_evaluate.main()
    run_path, report_path = a.output / "run.json", a.output / "report.json"
    run, report = read(run_path), read(report_path)
    run["mode"] = "relative_oracle" if a.mode == "oracle" else "relative_anchored"
    run["relative_source_sha256"] = source_digest(Path(__file__))
    run["anchored_source_sha256"] = source_digest(Path(__file__).with_name("stage2_anchored.py"))
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    report["run"] = run
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def rollouts(a):
    import stage2_grounded_rollouts
    stage2_grounded_rollouts.load_grounded = load_relative
    sys.argv = ["stage2_grounded_rollouts.py", "--demos", str(a.demos), "--checkpoint", str(a.checkpoint),
                "--sim-python", a.sim_python, "--output", str(a.output)]
    if a.exclude_scenes:
        sys.argv += ["--exclude-scenes", *map(str, a.exclude_scenes)]
    stage2_grounded_rollouts.main()
    run_path, report_path = a.output / "run.json", a.output / "report.json"
    run, report = read(run_path), read(report_path)
    run["relative_source_sha256"] = source_digest(Path(__file__))
    run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    report["run"] = run
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def materialize(a):
    import stage2_materialize
    stage2_materialize.load_grounded = load_relative
    stage2_materialize.pool_context = lambda path, row: pool(path, row, "tool", "all")
    sys.argv = ["stage2_materialize.py", "--rollouts", str(a.rollouts), "--checkpoint", str(a.checkpoint),
                "--contexts", *a.contexts, "--modes", "latent_invariant", "--output", str(a.output)]
    stage2_materialize.main()
    for folder in sorted(a.output.iterdir()):
        if not folder.is_dir() or not folder.name.endswith("_latent_invariant"):
            continue
        new = folder.with_name(folder.name.removesuffix("_latent_invariant") + "_relative_anchored")
        folder.rename(new)
        run_path, report_path = new / "run.json", new / "report.json"
        run, report = read(run_path), read(report_path)
        run["mode"] = "relative_anchored"
        run["relative_source_sha256"] = source_digest(Path(__file__))
        run_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
        report["run"] = run
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    for name in ("demos", "scene-report", "calibration", "contexts", "grounded", "anchored", "output"):
        t.add_argument("--" + name, type=Path, required=True)
    t.add_argument("--augmented", type=Path, nargs="+", required=True)
    e = sub.add_parser("evaluate")
    for name in ("demos", "contexts", "checkpoint", "output"):
        e.add_argument("--" + name, type=Path, required=True)
    e.add_argument("--sim-python", required=True)
    e.add_argument("--mode", choices=("oracle", "anchored"), required=True)
    e.add_argument("--exclude-scenes", type=int, nargs="*", default=[])
    r = sub.add_parser("rollouts")
    for name in ("demos", "checkpoint", "output"):
        r.add_argument("--" + name, type=Path, required=True)
    r.add_argument("--sim-python", required=True)
    r.add_argument("--exclude-scenes", type=int, nargs="*", default=[])
    m = sub.add_parser("materialize")
    for name in ("rollouts", "checkpoint", "output"):
        m.add_argument("--" + name, type=Path, required=True)
    m.add_argument("--contexts", nargs="+", required=True)
    a = p.parse_args()
    {"train": train, "evaluate": evaluate, "rollouts": rollouts, "materialize": materialize}[a.command](a)


if __name__ == "__main__":
    main()
