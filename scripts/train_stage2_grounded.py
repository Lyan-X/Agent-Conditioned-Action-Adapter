"""Train the grounded candidate with scene-separated Stage 0 supervision."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from policy_runtime import gripper_history
from waypoint_runtime import recover_goals
from stage2_grounded import (ContextReadout, GroundedController, VisualKeypoints, augment,
                             heatmap_loss, pool_context, project_pixels)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data(demos, scene_report, matrix, contexts, augmented):
    manifest = read(demos / "manifest.json")
    mapping = {(r["initial"], r["descriptor"]): r for r in read(scene_report)["rows"]}
    split = {r["initial"]: r["split"] for r in manifest["records"]}
    image_rows = {"train": [], "validation": []}
    for initial, group in sorted(split.items()):
        if group not in image_rows:
            continue
        rows = [r for (i, _), r in mapping.items() if i == initial]
        rows.sort(key=lambda r: r["target"])
        if len(rows) != 2:
            raise ValueError("Expected two objects per scene")
        points = np.array([r["target_world"] for r in rows] + [rows[0]["plate_world"]])
        with Image.open(demos / "scenes" / f"{initial:03}.png") as image:
            image = np.asarray(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)).copy()
        image_rows[group].append((image.transpose(2, 0, 1), project_pixels(points, matrix)))
    vision = {s: (torch.tensor(np.stack([x[0] for x in rows])),
                  torch.tensor(np.stack([x[1] for x in rows]), dtype=torch.float32))
              for s, rows in image_rows.items()}
    controller_rows = {"train": [], "validation": []}
    for row in manifest["records"]:
        if row["split"] not in controller_rows or not row["outcome"]["success"]:
            continue
        truth = mapping[(row["initial"], row["descriptor"])]
        target, plate = truth["target_world"], truth["plate_world"]
        with np.load(demos / "demos" / row["demo"], allow_pickle=False) as demo:
            states, actions = demo["states"], demo["actions"]
            goals = recover_goals(states, actions, demo["phases"])
            states = np.concatenate((states, np.asarray(gripper_history(actions), dtype=np.float32)), axis=1)
            for i in range(0, len(states), 4):
                controller_rows[row["split"]].append((states[i], target, plate, goals[i], actions[i, 6] > 0))
    controller = {s: tuple(torch.tensor(np.asarray([r[i] for r in rows]), dtype=torch.float32)
                           for i in range(5)) for s, rows in controller_rows.items()}
    cm = read(contexts / "manifest.json")
    rows = [r for r in cm["records"] if r["split"] == "train"]
    clean = torch.stack([pool_context(contexts, r) for r in rows])
    labels = torch.tensor([r["structured_descriptor"].startswith("farther") for r in rows], dtype=torch.float32)
    aug = []
    for folder in augmented:
        by_key = {r["key"]: r for r in read(folder / "manifest.json")["records"]}
        if any(r["key"] not in by_key or by_key[r["key"]]["structured_descriptor"] != r["structured_descriptor"] for r in rows):
            raise ValueError("Augmentation is missing an aligned training pair")
        aug.append(torch.stack([pool_context(folder, by_key[r["key"]]) for r in rows]))
    if not aug:
        raise ValueError("At least one paired nuisance training variant is required")
    return vision, controller, (clean, labels, torch.stack(aug))


def train_vision(data, device, seed, epochs):
    model = VisualKeypoints().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    gen = torch.Generator(device=device).manual_seed(seed)
    train = tuple(x.to(device) for x in data["train"])
    val = tuple(x.to(device) for x in data["validation"])
    best, best_state, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(train[0]), generator=gen, device=device).split(8):
            x, p = augment(train[0][ids], train[1][ids], gen)
            opt.zero_grad(set_to_none=True)
            loss = heatmap_loss(model(x), p)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            value = float(heatmap_loss(model(val[0]), val[1]))
        history.append(value)
        if value < best:
            best, best_state = value, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, {"best_validation_loss": best, "validation_history": history}


def train_controller(data, device, seed, epochs):
    model = GroundedController().to(device)
    train = tuple(x.to(device) for x in data["train"])
    val = tuple(x.to(device) for x in data["validation"])
    model.mean.copy_(train[0].mean(0))
    model.std.copy_(train[0].std(0).clamp_min(0.02))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    gen = torch.Generator(device=device).manual_seed(seed)
    def loss_for(batch):
        state, target, plate, goal, grip = batch
        raw = model(state, target, plate)
        return F.mse_loss(raw[:, :3], (goal - model.center) / model.scale) + 0.15 * F.binary_cross_entropy_with_logits(raw[:, 3], grip)
    best, best_state, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(train[0]), generator=gen, device=device).split(128):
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
            best, best_state = value, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, {"best_validation_loss": best, "validation_history": history}


def train_context(data, device, seed, robust, epochs=120):
    clean, labels, augmented = (x.to(device) for x in data)
    model = ContextReadout(clean.shape[-1]).to(device)
    model.mean.copy_(clean.mean(0))
    model.std.copy_(clean.std(0, unbiased=False).clamp_min(1e-4))
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        logits = model(clean)
        loss = F.binary_cross_entropy_with_logits(logits, labels) + 0.01 * model.linear.weight.square().sum()
        if robust:
            perturbed = model(augmented.flatten(0, 1)).reshape(len(augmented), -1)
            loss = loss + F.binary_cross_entropy_with_logits(perturbed, labels.expand_as(perturbed))
            loss = loss + 0.2 * F.mse_loss(perturbed, logits.expand_as(perturbed))
        loss.backward()
        opt.step()
    return model, float(loss.detach())


def main():
    p = argparse.ArgumentParser()
    for key in ("demos", "scene-report", "calibration", "contexts", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--augmented", type=Path, nargs="+", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    p.add_argument("--vision-epochs", type=int, default=120)
    p.add_argument("--controller-epochs", type=int, default=100)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds):
        raise ValueError("Seeds must be distinct")
    if a.device == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("Select one checked idle GPU")
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    calibration = read(a.calibration)
    matrix = np.asarray(calibration["matrix"])
    vision, controller, context = load_data(a.demos, a.scene_report, matrix, a.contexts, a.augmented)
    reports = []
    for seed in a.seeds:
        started = time.perf_counter()
        torch.manual_seed(seed)
        visual, vr = train_vision(vision, a.device, seed, a.vision_epochs)
        torch.manual_seed(seed)
        control, cr = train_controller(controller, a.device, seed, a.controller_epochs)
        torch.manual_seed(seed)
        plain, pl = train_context(context, a.device, seed, False)
        torch.manual_seed(seed)
        robust, rl = train_context(context, a.device, seed, True)
        checkpoint = {"seed": seed, "matrix": torch.tensor(matrix), "visual": visual.cpu().state_dict(),
            "controller": control.cpu().state_dict(), "plain": plain.cpu().state_dict(),
            "robust": robust.cpu().state_dict()}
        file = a.output / f"seed_{seed}.pt"
        torch.save(checkpoint, file)
        reports.append({"seed": seed, "seconds": time.perf_counter() - started, "visual": vr,
            "controller": cr, "plain_context_loss": pl, "robust_context_loss": rl,
            "checkpoint_sha256": digest(file)})
        print("trained", seed, "visual", vr["best_validation_loss"], "controller", cr["best_validation_loss"], flush=True)
    result = {"seeds": a.seeds, "vision_epochs": a.vision_epochs, "controller_epochs": a.controller_epochs,
        "training_scenes": {s: len(x[0]) for s, x in vision.items()}, "controller_samples": {s: len(x[0]) for s, x in controller.items()},
        "context_training_rows": len(context[0]), "paired_augmentation_count": len(context[2]),
        "scene_report_sha256": digest(a.scene_report), "calibration_sha256": digest(a.calibration),
        "context_manifest_sha256": digest(a.contexts / "manifest.json"), "reports": reports}
    (a.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
