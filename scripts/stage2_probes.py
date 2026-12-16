"""Probe frozen Agent states with scene-separated training and transfer tests."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_set(demos, contexts, task, variant):
    dm = json.loads((demos / "manifest.json").read_text())
    cm = json.loads((contexts / "manifest.json").read_text())
    demos_by_key = {(r["initial"], r["descriptor"]): r for r in dm["records"]}
    groups = defaultdict(list)
    for row in cm["records"]:
        groups[(row["initial"], row["family"])].append(row)
    records = []
    for (initial, family), group in sorted(groups.items()):
        if len(group) != 2 or len({r["structured_descriptor"] for r in group}) != 2:
            continue
        for row in sorted(group, key=lambda r: r["structured_descriptor"]):
            descriptor = row["structured_descriptor"]
            demo = demos_by_key[(initial, descriptor)]
            saved = torch.load(contexts / (row["key"] + ".pt"), map_location="cpu", weights_only=True)
            positions = saved["positions"]
            begin, end = row["tool_span"]
            tool = [i for i, p in enumerate(positions) if begin <= p < end]
            final = [i for i, p in enumerate(positions) if p >= max(end, positions[-1] - 11)]
            if not tool or not final:
                raise ValueError("Missing token span")
            h = saved["states"].float()
            features = {}
            for token, indices in (("tool", tool), ("final", final)):
                pooled = h[:, indices, :].mean(dim=1)
                for i, layer in enumerate(cm["layers"]):
                    features[(token, str(layer))] = pooled[i]
                features[(token, "multi")] = pooled.flatten()
            seed_text = f"{task}:{initial}:{family}:{descriptor}"
            seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "little")
            generator = torch.Generator().manual_seed(seed)
            features[("random", "random")] = torch.randn(2560, generator=generator)
            records.append({"task": task, "initial": initial, "family": family, "split": row["split"],
                "variant": variant, "descriptor": descriptor, "image": demo["image_sha256"],
                "identity": int(demo["target"].endswith("_2")),
                "relative": int(descriptor.startswith("farther")), "features": features})
    return records


def fit(x, y, method, seed):
    mean = x.mean(0)
    scale = x.std(0, unbiased=False).clamp_min(1e-4)
    x = (x - mean) / scale / x.shape[1] ** 0.5
    y = y.float()
    if method == "ridge":
        centered = 2 * y - 1
        intercept = centered.mean()
        alpha = torch.linalg.solve(x @ x.T + 0.1 * torch.eye(len(x)), centered - intercept)
        def predict(z):
            z = (z - mean) / scale / z.shape[1] ** 0.5
            return (z @ x.T @ alpha + intercept) >= 0
        return predict
    torch.manual_seed(seed)
    if method == "logistic":
        model = nn.Linear(x.shape[1], 1)
        opt = torch.optim.LBFGS(model.parameters(), lr=1, max_iter=50, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y)
            loss = loss + 0.01 * model.weight.square().sum()
            loss.backward()
            return loss
        opt.step(closure)
    else:
        model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 1))
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.001)
        for _ in range(60):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x).flatten(), y)
            loss.backward()
            opt.step()
    def predict(z):
        with torch.no_grad():
            z = (z - mean) / scale / z.shape[1] ** 0.5
            return model(z).flatten() >= 0
    return predict


def metrics(rows, truth, predicted):
    correct = np.asarray(truth) == np.asarray(predicted)
    by_scene = defaultdict(list)
    for row, value in zip(rows, correct):
        by_scene[(row["task"], row["initial"])].append(float(value))
    values = np.array([np.mean(v) for v in by_scene.values()])
    rng = np.random.default_rng(2391)
    boot = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(1)
    return {"correct": int(correct.sum()), "count": len(correct), "scenes": len(values),
            "accuracy": float(correct.mean()), "scene_bootstrap_ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


def main():
    p = argparse.ArgumentParser()
    for key in ("task0-demos", "task0-contexts", "task1-demos", "task1-contexts", "nuisance", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    records = (load_set(args.task0_demos, args.task0_contexts, 0, "clean")
        + load_set(args.task1_demos, args.task1_contexts, 1, "clean")
        + load_set(args.task0_demos, args.nuisance, 0, "nuisance"))
    train_images = {r["image"] for r in records if r["task"] == 0 and r["split"] == "train"}
    excluded = [r for r in records if r["split"] != "train" and r["image"] in train_images]
    records = [r for r in records if r["split"] == "train" or r["image"] not in train_images]
    variants = sorted(records[0]["features"])
    results = []
    for family in ("tool", "history"):
        train = [r for r in records if r["task"] == 0 and r["variant"] == "clean"
                 and r["split"] == "train" and r["family"] == family]
        test_groups = defaultdict(list)
        for r in records:
            if r["split"] != "train":
                test_groups[(r["task"], r["split"], r["family"], r["variant"])].append(r)
        for feature in variants:
            x = torch.stack([r["features"][feature] for r in train])
            for label in ("relative", "identity"):
                y = torch.tensor([r[label] for r in train])
                for method in ("ridge", "logistic", "mlp"):
                    for control in (("normal", "shuffled") if feature == ("final", "multi") else ("normal",)):
                        target = y[torch.randperm(len(y), generator=torch.Generator().manual_seed(71))] if control == "shuffled" else y
                        predict = fit(x, target, method, 71)
                        for group, test in sorted(test_groups.items()):
                            z = torch.stack([r["features"][feature] for r in test])
                            pred = predict(z).numpy()
                            truth = [r[label] for r in test]
                            results.append({"train_family": family, "feature": list(feature), "label": label,
                                "probe": method, "control": control, "test_group": list(group),
                                "train_count": len(train), "metrics": metrics(test, truth, pred)})
        print("finished", family, flush=True)
    output = {"protocol": "Task 0 train only; per-family probes; scene-paired bootstrap, 2000 resamples; seed 71",
        "excluded_image_overlap_records": len(excluded), "results": results}
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(output, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
