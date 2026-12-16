"""Train a learned waypoint action head using the same paired demonstrations."""
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from policy_runtime import context_bank, eligible_records, vocabulary
from train_policy import samples, sha
from waypoint_runtime import WaypointPolicy, recover_goals


def goal_samples(rows, demos, stride):
    cache, all_goals = {}, []
    for row in rows:
        if row["demo"] not in cache:
            with np.load(demos / "demos" / row["demo"]) as d:
                cache[row["demo"]] = recover_goals(d["states"], d["actions"], d["phases"])
        goals = cache[row["demo"]]
        for t in range(0, len(goals), stride):
            chunk = np.zeros((8, 3), dtype=np.float32)
            n = min(8, len(goals) - t)
            chunk[:n] = goals[t:t + n]
            all_goals.append(chunk)
    return torch.from_numpy(np.stack(all_goals))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["current", "subgoal", "text", "structured", "latent"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--lr", type=float, default=0.0003)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one checked idle CUDA device")
    device = "cuda:0"
    rows = eligible_records(json.loads((args.contexts / "manifest.json").read_text()))
    train_rows = [r for r in rows if r["split"] == "train"]
    data = samples(rows, args.demos, args.stride)
    goals = goal_samples(rows, args.demos, args.stride)
    split_indices = {split: torch.tensor([i for i, idx in enumerate(data[4].tolist())
                            if rows[idx]["split"] == split], dtype=torch.long, device=device)
                     for split in ("train", "validation", "test")}
    if not all(len(split_indices[s]) for s in ("train", "validation")):
        raise RuntimeError("Training and validation pairs are required")
    train_states = data[1][split_indices["train"].cpu()]
    mean, std = train_states.mean(0), train_states.std(0).clamp_min(0.02)
    data = [x.to(device) for x in data]
    goals = goals.to(device)
    reports = {}
    for arm in args.arms:
        vocab = vocabulary(train_rows, include_subgoal=arm == "subgoal", include_generated=arm == "generated")
        torch.manual_seed(args.seed)
        model = WaypointPolicy(arm, len(vocab)).to(device)
        model.state_mean.copy_(mean)
        model.state_std.copy_(std)
        bank, bank_mask = context_bank(rows, arm, args.contexts, vocab)
        if bank is not None: bank = bank.to(device)
        if bank_mask is not None: bank_mask = bank_mask.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        arm_dir = args.output / arm
        arm_dir.mkdir()
        best, history = float("inf"), []
        started = time.perf_counter()

        def loss_for(index):
            image, state, action, valid, ctx_idx = [x[index] for x in data]
            ctx = bank[ctx_idx] if bank is not None else None
            mask = bank_mask[ctx_idx] if bank_mask is not None else None
            raw = model.predict(image, state, ctx, mask)
            goal = (goals[index] - model.goal_center) / model.goal_scale
            goal_loss = (raw[..., :3] - goal).square().mean(-1)
            grip_loss = F.binary_cross_entropy_with_logits(raw[..., 3], (action[..., 6] > 0).float(), reduction="none")
            return ((goal_loss + 0.15 * grip_loss) * valid).sum() / valid.sum()

        for epoch in range(args.epochs):
            model.train()
            train = split_indices["train"]
            train = train[torch.randperm(len(train), device=device)]
            total, count = 0.0, 0
            for batch in train.split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_for(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += float(loss.detach()) * len(batch)
                count += len(batch)
            model.eval()
            vals = []
            with torch.no_grad():
                for batch in split_indices["validation"].split(args.batch_size):
                    vals.append((float(loss_for(batch)), len(batch)))
            val = sum(x * n for x, n in vals) / sum(n for _, n in vals)
            history.append({"epoch": epoch + 1, "train_loss": total / count, "validation_loss": val})
            if val < best:
                best = val
                torch.save({"kind": "waypoint", "model": model.state_dict(), "config": model.config,
                            "vocab": vocab, "epoch": epoch + 1, "seed": args.seed,
                            "optimizer": optimizer.state_dict()}, arm_dir / "best.pt")
            scheduler.step()
            print(arm, epoch + 1, "train", round(total / count, 6), "validation", round(val, 6), flush=True)
        reports[arm] = {"parameters": sum(p.numel() for p in model.parameters()),
                        "best_validation_loss": best, "seconds": time.perf_counter() - started,
                        "checkpoint_sha256": sha(arm_dir / "best.pt"), "history": history}
        del model, optimizer, bank, bank_mask
        torch.cuda.empty_cache()
    report = {"kind": "waypoint", "seed": args.seed, "epochs": args.epochs,
              "batch_size": args.batch_size, "stride": args.stride, "lr": args.lr,
              "context_manifest_sha256": sha(args.contexts / "manifest.json"),
              "demo_manifest_sha256": sha(args.demos / "manifest.json"),
              "paired_context_count": len(rows), "samples": {s: len(i) for s, i in split_indices.items()},
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "arms": reports}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
