"""Measure teacher-forced action errors for saved waypoint policies."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from policy_runtime import context_bank, eligible_records
from train_policy import samples
from waypoint_runtime import WaypointPolicy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--checkpoints", nargs="+", required=True, help="arm=checkpoint")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one checked idle CUDA device")
    rows = eligible_records(json.loads((args.contexts / "manifest.json").read_text()))
    data = samples(rows, args.demos, args.stride)
    indices = [i for i, r in enumerate(rows) if r["split"] == "test"]
    if not indices:
        raise ValueError("No test contexts")
    sample_indices = np.flatnonzero(np.isin(data[4].numpy(), indices))
    report = {}
    for spec in args.checkpoints:
        arm, file = spec.split("=", 1)
        path = Path(file)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("kind") != "waypoint" or ckpt["config"]["arm"] != arm:
            raise ValueError("Expected matching waypoint checkpoint")
        model = WaypointPolicy(**ckpt["config"]).cuda().eval()
        model.load_state_dict(ckpt["model"])
        bank, mask = context_bank(rows, arm, args.contexts, ckpt["vocab"])
        if bank is not None:
            bank = bank.cuda()
        if mask is not None:
            mask = mask.cuda()
        n = sq = xyz = grip = 0.0
        with torch.inference_mode():
            for start in range(0, len(sample_indices), args.batch_size):
                ids = torch.from_numpy(sample_indices[start:start + args.batch_size])
                image, state, target, valid, row_idx = [x[ids].cuda() for x in data]
                context = bank[row_idx] if bank is not None else None
                padding = mask[row_idx] if mask is not None else None
                prediction = model(image, state, context, padding)
                error = prediction - target
                n += float(valid.sum())
                sq += float((error.square().mean(-1) * valid).sum())
                xyz += float((error[..., :3].abs().mean(-1) * valid).sum())
                grip += float((((prediction[..., 6] > 0) == (target[..., 6] > 0)) * valid).sum())
        report[arm] = {"valid_actions": int(n), "action_mse": sq / n,
                       "translation_mae": xyz / n, "gripper_accuracy": grip / n,
                       "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        del model, bank, mask
        torch.cuda.empty_cache()
    result = {"split": "test", "stride": args.stride, "batch_size": args.batch_size,
              "normalization": "Seven normalized OSC actions, valid horizon positions",
              "arms": report}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
