"""Intervene on frozen Stage 1 context at layer and token positions."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from policy_runtime import context_bank, eligible_records
from waypoint_runtime import WaypointPolicy


def span_indices(row):
    begin, end = row["tool_span"]
    positions = row["positions"]
    tool = [i for i, p in enumerate(positions) if begin <= p < end]
    final = [i for i, p in enumerate(positions) if p >= max(end, positions[-1] - 11)]
    return tool, final


def main():
    p = argparse.ArgumentParser()
    for key in ("demos", "contexts", "scene-report", "checkpoint", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = WaypointPolicy(**ck["config"]).eval()
    if model.arm != "latent":
        raise ValueError("Use the four-layer latent checkpoint")
    model.load_state_dict(ck["model"])
    manifest = json.loads((a.contexts / "manifest.json").read_text())
    rows = [r for r in eligible_records(manifest) if r["split"] == "test"]
    bank, masks = context_bank(rows, model.arm, a.contexts, ck["vocab"])
    truth = {(r["initial"], r["descriptor"]): r for r in json.loads(a.scene_report.read_text())["rows"]}
    results = []
    with torch.inference_mode():
        for i, row in enumerate(rows):
            j = next(j for j, other in enumerate(rows) if other["initial"] == row["initial"]
                     and other["family"] == row["family"] and other["structured_descriptor"] != row["structured_descriptor"])
            t, f = span_indices(row)
            ot, of = span_indices(rows[j])
            with np.load(a.demos / "demos" / row["demo"], allow_pickle=False) as demo:
                image, state = demo["images"][0], demo["states"][0]
            x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
            s = torch.tensor([*state.tolist(), -1., 0.]).unsqueeze(0)
            desc = row["structured_descriptor"]
            target = np.asarray(truth[(row["initial"], desc)]["target_world"])
            alternative = np.asarray(truth[(row["initial"], rows[j]["structured_descriptor"])]["target_world"])
            def goal(h, mask):
                raw = model.predict(x, s, h, mask)
                return (raw[0, 0, :3] * model.goal_scale + model.goal_center).numpy() - [0, 0.04, 0.12]
            normal = goal(bank[i:i+1], masks[i:i+1])
            interventions = [("normal", bank[i:i+1], masks[i:i+1]), ("full_swap", bank[j:j+1], masks[j:j+1])]
            for layer, name in enumerate(manifest["layers"]):
                h = bank[i:i+1].clone()
                if len(t) == len(ot) and len(f) == len(of):
                    h[:, layer] = bank[j:j+1, layer]
                    interventions.append(("layer_swap_" + str(name), h, masks[i:i+1]))
            if len(t) == len(ot) and len(f) == len(of):
                for label, src, dst in (("tool", ot, t), ("final", of, f)):
                    h = bank[i:i+1].clone()
                    h[:, :, dst] = bank[j:j+1, :, src]
                    interventions.append((label + "_swap", h, masks[i:i+1]))
                rng = np.random.default_rng(1000 + i)
                valid = np.flatnonzero(~masks[i].numpy())
                dst = sorted(rng.choice(valid, size=len(t), replace=False).tolist())
                h = bank[i:i+1].clone()
                h[:, :, dst] = bank[j:j+1, :, dst]
                interventions.append(("random_token_swap", h, masks[i:i+1]))
            for label, indices in (("tool_mask", t), ("final_mask", f)):
                m = masks[i:i+1].clone()
                m[:, indices] = True
                if not m.all():
                    interventions.append((label, bank[i:i+1], m))
            rng = np.random.default_rng(2000 + i)
            valid = np.flatnonzero(~masks[i].numpy())
            m = masks[i:i+1].clone()
            m[:, rng.choice(valid, size=len(t), replace=False).tolist()] = True
            if not m.all():
                interventions.append(("random_token_mask", bank[i:i+1], m))
            for condition, h, mask in interventions:
                pred = goal(h, mask)
                dt, do = np.linalg.norm(pred[:2] - target[:2]), np.linalg.norm(pred[:2] - alternative[:2])
                results.append({"initial": row["initial"], "family": row["family"], "descriptor": desc,
                    "condition": condition, "nearest_target": bool(dt < do), "target_xy_error_m": float(dt),
                    "action_change_m": float(np.linalg.norm(pred - normal))})
    groups = defaultdict(list)
    for r in results:
        groups[(r["family"], r["condition"])].append(r)
    summary = [{"group": list(k), "count": len(v), "nearest_target": sum(r["nearest_target"] for r in v),
        "mean_target_xy_error_m": float(np.mean([r["target_xy_error_m"] for r in v])),
        "mean_goal_change_m": float(np.mean([r["action_change_m"] for r in v]))} for k, v in sorted(groups.items())]
    with a.output.open("x", encoding="utf-8") as f:
        json.dump({"summary": summary, "episodes": results,
                   "limitations": "Partial swaps and masks can create off-distribution activations."}, f, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
