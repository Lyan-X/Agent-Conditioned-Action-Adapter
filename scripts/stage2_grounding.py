"""Measure first-waypoint target grounding of frozen Stage 1 policies."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from policy_runtime import context_bank, eligible_records
from waypoint_runtime import WaypointPolicy


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(demos, contexts, scene_report, checkpoints):
    dm = read(demos / "manifest.json")
    rows = [r for r in eligible_records(read(contexts / "manifest.json")) if r["split"] == "test"]
    truth = {(r["initial"], r["descriptor"]): r for r in read(scene_report)["rows"]}
    results = []
    for checkpoint in checkpoints:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = WaypointPolicy(**ckpt["config"]).eval()
        model.load_state_dict(ckpt["model"], strict=True)
        bank, mask = context_bank(rows, model.arm, contexts, ckpt["vocab"])
        for i, row in enumerate(rows):
            other = next(j for j, r in enumerate(rows) if r["initial"] == row["initial"]
                         and r["family"] == row["family"] and r["structured_descriptor"] != row["structured_descriptor"])
            with np.load(demos / "demos" / row["demo"], allow_pickle=False) as demo:
                image, state = demo["images"][0], demo["states"][0]
            x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
            s = torch.from_numpy(np.concatenate([state, np.array([-1, 0], dtype=np.float32)])).unsqueeze(0)
            target = truth[(row["initial"], row["structured_descriptor"])]
            other_desc = rows[other]["structured_descriptor"]
            alternative = truth[(row["initial"], other_desc)]
            target_goal = np.array(target["target_world"]) + [0, 0.04, 0.12]
            other_goal = np.array(alternative["target_world"]) + [0, 0.04, 0.12]
            for condition, j in (("normal", i), ("swapped", other)):
                with torch.inference_mode():
                    raw = model.predict(x, s, bank[j:j + 1] if bank is not None else None,
                                        mask[j:j + 1] if mask is not None else None)
                    goal = (raw[0, 0, :3] * model.goal_scale + model.goal_center).numpy()
                dt = float(np.linalg.norm(goal[:2] - target_goal[:2]))
                do = float(np.linalg.norm(goal[:2] - other_goal[:2]))
                results.append({"task": dm["task"], "initial": row["initial"], "family": row["family"],
                    "descriptor": row["structured_descriptor"], "arm": model.arm, "condition": condition,
                    "goal": goal.tolist(), "target_goal": target_goal.tolist(), "alternative_goal": other_goal.tolist(),
                    "target_xy_error": dt, "alternative_xy_error": do, "nearest_target": dt < do})
        del model, bank, mask
    return results


def main():
    p = argparse.ArgumentParser()
    for key in ("demos", "contexts", "scene-report", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    results = evaluate(a.demos, a.contexts, a.scene_report, a.checkpoints)
    groups = defaultdict(list)
    for r in results:
        groups[(r["arm"], r["condition"], r["family"])].append(r)
    summary = [{"group": list(key), "correct": sum(r["nearest_target"] for r in rows), "count": len(rows),
                "mean_target_xy_error_m": float(np.mean([r["target_xy_error"] for r in rows]))}
               for key, rows in sorted(groups.items())]
    with a.output.open("x", encoding="utf-8") as f:
        json.dump({"metric": "nearest target in XY to first predicted waypoint, with simulator truth for scoring only",
                   "summary": summary, "episodes": results}, f, indent=2)
        f.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
