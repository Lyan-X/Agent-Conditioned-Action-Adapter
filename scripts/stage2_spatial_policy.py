"""Evaluate first-goal sensitivity on physically validated spatial layouts."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from policy_runtime import context_bank, eligible_records
from stage2_evaluate import load_grounded
from stage2_grounded import keypoints, pool_context, select_world
from waypoint_runtime import WaypointPolicy


def main():
    p = argparse.ArgumentParser()
    for key in ("layout", "contexts", "grounded", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--stage1-checkpoints", nargs="+", type=Path, required=True)
    p.add_argument("--context-source", choices=("fresh", "stale"), required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    layout = json.loads((a.layout / "manifest.json").read_text())
    scene_rows = {r["initial"]: r for r in layout["rows"] if not r["layout_issue"]
                  and len(r["expert"]) == 2 and all(e["outcome"]["success"] for e in r["expert"].values())}
    contexts = json.loads((a.contexts / "manifest.json").read_text())
    rows = [r for r in eligible_records(contexts) if r["initial"] in scene_rows and r["split"] == "test"]
    if not rows:
        raise ValueError("No matched feasible expert pairs")
    visual, _, plain, robust, matrix, seed = load_grounded(a.grounded, "cpu")
    results = []
    def record(row, method, condition, goal):
        scene = scene_rows[row["initial"]]
        target_name = scene["targets"][row["structured_descriptor"]]
        index = layout["object_order"].index(target_name)
        positions = np.asarray(scene["positions"])
        target, other = positions[index], positions[1 - index]
        dt, do = np.linalg.norm(goal[:2] - target[:2]), np.linalg.norm(goal[:2] - other[:2])
        results.append({"initial": row["initial"], "family": row["family"], "descriptor": row["structured_descriptor"],
            "method": method, "condition": condition, "target_xy_error_m": float(dt), "other_xy_error_m": float(do),
            "nearest_target": bool(dt < do), "goal": np.asarray(goal).tolist()})
    with torch.inference_mode():
        features = torch.stack([pool_context(a.contexts, r) for r in rows])
        logits = {"grounded_plain": plain(features).numpy(), "grounded_invariant": robust(features).numpy()}
        for i, row in enumerate(rows):
            scene = scene_rows[row["initial"]]
            image = np.asarray(Image.open(a.layout / "images" / f'{row["initial"]:03}.png').convert("RGB"))
            x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
            pixels = keypoints(visual(x))[0]
            for method, scores in logits.items():
                target, _ = select_world(pixels, matrix, bool(scores[i] >= 0))
                record(row, method, "normal", target)
            target, _ = select_world(pixels, matrix, row["structured_descriptor"].startswith("farther"))
            record(row, "oracle_identity", "normal", target)
        for path in a.stage1_checkpoints:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            model = WaypointPolicy(**ck["config"]).eval()
            model.load_state_dict(ck["model"])
            bank, mask = context_bank(rows, model.arm, a.contexts, ck["vocab"])
            for i, row in enumerate(rows):
                scene = scene_rows[row["initial"]]
                image = np.asarray(Image.open(a.layout / "images" / f'{row["initial"]:03}.png').convert("RGB"))
                x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
                state = torch.tensor([*scene["state"], -1., 0.], dtype=torch.float32).unsqueeze(0)
                other = next(j for j, r in enumerate(rows) if r["initial"] == row["initial"]
                             and r["family"] == row["family"] and r["structured_descriptor"] != row["structured_descriptor"])
                for condition, j in (("normal", i), ("swapped", other)):
                    raw = model.predict(x, state, bank[j:j+1] if bank is not None else None,
                                        mask[j:j+1] if mask is not None else None)
                    goal = (raw[0, 0, :3] * model.goal_scale + model.goal_center).numpy() - [0, 0.04, 0.12]
                    record(row, "stage1_" + model.arm, condition, goal)
    grouped = defaultdict(list)
    for r in results:
        grouped[(r["method"], r["condition"], r["family"])].append(r)
    summary = [{"group": list(k), "count": len(v), "correct": sum(x["nearest_target"] for x in v),
                "mean_xy_error_m": float(np.mean([x["target_xy_error_m"] for x in v]))}
               for k, v in sorted(grouped.items())]
    with a.output.open("x", encoding="utf-8") as f:
        json.dump({"layout": layout["variant"], "context_source": a.context_source, "seed": seed,
                   "feasible_pairs": len(scene_rows), "summary": summary, "episodes": results}, f, separators=(",", ":"))
        f.write("\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
