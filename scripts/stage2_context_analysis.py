"""Measure context sensitivity with fixed visual observations."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from policy_runtime import context_bank, eligible_records
from stage2_evaluate import load_grounded
from stage2_grounded import keypoints, pool_context, select_world
from waypoint_runtime import WaypointPolicy


def main():
    p = argparse.ArgumentParser()
    for key in ("demos", "scene-report", "stage1", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--contexts", nargs="+", required=True, help="clean=directory variant=directory")
    p.add_argument("--grounded", nargs="+", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    sources = [(x.split("=", 1)[0], Path(x.split("=", 1)[1])) for x in a.contexts]
    if sources[0][0] != "clean":
        raise ValueError("Clean context must be first")
    ck = torch.load(a.stage1, map_location="cpu", weights_only=True)
    stage1 = WaypointPolicy(**ck["config"]).eval()
    stage1.load_state_dict(ck["model"])
    models = [load_grounded(path, "cpu") for path in a.grounded]
    truth = {(r["initial"], r["descriptor"]): r for r in json.loads(a.scene_report.read_text())["rows"]}
    clean, results = {}, []
    with torch.inference_mode():
        for variant, folder in sources:
            manifest = json.loads((folder / "manifest.json").read_text())
            rows = [r for r in eligible_records(manifest) if r["split"] == "test"]
            bank, mask = context_bank(rows, "latent", folder, ck["vocab"])
            features = torch.stack([pool_context(folder, r) for r in rows])
            logits = [(plain(features).numpy(), robust(features).numpy()) for _, _, plain, robust, _, _ in models]
            for i, row in enumerate(rows):
                desc = row["structured_descriptor"]
                expected = desc.startswith("farther")
                with np.load(a.demos / "demos" / row["demo"], allow_pickle=False) as demo:
                    image, state = demo["images"][0], demo["states"][0]
                x = torch.from_numpy(image.transpose(2, 0, 1).copy()).unsqueeze(0)
                s = torch.tensor([*state.tolist(), -1., 0.]).unsqueeze(0)
                t = np.asarray(truth[(row["initial"], desc)]["target_world"])
                other_desc = "closer to the plate" if expected else "farther from the plate"
                other = np.asarray(truth[(row["initial"], other_desc)]["target_world"])
                raw = stage1.predict(x, s, bank[i:i+1].float(), mask[i:i+1])
                goal = (raw[0, 0, :3] * stage1.goal_scale + stage1.goal_center).numpy() - [0, 0.04, 0.12]
                predictions = [("stage1_latent", None, goal, None)]
                for model, scores in zip(models, logits):
                    visual, _, _, _, matrix, seed = model
                    pixels = keypoints(visual(x))[0]
                    for name, value in (("grounded_plain", scores[0][i]), ("grounded_invariant", scores[1][i])):
                        selected, _ = select_world(pixels, matrix, bool(value >= 0))
                        predictions.append((name, seed, selected, float(value)))
                for method, seed, predicted, logit in predictions:
                    key = (row["initial"], row["family"], desc, method, seed)
                    if variant == "clean":
                        clean[key] = predicted.copy()
                    if key not in clean:
                        raise ValueError("Variant has no matching clean sample")
                    dt, do = np.linalg.norm(predicted[:2] - t[:2]), np.linalg.norm(predicted[:2] - other[:2])
                    results.append({"variant": variant, "initial": row["initial"], "family": row["family"],
                        "descriptor": desc, "method": method, "seed": seed, "target_xy_error_m": float(dt),
                        "nearest_target": bool(dt < do), "change_from_clean_m": float(np.linalg.norm(predicted - clean[key])),
                        "descriptor_correct": bool((logit >= 0) == expected) if logit is not None else None,
                        "logit": logit, "input_length": row.get("input_length")})
            del bank, mask, features
            print("analyzed", variant, flush=True)
    grouped = defaultdict(list)
    for r in results:
        grouped[(r["variant"], r["family"], r["method"], r["seed"] or 0)].append(r)
    summary = [{"group": list(k), "count": len(v), "nearest_target": sum(r["nearest_target"] for r in v),
        "descriptor_correct": sum(r["descriptor_correct"] is True for r in v),
        "mean_target_xy_error_m": float(np.mean([r["target_xy_error_m"] for r in v])),
        "mean_change_from_clean_m": float(np.mean([r["change_from_clean_m"] for r in v]))}
        for k, v in sorted(grouped.items())]
    with a.output.open("x", encoding="utf-8") as f:
        json.dump({"summary": summary, "episodes": results}, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
