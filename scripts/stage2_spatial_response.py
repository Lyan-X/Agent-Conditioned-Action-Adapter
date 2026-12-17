"""Measure first-goal response to matched spatial interventions.

The comparison retains only assignments whose physical target identity is
unchanged. Fresh context and visual observations can both change.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from stage2_statistics import bootstrap


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(base, scene, layout, policy):
    original = {(r["initial"], r["family"], r["descriptor"], r["arm"]): r
                for r in base["episodes"] if r["condition"] == "normal"}
    targets = {(r["initial"], r["descriptor"]): r for r in scene["rows"]}
    changed = {r["initial"]: r for r in layout["rows"]
               if not r["layout_issue"] and len(r["expert"]) == 2
               and all(e["outcome"]["success"] for e in r["expert"].values())}
    order = layout["object_order"]
    groups = defaultdict(list)
    excluded = defaultdict(int)
    for row in policy["episodes"]:
        if row["condition"] != "normal" or not row["method"].startswith("stage1_"):
            continue
        arm = row["method"].removeprefix("stage1_")
        key = (row["initial"], row["family"], row["descriptor"], arm)
        group = (arm, row["family"])
        old, target = original.get(key), targets.get((row["initial"], row["descriptor"]))
        new = changed.get(row["initial"])
        if old is None or target is None or new is None:
            excluded[group] += 1
            continue
        name = new["targets"][row["descriptor"]]
        if name != target["target"]:
            excluded[group] += 1
            continue
        pos = np.asarray(new["positions"])[order.index(name), :2]
        old_pos = np.asarray(target["target_world"][:2])
        old_goal = np.asarray(old["goal"][:2]) - np.array([0., 0.04])
        new_goal = np.asarray(row["goal"][:2])
        delta, predicted = pos - old_pos, new_goal - old_goal
        norm = float(np.linalg.norm(delta))
        gain = float(np.dot(predicted, delta) / np.dot(delta, delta)) if norm > 1e-6 else None
        groups[group].append({"initial": row["initial"], "descriptor": row["descriptor"],
            "target_delta_xy_m": delta.tolist(), "predicted_delta_xy_m": predicted.tolist(),
            "projected_gain": gain, "delta_error_m": float(np.linalg.norm(predicted - delta))})
    output = []
    for (arm, family), rows in sorted(groups.items()):
        scene_gains = defaultdict(list)
        for row in rows:
            if row["projected_gain"] is not None:
                scene_gains[row["initial"]].append(row["projected_gain"])
        gains = [float(np.mean(v)) for v in scene_gains.values()]
        output.append({"arm": arm, "family": family, "assignments": len(rows),
            "excluded_assignments": excluded[(arm, family)], "scenes": len({r["initial"] for r in rows}),
            "mean_scene_projected_gain": float(np.mean(gains)) if gains else None,
            "gain_scene_bootstrap_ci95": bootstrap([gains]) if gains else None,
            "mean_delta_error_m": float(np.mean([r["delta_error_m"] for r in rows])), "rows": rows})
    return output


def main():
    p = argparse.ArgumentParser()
    for name in ("base", "scene", "layout", "policy", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    paths = (a.base, a.scene, a.layout, a.policy)
    base, scene, layout, policy = map(read, paths)
    result = {"variant": layout["variant"], "scope": "Exploratory matched first-goal response",
        "source_sha256": {name: digest(path) for name, path in zip(("base", "scene", "layout", "policy"), paths)},
        "groups": analyze(base, scene, layout, policy)}
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
