"""Compare completed runs using paired scenes and crossed seed bootstrap."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from stage2_statistics import bootstrap, read_run

METRICS = ("paired_success", "episode_success", "correct_first_lift", "wrong_first_lift",
           "no_first_lift", "approached", "transported", "released_after_transport")
DESCRIPTORS = {"closer to the plate", "farther from the plate"}


def load_side(specs):
    out, tasks = {}, set()
    for spec in specs:
        seed, path = spec.split("=", 1)
        if seed in out:
            raise ValueError("Duplicate seed")
        report, episodes = read_run(Path(path))
        tasks.add(report["run"]["task"])
        groups = defaultdict(dict)
        for e in episodes:
            key = (e["initial"], e["family"])
            if e["descriptor"] in groups[key]:
                raise ValueError("Duplicate assignment")
            groups[key][e["descriptor"]] = e
        out[seed] = {k: v for k, v in groups.items() if set(v) == DESCRIPTORS}
    if len(tasks) != 1:
        raise ValueError("Each side must contain one task")
    return out, tasks.pop()


def values(pair):
    rows = list(pair.values())
    return np.array([all(r["success"] for r in rows),
        np.mean([r["success"] for r in rows]),
        np.mean([r["first_lift_correct"] is True for r in rows]),
        np.mean([r["first_lift_correct"] is False for r in rows]),
        np.mean([r["first_lift_correct"] is None for r in rows]),
        np.mean([r["approached"] for r in rows]),
        np.mean([r["transported"] for r in rows]),
        np.mean([r["released_after_transport"] for r in rows])], dtype=float)


def get_pair(groups, scene, family):
    return groups.get((scene, family), groups.get((scene, "shared")))


def compare(left, right):
    seeds = sorted((set(left) | set(right)) - {"fixed"}, key=int)
    if not seeds:
        seeds = ["fixed"]
    if any("fixed" not in side and set(side) != set(seeds) for side in (left, right)):
        raise ValueError("Seed sets must match, or one side must be explicitly fixed")
    if any("fixed" in side and len(side) != 1 for side in (left, right)):
        raise ValueError("A fixed reference cannot be mixed with trained seeds")
    sides = [(left.get(s, left.get("fixed")), right.get(s, right.get("fixed"))) for s in seeds]
    families = sorted({f for pair in sides for side in pair for _, f in side} - {"shared"})
    if not families:
        families = ["shared"]
    output = []
    for family in families:
        available = []
        for l, r in sides:
            ls = {i for i, f in l if f in (family, "shared")}
            rs = {i for i, f in r if f in (family, "shared")}
            available.append(ls & rs)
        scenes = sorted(set.intersection(*available))
        if not scenes:
            continue
        x = np.array([[values(get_pair(l, i, family)) - values(get_pair(r, i, family))
                       for i in scenes] for l, r in sides])
        metrics = {}
        for k, name in enumerate(METRICS):
            matrix = x[:, :, k]
            metrics[name] = {"difference": float(matrix.mean()),
                "ci95_crossed_bootstrap": bootstrap(matrix),
                "per_seed_difference": {s: float(matrix[j].mean()) for j, s in enumerate(seeds)}}
        output.append({"family": family, "seeds": seeds, "scenes": scenes,
            "left_fixed": "fixed" in left, "right_fixed": "fixed" in right,
            "excluded_noncommon_pairs": [len(v - set(scenes)) for v in available], "metrics": metrics})
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--left", nargs="+", required=True, help="seed=run or fixed=run")
    p.add_argument("--right", nargs="+", required=True, help="seed=run or fixed=run")
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    left, t1 = load_side(a.left)
    right, t2 = load_side(a.right)
    if t1 != t2:
        raise ValueError("Tasks differ")
    result = {"task": t1, "direction": "left minus right", "bootstrap_repeats": 5000,
              "results": compare(left, right)}
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
