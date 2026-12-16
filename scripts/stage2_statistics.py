"""Summarize paired closed-loop runs with scene and training-seed uncertainty."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_run(path):
    report = json.loads((path / "report.json").read_text())
    episodes = [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]
    return report, episodes


def bootstrap(matrix, seed=913, repeats=5000):
    """Crossed bootstrap over training seeds and the same scene pairs."""
    x = np.asarray(matrix, dtype=float)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeats):
        s = rng.integers(0, x.shape[0], x.shape[0])
        n = rng.integers(0, x.shape[1], x.shape[1])
        estimates.append(x[np.ix_(s, n)].mean())
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def paired_values(episodes):
    pairs = defaultdict(dict)
    for e in episodes:
        if e["descriptor"] in pairs[e["initial"]]:
            raise ValueError("Duplicate assignment")
        pairs[e["initial"]][e["descriptor"]] = e["success"]
    return {i: float(all(v.values())) for i, v in pairs.items() if len(v) == 2}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", required=True, help="label=completed-run-directory")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    groups = defaultdict(dict)
    for spec in a.run:
        label, value = spec.split("=", 1)
        report, episodes = read_run(Path(value))
        seed, task = report["seed"], report["run"]["task"]
        families = sorted({e["family"] for e in episodes})
        for family in families:
            rows = [e for e in episodes if e["family"] == family]
            key = (label, task, family)
            if seed in groups[key]:
                raise ValueError("Duplicate seed for label, task and family")
            groups[key][seed] = rows
    results = []
    for (label, task, family), runs in sorted(groups.items()):
        values = {seed: paired_values(rows) for seed, rows in runs.items()}
        scenes = sorted(set.intersection(*(set(v) for v in values.values())))
        if not scenes:
            raise ValueError("No common complete pairs")
        seeds = sorted(values)
        matrix = [[values[seed][i] for i in scenes] for seed in seeds]
        per_seed = []
        for seed in seeds:
            rows = runs[seed]
            per_seed.append({"seed": seed, "episodes": len(rows), "successes": sum(e["success"] for e in rows),
                "paired_successes": int(sum(values[seed][i] for i in scenes)), "pairs": len(scenes),
                "correct_first_lifts": sum(e["first_lift_correct"] is True for e in rows),
                "wrong_first_lifts": sum(e["first_lift_correct"] is False for e in rows),
                "no_lift": sum(e["first_lift_correct"] is None for e in rows),
                "approached": sum(e["approached"] for e in rows),
                "transported": sum(e["transported"] for e in rows),
                "released_after_transport": sum(e["released_after_transport"] for e in rows)})
        results.append({"label": label, "task": task, "family": family, "seeds": seeds, "scenes": scenes,
            "paired_success_mean": float(np.mean(matrix)),
            "seed_sd": float(np.std(np.mean(matrix, axis=1), ddof=1)) if len(seeds) > 1 else None,
            "ci95_crossed_bootstrap": bootstrap(matrix), "per_seed": per_seed,
            "excluded_noncommon_pairs": {str(s): len(values[s]) - len(scenes) for s in seeds}})
    with a.output.open("x", encoding="utf-8") as f:
        json.dump({"bootstrap_repeats": 5000, "results": results}, f, indent=2)
        f.write("\n")
    print("summarized", len(results), "groups")


if __name__ == "__main__":
    main()
