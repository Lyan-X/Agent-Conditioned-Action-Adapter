"""Summarize the paired development rollouts without treating variants as independent."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import statistics

from acaa_goal03.paired_context_common import SKILLS, SEEDS, FAMILIES

ARMS = ("B2", "C", "G", "G+")


def summarize(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    expected = {("B2", s, n, "reference", v) for s in SKILLS for n in SEEDS for v in (0, 1)}
    expected |= {(a, s, n, c, v) for a in ("C", "G", "G+") for s in SKILLS
                 for n in SEEDS for c in FAMILIES for v in (0, 1)}
    indexed = {(r["arm"], r["skill"], r["seed"], r["family"], r["variant"]): r for r in rows}
    if set(indexed) != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate rollout membership")
    if any(r["status"] != "completed" or not r.get("initial_view_verified") for r in rows):
        raise ValueError("Unverified or failed execution")
    views = defaultdict(set)
    for r in rows:
        views[r["skill"], r["seed"]].add(tuple(r["view_comparison"]["live_fingerprints"]))
    if any(len(v) != 1 for v in views.values()):
        raise ValueError("Live observation mismatch")

    def record(arm, s, n, c, v):
        return indexed[arm, s, n, "reference" if arm == "B2" else c, v]

    def pair(arm, s, n, c):
        return all(record(arm, s, n, c, v)["success"] for v in (0, 1))

    def counts(group):
        failures = Counter(r.get("failure") or "success" for r in group)
        secs = [r["model_seconds"] for r in group if "model_seconds" in r]
        return {"episodes": len(group), "successes": sum(r["success"] for r in group),
                "outcomes": dict(sorted(failures.items())),
                "median_policy_seconds": statistics.median(secs) if secs else None}

    groups = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        cells = []
        for s in SKILLS:
            for c in (("reference",) if arm == "B2" else FAMILIES):
                selected = [r for r in subset if r["skill"] == s and r["family"] == c]
                cells.append(dict(skill=s, family=c, **counts(selected),
                    paired_successes=sum(pair(arm, s, n, c) for n in SEEDS),
                    pairs=len(SEEDS)))
        pair_count = len(SEEDS) * len(SKILLS) * (1 if arm == "B2" else len(FAMILIES))
        paired_successes = sum(cell["paired_successes"] for cell in cells)
        groups[arm] = dict(**counts(subset), pairs=pair_count,
                           paired_successes=paired_successes, by_skill_family=cells)

    rng = random.Random(38103)
    comparisons = {}
    for left, right in (("G+", "G"), ("G+", "C"), ("G+", "B2"), ("C", "B2")):
        scene_values = {}
        for s in SKILLS:
            scene_values[s] = []
            for n in SEEDS:
                ep = sum(int(record(left, s, n, c, v)["success"]) -
                         int(record(right, s, n, c, v)["success"])
                         for c in FAMILIES for v in (0, 1)) / (2 * len(FAMILIES))
                pa = sum(int(pair(left, s, n, c)) - int(pair(right, s, n, c))
                         for c in FAMILIES) / len(FAMILIES)
                scene_values[s].append((ep, pa))
        flat = [v for s in SKILLS for v in scene_values[s]]
        samples = [[], []]
        for _ in range(10000):
            draw = [rng.choice(scene_values[s]) for s in SKILLS for _ in SEEDS]
            for j in (0, 1):
                samples[j].append(sum(v[j] for v in draw) / len(draw))
        def interval(values):
            values.sort()
            return [values[249], values[9749]]
        comparisons[left + " minus " + right] = {
            "episode_difference": sum(v[0] for v in flat) / len(flat),
            "episode_95pct_scene_bootstrap": interval(samples[0]),
            "pair_difference": sum(v[1] for v in flat) / len(flat),
            "pair_95pct_scene_bootstrap": interval(samples[1])}
    return {"episodes": len(rows), "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "groups": groups, "comparisons": comparisons,
            "max_primary_mae": max(r["view_comparison"]["primary_mae"] for r in rows),
            "max_primary_changed_fraction": max(r["view_comparison"]["primary_changed_fraction"] for r in rows),
            "historical_exact_count": sum(r["view_comparison"]["historical_exact"] for r in rows),
            "limitations": [
                "Previously exposed procedural development scenes, with four scenes per skill.",
                "Bootstrap resamples scenes within skill. Variants and context families share scenes.",
                "B2 is reused across families; it is not an independent observation for each family.",
                "Policy time includes action chunk inference only and excludes upstream Agent time.",
                "No training or independent test set evaluation was performed."]}


def compare_normalization(path, prior):
    def load(p):
        with gzip.open(p, "rt", encoding="utf8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        return {(r["arm"], r["skill"], r["seed"], r["family"], r["variant"]): r for r in rows}
    corrected, previous = load(path), load(prior)
    common = sorted(corrected.keys() & previous.keys())
    if not common or any(k[1] != "pick" for k in common):
        raise ValueError("Unexpected normalization comparison membership")
    for k in common:
        a, b = corrected[k], previous[k]
        if a["text"] != b["text"] or a["view_comparison"]["live_fingerprints"] != b["view_comparison"]["live_fingerprints"]:
            raise ValueError("Normalization comparison inputs differ")
    distances = []
    for k in common:
        a, b = corrected[k]["first_block"], previous[k]["first_block"]
        distances.append(sum(abs(x-y) for u,v in zip(a,b) for x,y in zip(u,v)) / (len(a)*len(a[0])))
    return {"matched_episodes": len(common), "prior_goal_successes": sum(previous[k]["success"] for k in common),
            "corrected_spatial_successes": sum(corrected[k]["success"] for k in common),
            "mean_absolute_first_block_difference": statistics.mean(distances),
            "prior_sha256": hashlib.sha256(prior.read_bytes()).hexdigest(),
            "scope": "Post hoc matched pick comparison with the interrupted Goal normalization run."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--prior", type=Path)
    a = p.parse_args()
    result = summarize(a.input)
    if a.prior:
        result["normalization_diagnostic"] = compare_normalization(a.input, a.prior)
    with a.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({"episodes": result["episodes"],
                      "successes": {a: result["groups"][a]["successes"] for a in ARMS}}))


if __name__ == "__main__":
    main()
