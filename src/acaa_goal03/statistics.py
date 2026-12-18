"""Paired, layout-clustered summaries for Goal 03 rollout records."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def quantile(values, p):
    values = sorted(values)
    if not values:
        return None
    x = (len(values) - 1) * p
    lo = int(x)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (x - lo)


def key(row):
    return row["family"], row["layout"], int(row["variant"]), row["arm"]


def summarize(rows, plan, contrasts=(("G", "U"), ("G", "T"), ("G", "C"), ("G+", "G")),
              draws=10000, seed=31003):
    """Errors count as failures in observed intention-to-treat results. Missing stays missing."""
    expected = {key(row) for row in plan}
    if len(expected) != len(plan):
        raise ValueError("Duplicate planned episode")
    observed = {}
    for row in rows:
        k = key(row)
        if k not in expected or k in observed:
            raise ValueError("Unexpected or duplicate episode: " + str(k))
        if row["status"] not in ("completed", "error"):
            raise ValueError("Unknown episode status")
        if not isinstance(row["success"], bool):
            raise ValueError("Success must be boolean")
        observed[k] = row
    groups = defaultdict(dict)
    for (family, layout, variant, arm), row in observed.items():
        groups[family, layout, arm][variant] = row["status"] == "completed" and row["success"]
    paired = {(f, l, a): all(v.values()) for (f, l, a), v in groups.items() if set(v) == {0, 1}}
    arms = sorted({k[3] for k in expected})
    families = sorted({k[0] for k in expected})
    summary = {}
    for arm in arms:
        per_family = {}
        for family in families:
            planned = [k for k in expected if k[0] == family and k[3] == arm]
            actual = [observed[k] for k in planned if k in observed]
            pairs = [v for (f, _, a), v in paired.items() if f == family and a == arm]
            if planned:
                per_family[family] = {
                    "planned_episodes": len(planned), "observed_episodes": len(actual),
                    "errors": sum(r["status"] == "error" for r in actual),
                    "successes": sum(r["status"] == "completed" and r["success"] for r in actual),
                    "complete_pairs": len(pairs), "successful_pairs": sum(pairs),
                    "paired_rate": sum(pairs) / len(pairs) if pairs else None,
                }
        rates = [v["paired_rate"] for v in per_family.values()]
        summary[arm] = {"families": per_family,
                        "family_balanced_rate": (sum(rates)/len(rates)
                            if rates and all(v is not None for v in rates) else None)}
    results = {}
    rng = random.Random(seed)
    for a, b in contrasts:
        by_family = {}
        for f in families:
            layouts = sorted({l for ff, l, aa in paired if ff == f and aa == a}
                             & {l for ff, l, aa in paired if ff == f and aa == b})
            if layouts:
                by_family[f] = [int(paired[f, l, a]) - int(paired[f, l, b]) for l in layouts]
        if not by_family:
            continue
        means = [sum(v)/len(v) for v in by_family.values()]
        samples = []
        for _ in range(draws):
            samples.append(sum(sum(rng.choice(v) for _ in v)/len(v)
                               for v in by_family.values()) / len(by_family))
        results[a + " minus " + b] = {
            "family_balanced_difference": sum(means)/len(means),
            "cluster_bootstrap_95": [quantile(samples, .025), quantile(samples, .975)],
            "families": {f: {"pairs": len(v), "wins": v.count(1), "losses": v.count(-1),
                              "ties": v.count(0)} for f, v in by_family.items()},
            "warning": "Only complete observed pairs are compared; small samples can give degenerate intervals.",
        }
    return {"planned_episodes": len(expected), "observed_episodes": len(observed),
            "unrun_episodes": len(expected - set(observed)), "arms": summary,
            "contrasts": results, "bootstrap_draws": draws, "bootstrap_seed": seed}


def read_lines(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", required=True)
    p.add_argument("--plan", required=True, help="JSONL of planned family/layout/variant/arm keys")
    p.add_argument("--output", required=True, help="New summary JSON")
    a = p.parse_args()
    result = summarize(read_lines(a.episodes), read_lines(a.plan))
    with Path(a.output).open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
