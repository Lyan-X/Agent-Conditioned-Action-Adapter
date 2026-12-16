"""Summarize matched closed-loop reports with paired bootstrap intervals."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np


def interval(values, seed=7):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None
    rng = np.random.default_rng(seed)
    estimates = np.asarray([rng.choice(values, len(values), replace=True).mean() for _ in range(2000)])
    return [float(x) for x in np.quantile(estimates, [0.025, 0.975])]


def wilson_interval(successes, count, z=1.959963984540054):
    """Pointwise Wilson interval for a single pair-success proportion."""
    if count <= 0 or not 0 <= successes <= count:
        raise ValueError("Invalid binomial counts")
    p = successes / count
    denominator = 1 + z * z / count
    center = (p + z * z / (2 * count)) / denominator
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]

def percentiles(values):
    return {"n": len(values), "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95))} if values else None


def grouped(report):
    groups = defaultdict(list)
    for ep in report["episodes"]:
        groups[(ep["family"], ep["initial"])].append(ep)
    if any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("Every evaluated scene must contain both paired targets")
    return groups


def summarize(report, contexts, include_staged=True):
    groups = grouped(report)
    result = {}
    for family in sorted({f for f, _ in groups}):
        pairs = [pair for (f, _), pair in groups.items() if f == family]
        episodes = [ep for pair in pairs for ep in pair]
        pair_success = [all(ep["outcome"]["success"] for ep in pair) for pair in pairs]
        policy = [v for ep in episodes for v in ep["policy_latency_seconds"]]
        staged = []
        if include_staged and not report.get("swap_context"):
            for ep in episodes:
                row = contexts[ep["key"]]
                overhead = 0.0 if report["arm"] == "current" else row["agent_seconds"] + row["tool_seconds"]
                if report["arm"] in ("latent", "latent_last"):
                    overhead += row["replay_seconds"]
                if report["arm"] == "generated":
                    overhead += row["subgoal_seconds"]
                staged.append(overhead + ep["policy_latency_seconds"][0])
        action_changes = [float(np.mean(np.abs(np.asarray(pair[0]["first_action"]) -
                            np.asarray(pair[1]["first_action"]))))
                          for pair in pairs if all(ep.get("first_action") is not None for ep in pair)]
        lift = [ep["lift_diagnostics"] for ep in episodes if "lift_diagnostics" in ep]
        lift_summary = None
        if len(lift) == len(episodes):
            lift_summary = {"target_lifts": sum(x["target_lifted"] for x in lift),
                "correct_first_lifts": sum(x["first_lift_correct"] is True for x in lift),
                "wrong_first_lifts": sum(x["first_lift_correct"] is False for x in lift),
                "no_first_lift": sum(x["first_lift_correct"] is None for x in lift),
                "failure_types": {kind: sum(x["failure_type"] == kind for x in lift)
                    for kind in ("no_detected_lift", "wrong_first_lift", "placement_failure")}}
        result[family] = {
            "episodes": len(episodes), "successes": sum(ep["outcome"]["success"] for ep in episodes),
            "episode_success": float(np.mean([ep["outcome"]["success"] for ep in episodes])),
            "pairs": len(pairs), "both_success": sum(pair_success),
            "pair_success": float(np.mean(pair_success)), "pair_success_ci95": interval(pair_success),
            "pair_success_wilson_ci95": wilson_interval(sum(pair_success), len(pair_success)),
            "wrong_target": sum(ep["wrong_target"] for ep in episodes), "lift_proxy": lift_summary,
            "paired_first_action_mean_absolute_change": float(np.mean(action_changes)) if action_changes else None,
            "policy_step_seconds": percentiles(policy),
            "staged_first_action_seconds": percentiles(staged)}
    return result


def compare(left, right):
    a, b = grouped(left), grouped(right)
    if set(a) != set(b):
        raise ValueError("Comparisons require identical scene and family sets")
    out = {}
    for family in sorted({f for f, _ in a}):
        diffs = []
        for key in sorted(k for k in a if k[0] == family):
            x = all(e["outcome"]["success"] for e in a[key])
            y = all(e["outcome"]["success"] for e in b[key])
            diffs.append(int(x) - int(y))
        out[family] = {"pairs": len(diffs), "pair_success_difference": float(np.mean(diffs)),
                       "ci95": interval(diffs)}
    return out


def nuisance_change(left, right):
    a = {ep["key"]: ep for ep in left["episodes"]}
    b = {ep["key"]: ep for ep in right["episodes"]}
    if set(a) != set(b):
        raise ValueError("Nuisance comparisons require identical episode keys")
    changes = defaultdict(list)
    for key in sorted(a):
        x, y = a[key].get("first_action"), b[key].get("first_action")
        if x is not None and y is not None:
            changes[a[key]["family"]].append(float(np.mean(np.abs(np.asarray(x) - np.asarray(y)))))
    return {family: {"n": len(v), "mean_absolute_first_action_change": float(np.mean(v)),
                     "ci95": interval(v)} for family, v in changes.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--reports", nargs="+", required=True, help="label=report.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    context_rows = json.loads((args.contexts / "manifest.json").read_text())["records"]
    contexts = {r["key"]: r for r in context_rows}
    reports = {}
    for spec in args.reports:
        label, path = spec.split("=", 1)
        reports[label] = json.loads(Path(path).read_text())
    summaries = {label: summarize(report, contexts, label != "nuisance") for label, report in reports.items()}
    comparisons = {}
    if "latent" in reports:
        comparisons = {label: compare(reports["latent"], report)
                       for label, report in reports.items() if label != "latent"}
    result = {"summaries": summaries, "latent_minus": comparisons,
              "uncertainty": "2000 paired scene bootstrap resamples within family, seed 7",
              "nuisance_first_action_change": nuisance_change(reports["latent"], reports["nuisance"])
                  if "latent" in reports and "nuisance" in reports else None,
              "latency_note": "First-action times sum separately measured stages and exclude simulation reset and process startup."}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
