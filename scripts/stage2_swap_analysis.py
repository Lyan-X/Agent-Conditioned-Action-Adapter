"""Compare frozen Stage 1 normal and swapped Task 1 rollouts.

Swapped actions use the opposite assignment's recorded context. The opposite
normal rollout provides a matched check without new simulation or training.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from stage2_statistics import bootstrap, wilson_interval


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def opposite(key):
    if "_far_" in key:
        return key.replace("_far_", "_near_", 1)
    if "_near_" in key:
        return key.replace("_near_", "_far_", 1)
    raise ValueError("Missing target assignment")


def index(rows):
    result = {r["key"]: r for r in rows}
    if len(result) != len(rows) or any(opposite(k) not in result for k in result):
        raise ValueError("Incomplete or duplicate assignment pairs")
    return result


def analyze(normal, swapped):
    if (normal["swap_context"] or not swapped["swap_context"] or
            any(normal[k] != swapped[k] for k in ("arm", "checkpoint_sha256", "max_steps",
                "replan_steps", "release_guard", "stable_checks", "split"))):
        raise ValueError("Incompatible run settings")
    a, b = index(normal["episodes"]), index(swapped["episodes"])
    if set(a) != set(b):
        raise ValueError("Unmatched run keys")
    groups = defaultdict(lambda: defaultdict(list))
    for key, row in sorted(b.items()):
        other = a[opposite(key)]
        x = a[key]
        if len(row["first_action"]) != len(other["first_action"]):
            raise ValueError("Action dimensions differ")
        delta = max(abs(u-v) for u, v in zip(row["first_action"], other["first_action"]))
        lift = other["lift_diagnostics"]["first_lift_correct"]
        reverse_lift = None if lift is None else not lift
        groups[row["family"]][row["initial"]].append({
            "normal_success": x["outcome"]["success"],
            "swapped_success": row["outcome"]["success"],
            "normal_lift": x["lift_diagnostics"]["first_lift_correct"],
            "swapped_lift": row["lift_diagnostics"]["first_lift_correct"],
            "opposite_first_action_max_abs_difference": delta,
            "opposite_normal_wrong_success_matches": row["outcome"]["success"] == other["wrong_target"],
            "opposite_normal_lift_reversal_matches": row["lift_diagnostics"]["first_lift_correct"] == reverse_lift})
    output = {}
    for family, scenes in sorted(groups.items()):
        items = [r for scene in scenes.values() for r in scene]
        if any(len(rows) != 2 for rows in scenes.values()):
            raise ValueError("Expected two assignments per scene")
        metrics = {}
        for condition in ("normal", "swapped"):
            successes = sum(r[condition + "_success"] for r in items)
            lifts = [r[condition + "_lift"] for r in items]
            pairs = sum(all(r[condition + "_success"] for r in rows) for rows in scenes.values())
            metrics[condition] = {"episodes": len(items), "successes": successes,
                "correct_first_lifts": sum(v is True for v in lifts),
                "wrong_first_lifts": sum(v is False for v in lifts),
                "no_first_lift": sum(v is None for v in lifts),
                "paired_successes": pairs, "scene_pairs": len(scenes),
                "paired_success_wilson_ci95": wilson_interval(pairs, len(scenes))}
        differences = [[sum(int(r["swapped_success"]) - int(r["normal_success"]) for r in rows) / 2
                        for rows in scenes.values()]]
        metrics["swapped_minus_normal_episode_success"] = sum(differences[0]) / len(scenes)
        metrics["paired_scene_bootstrap_ci95"] = bootstrap(differences)
        metrics["opposite_first_action_max_abs_difference"] = max(r["opposite_first_action_max_abs_difference"] for r in items)
        metrics["opposite_normal_wrong_success_matches"] = sum(r["opposite_normal_wrong_success_matches"] for r in items)
        metrics["opposite_normal_lift_reversal_matches"] = sum(r["opposite_normal_lift_reversal_matches"] for r in items)
        output[family] = metrics
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--normal", type=Path, required=True)
    p.add_argument("--swapped", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in (a.normal, a.swapped)]
    result = {"source_sha256": {"normal": digest(a.normal), "swapped": digest(a.swapped)},
              "scope": "Frozen Stage 1 Task 1, one training seed, paired original and swapped runs",
              "families": analyze(*reports)}
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
