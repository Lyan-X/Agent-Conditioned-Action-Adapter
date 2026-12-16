"""Post hoc analysis of saved first actions and evaluator-only lift proxies.

The expert actions are used only for analysis. No policy is trained here.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from merge_diagnostics import merge
from run_stage1 import jobs

DESCRIPTORS = {"near": "closer to the plate", "far": "farther from the plate"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expert_actions(directory):
    actions = {}
    for row in read(directory / "manifest.json")["records"]:
        if not row["outcome"]["success"]:
            continue
        with np.load(directory / "demos" / row["demo"]) as data:
            actions[(row["initial"], row["descriptor"])] = data["actions"][0, :3].astype(float)
    return actions


def action_comparison(action, target, other, tolerance=1e-6):
    actual = np.asarray(action[:3], dtype=float)
    target_mse = float(np.square(actual - target).mean())
    other_mse = float(np.square(actual - other).mean())
    rank = "target" if target_mse + tolerance < other_mse else (
        "other" if other_mse + tolerance < target_mse else "tie")
    return target_mse, other_mse, rank


def summarize(report, expert):
    groups = {}
    for episode in report["episodes"]:
        _, side, _ = episode["key"].split("_")
        other = "far" if side == "near" else "near"
        initial = episode["initial"]
        actual = episode["first_action"]
        target, alternate, rank = action_comparison(
            actual, expert[(initial, DESCRIPTORS[side])], expert[(initial, DESCRIPTORS[other])])
        groups.setdefault(episode["family"], []).append((target, alternate, rank, episode))
    result = {}
    for family, rows in groups.items():
        lift = [row[3]["lift_diagnostics"] for row in rows if "lift_diagnostics" in row[3]]
        result[family] = {"episodes": len(rows),
            "first_translation_mse_target": float(np.mean([r[0] for r in rows])),
            "first_translation_mse_other": float(np.mean([r[1] for r in rows])),
            "first_action_rank": dict(Counter(r[2] for r in rows)),
            "lift_diagnostics_count": len(lift),
            "first_lift": dict(Counter("correct" if x["first_lift_correct"] is True else
                "wrong" if x["first_lift_correct"] is False else "none" for x in lift)),
            "failure_type": dict(Counter(x["failure_type"] or "success" for x in lift))}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--primary", type=Path, required=True)
    p.add_argument("--supplement", type=Path, required=True)
    p.add_argument("--task0-demos", type=Path, required=True)
    p.add_argument("--task1-demos", type=Path, required=True)
    p.add_argument("--include-generated", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    experts = [expert_actions(path) for path in (a.task0_demos, a.task1_demos)]
    output = {"scope": "Post hoc first translation action versus the intended and alternate scripted expert. "
                       "A rank tie uses a 1e-6 MSE tolerance. Lift is an evaluator-only proxy.",
              "runs": {}}
    for label, task, arm, variant, guard in jobs():
        report = read(a.primary / label / "report.json")
        if report.get("diagnostic_version") != "lift-proxy-v1":
            report = merge(report, read(a.supplement / ("G18_" + label) / "report.json"))
        output["runs"][label] = {"task": task, "arm": arm, "variant": variant, "guard": guard,
                                 "families": summarize(report, experts[task])}
    if a.include_generated:
        for task in (0, 1):
            label = "G23_t" + str(task)
            report = read(a.supplement / (label + "_generated") / "report.json")
            output["runs"][label] = {"task": task, "arm": "generated", "variant": "normal", "guard": True,
                                     "families": summarize(report, experts[task])}
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2)
        stream.write("\n")
    print("Analyzed", len(output["runs"]), "completed jobs")


if __name__ == "__main__":
    main()
