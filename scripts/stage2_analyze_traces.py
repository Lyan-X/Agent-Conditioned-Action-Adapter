"""Summarize measured Stage 2 waypoint traces without assigning causes.

The first-waypoint distance uses the Stage 1 approach offset. Nearest-target
agreement is an observational proxy and does not establish semantic grounding.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

BOWLS = ("akita_black_bowl_1", "akita_black_bowl_2")
OFFSET = np.array([0., 0.04, 0.12])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(trace):
    if not trace["steps"]:
        raise ValueError("Empty trace")
    target = trace["target_name"]
    positions = trace["steps"][0]["object_positions"]
    other = [name for name in BOWLS if name != target and name in positions]
    if target not in positions or len(other) != 1:
        raise ValueError("Expected both bowl positions")
    goal = np.asarray(trace["steps"][0]["predicted_waypoint"]) - OFFSET
    intended = np.asarray(trace["initial_target_world"])
    alternative = np.asarray(positions[other[0]])
    target_error = float(np.linalg.norm(goal[:2] - intended[:2]))
    other_error = float(np.linalg.norm(goal[:2] - alternative[:2]))
    return {"initial": trace["initial"], "family": trace["family"], "descriptor": trace["descriptor"],
            "success": trace["success"], "observed_failure_category": trace["observed_failure_category"],
            "first_waypoint_target_xy_error_m": target_error,
            "first_waypoint_other_xy_error_m": other_error, "nearest_target": target_error < other_error,
            "events": trace["events"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    index = json.loads((a.export / "index.json").read_text(encoding="utf-8"))
    path = a.export / "traces.jsonl"
    if digest(path) != index["traces_sha256"]:
        raise ValueError("Trace checksum mismatch")
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["run_id"]].append(describe(row["record"]))
    result = {}
    for name, rows in sorted(groups.items()):
        if len(rows) != index["runs"][name]["trace_records"]:
            raise ValueError("Trace count mismatch")
        by_family = {}
        for family in sorted({r["family"] for r in rows}):
            selected = [r for r in rows if r["family"] == family]
            errors = [r["first_waypoint_target_xy_error_m"] for r in selected]
            by_family[family] = {"episodes": len(selected), "successes": sum(r["success"] for r in selected),
                "nearest_target": sum(r["nearest_target"] for r in selected),
                "mean_first_waypoint_target_xy_error_m": float(np.mean(errors)),
                "median_first_waypoint_target_xy_error_m": float(np.median(errors)),
                "observed_categories": dict(Counter(r["observed_failure_category"] for r in selected))}
        result[name] = {"summary": by_family, "episodes": rows}
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump({"scope": "Observed stages and waypoint proximity, not causal attribution",
                   "runs": result}, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
