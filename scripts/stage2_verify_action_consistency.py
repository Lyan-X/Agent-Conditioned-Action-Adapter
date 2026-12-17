"""Check offline first actions against the recorded closed-loop actions."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

RUNS = {"latent_plain": ("stage2_materialized_guard", "latent_plain", False),
        "latent_invariant": ("stage2_materialized_guard", "latent_invariant", False),
        "anchored_tool": ("stage2_materialized_anchor", "anchored_tool", True),
        "anchored_tool_clean": ("stage2_materialized_anchor", "anchored_tool_clean", True),
        "anchored_tool_last": ("stage2_materialized_anchor", "anchored_tool_last", True),
        "relative_anchored": ("stage2_relative_materialized", "relative_anchored", True)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--analysis", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    raw = a.analysis.read_bytes()
    report = json.loads(raw)
    cache, groups = {}, defaultdict(list)
    for row in report["records"]:
        if row["mode"] not in RUNS:
            continue
        prefix, suffix, numbered = RUNS[row["mode"]]
        name = f'{prefix}_t{row["task"]}_s{row["seed"]}' + ("_001" if numbered else "")
        folder = a.root / name / (row["variant"] + "_" + suffix)
        if folder not in cache:
            with (folder / "episodes.jsonl").open(encoding="utf-8") as stream:
                cache[folder] = {(r["initial"], r["family"], r["descriptor"]): r
                                 for r in map(json.loads, stream)}
        key = (row["initial"], row["family"], row["descriptor"])
        if key not in cache[folder]:
            raise ValueError("An analyzed assignment has no recorded rollout")
        error = float(np.max(np.abs(np.asarray(row["action"]) - cache[folder][key]["first_action"])))
        groups[row["mode"]].append(error)
    result = {"analysis_sha256": hashlib.sha256(raw).hexdigest(), "tolerance": 1e-5,
              "groups": {mode: {"matched": len(errors), "max_abs_error": max(errors),
                                 "exceeding_tolerance": sum(e > 1e-5 for e in errors)}
                         for mode, errors in sorted(groups.items())}}
    if not groups or any(g["exceeding_tolerance"] for g in result["groups"].values()):
        raise ValueError("Offline and recorded actions differ")
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
