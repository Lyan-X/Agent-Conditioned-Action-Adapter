"""Verify trajectory reuse against a direct closed-loop run."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return [json.loads(line) for line in (path / "episodes.jsonl").read_text().splitlines()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--direct", type=Path, required=True)
    p.add_argument("--materialized", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    def key(r):
        return r["initial"], r["family"], r["descriptor"]
    direct = {key(r): r for r in read(a.direct)}
    materialized = {key(r): r for r in read(a.materialized)}
    if not direct or not set(direct).issubset(materialized):
        raise ValueError("Missing matched direct episodes")
    fields = ("success", "steps", "first_lift_correct", "target_lifted", "first_lift_step",
              "approached", "transported", "released_after_transport", "predicted_far")
    failures = []
    for k, row in direct.items():
        other = materialized[k]
        for field in fields:
            if row[field] != other[field]:
                failures.append({"key": list(k), "field": field})
        if not np.allclose(row["first_action"], other["first_action"], atol=1e-6, rtol=0):
            failures.append({"key": list(k), "field": "first_action"})
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump({"matched_episodes": len(direct), "mismatches": failures}, stream, indent=2)
        stream.write("\n")
    if failures:
        raise SystemExit("Trajectory reuse validation failed")


if __name__ == "__main__":
    main()
