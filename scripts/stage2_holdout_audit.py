"""Audit preregistered holdouts before inspecting policy outcomes."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from policy_runtime import eligible_records


def read(path):
    return json.loads((path / "manifest.json").read_text())


def digest(path):
    return hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()


def image_map(folder):
    out = defaultdict(set)
    for r in read(folder)["records"]:
        out[r["initial"]].add(r["image_sha256"])
    if any(len(v) != 1 for v in out.values()):
        raise ValueError("Inconsistent image hashes within a scene")
    return {i: next(iter(v)) for i, v in out.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--diagnostic-demos", nargs="+", type=Path, required=True)
    p.add_argument("--holdout", nargs="+", required=True, help="name=demos,contexts")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    known = {h for path in a.diagnostic_demos for h in image_map(path).values()}
    previous, reports = set(), {}
    for spec in a.holdout:
        name, pair = spec.split("=", 1)
        demos, contexts = map(Path, pair.split(","))
        dm, cm = read(demos), read(contexts)
        hashes = image_map(demos)
        if set(hashes) - set(range(50)):
            raise ValueError("Unexpected holdout initial state")
        by_scene = defaultdict(list)
        for row in dm["records"]:
            by_scene[row["initial"]].append(row)
        feasible = {i for i, rows in by_scene.items() if len(rows) == 2 and
                    len({r["descriptor"] for r in rows}) == 2 and all(r["outcome"]["success"] for r in rows)}
        overlap = sorted(i for i, h in hashes.items() if h in known)
        other_overlap = sorted(i for i, h in hashes.items() if h in previous)
        valid = {r["initial"] for r in eligible_records(cm) if r["split"] == "test"}
        families = Counter(r["family"] for r in eligible_records(cm) if r["split"] == "test"
                           and r["initial"] in feasible - set(overlap))
        reports[name] = {"task": dm["task"], "requested": len(hashes),
            "expert_complete_pairs": len(feasible), "expert_incomplete_scenes": sorted(set(hashes) - feasible),
            "diagnostic_image_overlap": overlap, "earlier_holdout_image_overlap": other_overlap,
            "eligible_context_scenes": sorted((feasible & valid) - set(overlap)),
            "eligible_context_assignments_by_family": dict(families), "context_failures": len(cm["failures"]),
            "demo_sha256": digest(demos), "context_sha256": digest(contexts)}
        previous.update(hashes.values())
    with a.output.open("x", encoding="utf-8") as f:
        json.dump({"rule": "Exclude exact diagnostic image overlaps; report cross-holdout overlap separately",
                   "holdouts": reports}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
