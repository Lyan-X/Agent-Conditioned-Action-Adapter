"""Post hoc geometry audit of the frozen procedural feasibility records."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

from acaa_goal03.independent_layouts import ROOT, SKILLS, load_protocol


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()][1:]


def point(row):
    if row["skill"] == "pick":
        return row["samples"][0]["object_position"]
    if row["skill"] == "drawer":
        return row["samples"][0]["target"]
    return row["initial_plate"]


def distances(points):
    return [math.dist(a, b) for a, b in itertools.combinations(points, 2)]


def audit(new, old, seeds):
    result = {}
    for skill in SKILLS:
        current = [r for r in new if r["skill"] == skill and r["variant"] == 0]
        previous = [r for r in old if r["skill"] == skill and r["variant"] == 0]
        if len(current) != len(seeds) or {r["seed"] for r in current} != set(seeds):
            raise ValueError("Incomplete geometry sample")
        points = [point(r) for r in current]
        prior = [point(r) for r in previous]
        within = distances(points)
        nearest = [min(math.dist(p, q) for q in prior) for p in points] if prior else []
        result[skill] = {"samples": len(points),
            "distinct_at_1e_5_m": len({tuple(round(v, 5) for v in p) for p in points}),
            "minimum_separation_m": min(within), "maximum_separation_m": max(within),
            "nearest_prior_min_m": min(nearest) if nearest else None,
            "nearest_prior_max_m": max(nearest) if nearest else None}
    return result


def main():
    p = argparse.ArgumentParser()
    for arg in ("new", "prior", "output"):
        p.add_argument("--" + arg, required=True)
    a = p.parse_args()
    protocol = load_protocol()
    new, old = Path(a.new), Path(a.prior)
    result = {"scope": "post hoc geometric proxies, not independent tasks or learned performance",
              "proxies": {"pick": "first recorded object position",
                          "drawer": "first recorded hover target, fixed offset from handle",
                          "push": "initial plate position"},
              "new_sha256": hashlib.sha256(new.read_bytes()).hexdigest(),
              "prior_sha256": hashlib.sha256(old.read_bytes()).hexdigest(),
              "skills": audit(read_records(new), read_records(old), protocol["seeds"])}
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
