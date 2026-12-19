"""Verify drawer translation evidence and summarize all frozen layouts."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from acaa_goal03.drawer_layouts import OFFSETS, PROTOCOL, load_protocol


def sha(data):
    return hashlib.sha256(data).hexdigest()


def summarize(directory):
    protocol = load_protocol()
    raw = (directory / "records.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if not rows or rows[0].get("type") != "session" or rows[-1].get("type") != "end":
        raise ValueError("Incomplete evidence")
    if rows[0]["protocol_sha256"] != sha(PROTOCOL.read_bytes()):
        raise ValueError("Protocol mismatch")
    baseline = next(r["handle"] for r in rows if r["type"] == "baseline_geometry")
    geometry = {r["layout"]: r for r in rows if r["type"] == "geometry"}
    if len(geometry) != len(OFFSETS):
        raise ValueError("Incomplete geometry")
    for i, offset in enumerate(OFFSETS):
        r = geometry[i]
        if r["offset_m"] != list(offset):
            raise ValueError("Offset mismatch")
        if r["status"] == "valid":
            if sha((directory / ("state_" + str(i) + ".npy")).read_bytes()) != r["state_file_sha256"]:
                raise ValueError("State artifact mismatch")
    gate = next(r for r in rows if r["type"] == "geometry_gate")
    points = [r["handle"] for r in geometry.values() if r["status"] == "valid"]
    sep = min((math.dist(a,b) for i,a in enumerate(points) for b in points[i+1:]), default=0)
    base_sep = min((math.dist(a,baseline) for a in points), default=0)
    expected_gate = len(points) == len(OFFSETS) and sep >= .001 and base_sep >= .001
    if gate["passed"] != expected_gate:
        raise ValueError("Geometry gate mismatch")
    episodes = [r for r in rows if r["type"] == "episode"]
    keys = {(r["layout"],r["variant"]) for r in episodes}
    expected = {(i,v) for i in range(len(OFFSETS)) for v in (0,1)} if expected_gate else set()
    if keys != expected or len(keys) != len(episodes):
        raise ValueError("Incomplete or duplicate episodes")
    for r in episodes:
        if r["state_sha256"] != geometry[r["layout"]]["state_sha256"]:
            raise ValueError("Episode state mismatch")
    pairs = {}
    for i in range(len(OFFSETS)):
        subset = [r for r in episodes if r["layout"] == i]
        pairs[str(i)] = {"offset_m":list(OFFSETS[i]),"geometry_status":geometry[i]["status"],
                         "successes":sum(r.get("success") is True for r in subset),
                         "episodes":len(subset),
                         "termination":dict(Counter(r.get("termination",r.get("error_type",r["status"]))
                                                     for r in subset))}
    return {"raw_sha256":sha(raw),"protocol_sha256":sha(PROTOCOL.read_bytes()),
            "geometry_gate":expected_gate,"minimum_separation_m":sep,
            "minimum_baseline_distance_m":base_sep,"per_layout":pairs,
            "successful_episodes":sum(r.get("success") is True for r in episodes),
            "total_episodes":len(episodes),
            "successful_pairs":sum(v["successes"]==2 for v in pairs.values()),
            "scope":"privileged drawer control on translated procedural layouts",
            "formal_holdout_verified":False}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--directory",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    result=summarize(Path(a.directory))
    with Path(a.output).open("x",encoding="utf-8",newline="\n") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    main()
