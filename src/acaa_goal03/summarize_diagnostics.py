"""Recompute the CPU diagnostics and the post hoc S2 review without filtering failures."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from acaa_goal03.s2_review import review


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def oracle_summary(records, task_field=False):
    episodes = [r for r in records if r.get("type") == "oracle_episode"]
    keys = [(r.get("task", 3), r["seed"], r["variant"]) for r in episodes]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate oracle episode")
    by_layout = defaultdict(dict)
    for r in episodes:
        by_layout[r.get("task", 3), r["seed"]][r["variant"]] = r
    if any(set(p) != {0, 1} for p in by_layout.values()):
        raise ValueError("Incomplete oracle pair")
    out = {"episodes": len(episodes), "successes": sum(r.get("success") is True for r in episodes),
           "pairs": len(by_layout), "successful_pairs": sum(all(r.get("success") is True for r in p.values())
                                                             for p in by_layout.values()),
           "status": dict(Counter(r["status"] for r in episodes)),
           "terminations": dict(Counter(r.get("termination", "error") for r in episodes))}
    if task_field:
        out["tasks"] = {str(t): oracle_summary([r for r in episodes if r["task"] == t])
                        for t in sorted({r["task"] for r in episodes})}
        out["invalid_initial_relations"] = [
            {"task": r["task"], "seed": r["seed"],
             "objects": [name for name, value in r["initial_relations"].items() if not value]}
            for r in episodes if r["variant"] == 0 and not all(r.get("initial_relations", {}).values())]
    return out


def s2_summary(records):
    gen = [r for r in records if r.get("record_type") == "generation"]
    counts = {}
    for arm in ("G", "G+"):
        group = [r for r in gen if r["arm"] == arm]
        counts[arm] = {"n": len(group), "categories": dict(Counter(review(r)["category"] for r in group)),
                       "placement": dict(Counter(review(r)["placement"] for r in group)),
                       "target": dict(Counter(review(r)["target"] for r in group)),
                       "model_seconds": sum(r["model_seconds"] for r in group)}
    calls = [t for r in gen for t in r["tools"]]
    return {"generations": len(gen), "distinct_historical_images": len({r["image_sha256"] for r in gen}),
            "arms": counts, "tool_attempts": len(calls),
            "valid_lookups": sum(not t.get("error") and t.get("kind") != "submission" for t in calls),
            "submissions": sum(t.get("kind") == "submission" for t in calls),
            "invalid_calls": sum(bool(t.get("error")) for t in calls),
            "input_tokens": sum(v["input_tokens"] for r in gen for v in r["generated"]),
            "output_tokens": sum(v["output_tokens"] for r in gen for v in r["generated"]),
            "median_model_seconds": statistics.median(r["model_seconds"] for r in gen),
            "scope": "Post hoc text review of repeated historical images, not physical success."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    root = Path(a.runs)
    prefix = "g03_20261218_"
    smoke = root / (prefix + "cpu_physics_smoke_004.jsonl")
    oracle = [root / (prefix + "cpu_oracle_%03d.jsonl" % i) for i in range(1, 5)]
    matrix = root / (prefix + "cpu_oracle_matrix_001.jsonl")
    relation = root / (prefix + "cpu_relation_audit_002.json")
    s2 = root / (prefix + "172225_s2_extended_pilot.jsonl")
    smoke_rows = [r for r in rows(smoke) if r.get("type") == "smoke"]
    relation_row = json.loads(relation.read_text(encoding="utf-8-sig"))
    matrix_rows = rows(matrix)
    matches = [r for r in matrix_rows if r.get("task") == 6 and r.get("seed") == 3300331]
    result = {
        "scope": "CPU procedural privileged diagnostics and post hoc S2 language audit only.",
        "smoke": {"episodes": len(smoke_rows),
                  "positions_and_eef_match": sum(r.get("positions_match") and r.get("eef_match")
                                                  for r in smoke_rows),
                  "both_goals_initially_false": sum(r.get("goals_initially_false") is True
                                                    for r in smoke_rows)},
        "oracle_versions": {str(i): oracle_summary(rows(path)) for i, path in enumerate(oracle, 1)},
        "oracle_v4_by_seed_role": {
            role: oracle_summary([r for r in rows(oracle[3]) if r.get("seed") in seeds])
            for role, seeds in (("reused", (3300311, 3300312, 3300313)),
                                ("new_procedural", (3300321, 3300322, 3300323)))},
        "matrix": oracle_summary(matrix_rows, task_field=True),
        "relation_audit": {"native_on": relation_row["native_on"],
                           "region_under": relation_row["region_under"],
                           "state_hash_matches_matrix": all(r["initial_state_sha256"] ==
                             relation_row["initial_state_sha256"] for r in matches) and bool(matches)},
        "s2": s2_summary(rows(s2)),
        "sha256": {p.name: sha256(p) for p in [smoke, *oracle, matrix, relation, s2]},
    }
    with Path(a.output).open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
