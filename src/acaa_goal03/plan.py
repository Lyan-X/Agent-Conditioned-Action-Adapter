"""Candidate-only episode plans and deterministic text audits. No simulator access."""
import argparse
from collections import Counter
import json
from pathlib import Path

from acaa_goal03.benchmark import baseline_text, structured_trace
from acaa_goal03.libero_cases import VALIDATION, EVALUATION, make_case

ARMS = ("U", "F", "T", "G", "G+", "C")
FAMILIES = ("C1", "C3", "C5")


def cases(split):
    if split == "validation":
        candidates = VALIDATION
    elif split == "evaluation_candidate":
        candidates = EVALUATION
    else:
        raise ValueError("Unknown candidate split")
    for task, state in candidates:
        for family in FAMILIES:
            for variant in (0, 1):
                yield task, state, make_case(task, state, family, variant)


def episode_plan(split):
    return [{"split": split, "task_id": task, "state_id": state,
             "family": case.family, "layout": case.layout, "variant": case.variant, "arm": arm}
            for task, state, case in cases(split) for arm in ARMS]


def audit(split):
    counts = Counter()
    for task, state, case in cases(split):
        target, dest, trace = structured_trace(case)
        if (target, dest) != (case.expected_target, case.expected_destination):
            raise ValueError("Conditional retrieval disagrees with the symbolic goal")
        same = baseline_text(case, "F") == baseline_text(case, "T")
        counts["cases"] += 1
        counts["F_equals_T"] += int(same)
        counts["conditional_tool_calls"] += len(trace)
    rows = episode_plan(split)
    return {"split": split, "status": "symbolic_only_unvalidated",
            "planned_episodes": len(rows), "candidate_layouts": len({r["layout"] for r in rows}),
            "episodes_by_arm": dict(Counter(r["arm"] for r in rows)),
            "episodes_by_family": dict(Counter(r["family"] for r in rows)),
            "text_checks": dict(counts),
            "scope": "T uses correct scripted retrieval. No physical feasibility or VLA success is established."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=("validation", "evaluation_candidate"))
    p.add_argument("--plan", help="New JSONL file, containing keys only")
    p.add_argument("--audit", required=True, help="New summary JSON")
    a = p.parse_args()
    if a.plan:
        with Path(a.plan).open("x", encoding="utf-8") as out:
            for row in episode_plan(a.split):
                out.write(json.dumps(row, sort_keys=True) + "\n")
    with Path(a.audit).open("x", encoding="utf-8") as out:
        json.dump(audit(a.split), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
