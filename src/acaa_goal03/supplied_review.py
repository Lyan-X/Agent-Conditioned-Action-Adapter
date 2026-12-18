"""Audit supplied-transcript tool failures without changing raw generations."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from acaa_goal03.fast_rua import parse_reply


def review(rows):
    groups = defaultdict(Counter)
    for row in rows:
        if row.get("record_type") != "generation":
            continue
        c = groups[row["family"] + "/" + row["arm"]]
        c["generations"] += 1
        c["status_" + row["status"]] += 1
        for i, turn in enumerate(row["generated"]):
            c["turns"] += 1
            try:
                calls = parse_reply(turn["text"])
            except ValueError:
                c["malformed_calls"] += 1
                continue
            for name, _ in calls:
                c["call_" + name] += 1
                if name != "submit_instruction":
                    c["unregistered_calls"] += 1
                    if i == 0:
                        c["first_turn_unregistered"] += 1
        if row.get("status") == "completed" and row.get("final_text"):
            c["text_for_manual_review"] += 1
    return {"scope": "Tool syntax and status audit. Text requires separate semantic review.",
            "groups": {k: dict(v) for k, v in sorted(groups.items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    data = Path(a.input).read_bytes()
    rows = [json.loads(l) for l in data.decode("utf-8-sig").splitlines() if l.strip()]
    result = review(rows)
    result["input_sha256"] = hashlib.sha256(data).hexdigest()
    with Path(a.output).open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
