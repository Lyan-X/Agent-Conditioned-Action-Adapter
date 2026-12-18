"""Recompute tool and text-generation counts from the unedited pilot JSONL."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics


def analyze(rows):
    sessions = [r for r in rows if r["record_type"] == "session"]
    generations = [r for r in rows if r["record_type"] == "generation"]
    keys = [(r["case"], r["arm"]) for r in generations]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate case and arm")
    groups = defaultdict(list)
    for r in generations:
        groups[r["family"] + "/" + r["arm"]].append(r)
    return {"sessions": len(sessions), "generations": len(generations),
            "groups": {k: {
                "n": len(v), "status": dict(Counter(r["status"] for r in v)),
                "screen": dict(Counter(r["semantic_screen"]["status"] for r in v)),
                "tool_attempts": sum(len(r["tools"]) for r in v),
                "valid_tool_returns": sum(not t.get("error") for r in v for t in r["tools"]),
                "median_model_seconds": statistics.median(r["model_seconds"] for r in v),
            } for k, v in sorted(groups.items())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rows = [json.loads(s) for s in Path(a.input).read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    with Path(a.output).open("x", encoding="utf-8") as out:
        json.dump(analyze(rows), out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
