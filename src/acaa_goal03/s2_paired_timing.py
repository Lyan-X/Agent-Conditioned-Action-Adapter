"""Summarize recorded S2 timing without estimating unmeasured S1 latency."""
import argparse
import json
from pathlib import Path
import statistics

from acaa_goal03.paired_context_common import SEEDS, sha
from acaa_goal03.paired_context_report import read_rows


def distribution(values):
    values = sorted(values)
    if not values:
        raise ValueError("Empty timing sample")
    index = .95 * (len(values) - 1)
    lo, hi = int(index), min(int(index) + 1, len(values) - 1)
    p95 = values[lo] + (values[hi] - values[lo]) * (index - lo)
    return {"n": len(values), "sum": sum(values), "median": statistics.median(values), "p95": p95}


def summarize(short_path, full_path):
    short, full = read_rows(short_path), read_rows(full_path)
    conditions = {"short_all": short[1:], "short_matched": [r for r in short[1:] if r["seed"] in SEEDS[:2]],
                  "complete_matched": full[1:]}
    groups = {}
    for condition, rows in conditions.items():
        groups[condition] = {}
        for arm in ("G", "G+"):
            selected = [r for r in rows if r["arm"] == arm]
            groups[condition][arm] = {name: distribution([r[name] for r in selected])
                                      for name in ("model_seconds", "tool_seconds")}
    return {"scope": "Seconds. Model generation and local tool dispatch only, without total wall time or S1.",
            "short_sha256": sha(short_path.read_bytes()), "complete_sha256": sha(full_path.read_bytes()),
            "load_seconds": {"short": short[0]["load_seconds"], "complete": full[0]["load_seconds"]},
            "groups": groups}


def main():
    p = argparse.ArgumentParser()
    for name in ("short", "complete", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = summarize(Path(a.short), Path(a.complete))
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
