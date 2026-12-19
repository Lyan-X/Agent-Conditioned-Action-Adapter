"""Post-hoc semantic review of the fixed one-pass constraint outputs."""
import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03.context_suite import make_pair, resolve
from acaa_goal03.context_constraint_s2 import NUMBER, UNIT, normalized


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    if ROOT not in out.parents or out.exists():
        p.error("A new output in the project is required")
    rows = [json.loads(line) for line in a.run.read_text(encoding="utf8").splitlines() if line.strip()]
    results, seen = [], set()
    for row in rows:
        if row.get("record_type") != "generation":
            continue
        key = tuple(row["key"])
        if key in seen:
            raise ValueError("Duplicate result")
        seen.add(key)
        family, seed, variant = key
        fixture = next(c for c in make_pair(family, seed) if c["variant"] == variant)
        goal, _ = resolve(fixture)
        text = row["text"]
        required = [Decimal(str(v)) for v in (goal.height or goal.avoid_xy)]
        actual = [Decimal(v) for v in NUMBER.findall(text)]
        words = normalized(text)
        explicit_axes = bool(re.search(r"\bx(?:[_ -]?(?:min|max|minimum|maximum))\b", text, re.I) and
                             re.search(r"\by(?:[_ -]?(?:min|max|minimum|maximum))\b", text, re.I))
        interval = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
        checks = {"target": normalized(goal.target) in words, "destination": normalized(goal.destination) in words,
                  "meter_unit": bool(UNIT.search(text)), "numeric_sequence_matches": actual == required,
                  "explicit_xy_axis_labels": explicit_axes,
                  "explicit_height_interval": bool(interval and [Decimal(v) for v in interval.groups()] == required)
                    if family == "C7" else None}
        results.append({"key": list(key), "status": row["status"], "checks": checks})
    summary = {}
    for family in ("C7", "C8"):
        group = [r for r in results if r["key"][0] == family]
        summary[family] = {"observed": len(group)}
        for key in ("target", "destination", "meter_unit", "numeric_sequence_matches",
                    "explicit_xy_axis_labels", "explicit_height_interval"):
            summary[family][key] = sum(r["checks"][key] is True for r in group)
    report = {"scope": "Post-hoc lexical and numeric-order audit. Explicit axis labels are required for unambiguous rectangle wording.",
              "run_sha256": hashlib.sha256(a.run.read_bytes()).hexdigest(), "summary": summary, "cases": results,
              "limitations": ["Numeric order alone does not establish axis assignment in natural language",
                              "This is not a robot execution or semantic equivalence test"]}
    with out.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True); f.write("\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
