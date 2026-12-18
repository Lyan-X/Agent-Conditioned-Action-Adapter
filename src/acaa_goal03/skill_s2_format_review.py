"""Compare the separately labeled format-guidance intervention with the fixed pilot."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .skill_s2_id_review import review
from .skill_s2_id_semantics import SOURCE_SHA256 as BASE_SHA256


def compare(base_raw, format_raw, protocol):
    if hashlib.sha256(base_raw).hexdigest() != BASE_SHA256:
        raise ValueError("Unexpected baseline source")
    rows = [json.loads(s) for s in format_raw.decode("utf-8-sig").splitlines() if s.strip()]
    if not rows or any(r.get("condition") != "format_hint" for r in rows):
        raise ValueError("Missing format condition")
    base, fmt = review(base_raw, protocol), review(format_raw, protocol)
    if not base["complete"] or not fmt["complete"]:
        raise ValueError("Incomplete paired matrix")
    by_key = {tuple(r["key"]): r for r in base["records"]}
    transitions = defaultdict(Counter)
    counts = defaultdict(Counter)
    pairs = []
    for r in fmt["records"]:
        key = tuple(r["key"])
        b = by_key[key]
        seed, skill, variant, arm = key
        for group in ("all/" + arm, skill + "/" + arm):
            transitions[group][str(b["linked"]) + "->" + str(r["linked"])] += 1
            c = counts[group]
            c["attempts"] += 1
            c["baseline_linked"] += b["linked"]
            c["format_linked"] += r["linked"]
            c["baseline_tool_errors"] += b["tool_errors"]
            c["format_tool_errors"] += r["tool_errors"]
            c["format_completed"] += r["status"] == "completed"
        pairs.append({"key": list(key), "baseline_linked": b["linked"], "format_linked": r["linked"],
                      "baseline_text": b["text"], "format_text": r["text"], "reference": r["reference"],
                      "format_status": r["status"], "format_tool_errors": r["tool_errors"],
                      "format_model_seconds": r["model_seconds"]})
    return {"scope": "Paired, exploratory format hint on previously exposed frames and IDs. No S1 outcomes.",
            "baseline_sha256": BASE_SHA256, "format_sha256": hashlib.sha256(format_raw).hexdigest(),
            "counts": {k: dict(v) for k, v in sorted(counts.items())},
            "strict_transitions": {k: dict(v) for k, v in sorted(transitions.items())},
            "pairs": pairs}


def main():
    p = argparse.ArgumentParser()
    for name in ("baseline", "format", "protocol", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = compare(Path(a.baseline).read_bytes(), Path(a.format).read_bytes(),
                     json.loads(Path(a.protocol).read_text(encoding="utf8")))
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
