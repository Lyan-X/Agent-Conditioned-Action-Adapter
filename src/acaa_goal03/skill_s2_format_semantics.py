"""Post-hoc semantic review of the recorded format-hint intervention."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .skill_contexts import make_skill_case
from .skill_s2_format_review import compare
from .skill_s2_id_semantics import semantic_review
from .skill_s2_id_grid import linked_trace

FORMAT_SHA256 = "0518b49a94eb0230bdd1ca72ba79fccb111c14f7adfb9730f0279fd555585866"
# Labels were assigned after inspecting the outputs. The pick scene has two black bowls.
LABELS = {
    ("pick", 0, "Place the black bowl on the plate."):
        ("A", "The source bowl is ambiguous between the two black bowls."),
    ("pick", 1, "Place the black bowl on the cookie box."):
        ("F", "The cookie box is the source location, not the requested destination."),
    ("drawer", 0, "Open the middle drawer of the wooden cabinet."):
        ("P", "Names the requested middle drawer."),
    ("drawer", 1, "Open the top drawer of the wooden cabinet."):
        ("P", "Names the requested top drawer."),
    ("push", 0, "Push the plate toward the region in front of the stove."):
        ("P", "Names the plate and stove-front destination, using the prior rubric."),
    ("push", 1, "Push the plate to the alternate marked region."):
        ("P", "Names the plate and alternate destination, using the prior rubric."),
}


def semantic_format_review(base_raw, format_raw, protocol):
    if hashlib.sha256(format_raw).hexdigest() != FORMAT_SHA256:
        raise ValueError("Unexpected format source bytes")
    comparison = compare(base_raw, format_raw, protocol)
    baseline = semantic_review(base_raw, protocol)
    prior = {tuple(r["key"]): r for r in baseline["records"]}
    rows = [json.loads(s) for s in format_raw.decode("utf-8-sig").splitlines() if s.strip()][1:]
    counts, transitions = defaultdict(Counter), defaultdict(Counter)
    annotated = []
    for row in rows:
        seed, skill, variant, arm = (row[k] for k in ("context_seed", "skill", "variant", "arm"))
        key = (skill, variant, row.get("final_text"))
        if key not in LABELS:
            raise ValueError("Unreviewed output")
        label, reason = LABELS[key]
        case = make_skill_case(skill, "C3", variant, seed=seed)
        strict = row["linked_trace"]
        recovered = linked_trace(dict(row, tools=[t for t in row["tools"] if not t.get("error")]), case)
        old = prior[(seed, skill, variant, arm)]
        for group in ("all/" + arm, skill + "/" + arm):
            c = counts[group]
            c["attempts"] += 1
            c[label] += 1
            c["strict_linked"] += strict
            c["recovered_linked"] += recovered
            c["complete_and_strict_linked"] += label == "P" and strict
            c["tool_errors"] += sum(bool(t.get("error")) for t in row["tools"])
            transitions[group]["semantic/" + old["label"] + "->" + label] += 1
            transitions[group]["strict/" + str(old["strict_linked"]) + "->" + str(strict)] += 1
        annotated.append({"key": [seed, skill, variant, arm], "label": label, "reason": reason,
                          "strict_linked": strict, "recovered_linked": recovered})
    return {"scope": comparison["scope"], "source_sha256": FORMAT_SHA256,
            "rubric": "Post-hoc P complete, A ambiguous, F incorrect",
            "counts": {k: dict(v) for k, v in sorted(counts.items())},
            "paired_transitions": {k: dict(v) for k, v in sorted(transitions.items())},
            "records": annotated}


def main():
    p = argparse.ArgumentParser()
    for name in ("baseline", "format", "protocol", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = semantic_format_review(Path(a.baseline).read_bytes(), Path(a.format).read_bytes(),
                                    json.loads(Path(a.protocol).read_text(encoding="utf8")))
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
