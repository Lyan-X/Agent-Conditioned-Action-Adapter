"""Post-hoc semantic review of the exact completed S2 remapping run."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .skill_s2_id_review import review
from .skill_s2_id_grid import linked_trace
from .skill_contexts import make_skill_case

SOURCE_SHA256 = "94ea8f36f9f2bcd8e39ab024ca080cfe7f2d4f90f365b61eb70719119cfe5281"
# These judgments were assigned after reading the generated outputs.
LABELS = {
    ("pick", 0, "Move the black bowl on the cookie box to the plate."):
        ("P", "Identifies the source bowl and the plate destination."),
    ("pick", 1, "Place the black bowl on the marked table region."):
        ("A", "The destination is given, but the source bowl is ambiguous."),
    ("pick", 1, "Move the black bowl on the cookie box to the marked table region."):
        ("P", "Identifies the source bowl and the updated destination."),
    ("pick", 1, "Place the black bowl on the cookie box."):
        ("F", "Uses the source location as the destination."),
    ("drawer", 0, "Open the middle drawer of the wooden cabinet."):
        ("P", "Identifies the requested middle drawer."),
    ("drawer", 1, "Open the top drawer of the wooden cabinet."):
        ("P", "Identifies the requested top drawer."),
    ("push", 0, "Move the plate to the region in front of the stove."):
        ("P", "Names the plate and stove-front destination, using the prior rubric."),
    ("push", 1, "Push the plate to the alternate marked region."):
        ("P", "Names the plate and alternate destination."),
}


def semantic_review(raw, protocol):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected source bytes for post-hoc annotations")
    checked = review(raw, protocol)
    if not checked["complete"]:
        raise ValueError("Incomplete matrix")
    rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()][1:]
    counts = defaultdict(Counter)
    annotated = []
    pairs = {}
    for row in rows:
        seed, skill, variant, arm = (row[k] for k in ("context_seed", "skill", "variant", "arm"))
        key = (skill, variant, row.get("final_text"))
        if key not in LABELS:
            raise ValueError("Unreviewed output")
        label, reason = LABELS[key]
        case = make_skill_case(skill, "C3", variant, seed=seed)
        # This supplementary measure allows recovery after an invalid call.
        valid_calls = [t for t in row["tools"] if not t.get("error")]
        recovered = linked_trace(dict(row, tools=valid_calls), case)
        strict = row["linked_trace"]
        for group in ("all/" + arm, skill + "/" + arm, str(seed) + "/" + arm):
            c = counts[group]
            c["attempts"] += 1
            c[label] += 1
            c["strict_linked"] += strict
            c["recovered_linked"] += recovered
            c["complete_and_strict_linked"] += label == "P" and strict
            c["tool_errors"] += sum(bool(t.get("error")) for t in row["tools"])
        pairs.setdefault((seed, skill, variant), {})[arm] = (label, strict)
        annotated.append({"key": [seed, skill, variant, arm], "label": label, "reason": reason,
                          "strict_linked": strict, "recovered_linked": recovered})
    transitions = Counter()
    for pair in pairs.values():
        g, gp = pair["G"], pair["G+"]
        transitions["semantic/" + g[0] + "->" + gp[0]] += 1
        transitions["strict/" + str(g[1]) + "->" + str(gp[1])] += 1
    return {"scope": "Post-hoc text labels on repeated fixed frames. No independent scene or S1 outcomes.",
            "source_sha256": SOURCE_SHA256, "rubric": "P complete, A ambiguous, F incorrect",
            "strict_linked": "Exact ordered valid lookups with correct argument propagation and no errors",
            "recovered_linked": "Correct lookup chain after removing error calls, an exploratory measure",
            "counts": {k: dict(v) for k, v in sorted(counts.items())},
            "paired_transitions": dict(transitions), "records": annotated}


def main():
    p = argparse.ArgumentParser()
    for name in ("input", "protocol", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = semantic_review(Path(a.input).read_bytes(), json.loads(Path(a.protocol).read_text(encoding="utf8")))
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
