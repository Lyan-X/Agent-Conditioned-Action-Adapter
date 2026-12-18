"""Matched text-level analysis of short and complete user instructions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.paired_context_failure_audit import dependency_clean
from acaa_goal03.paired_context_report import label_key, queue, read_rows

ROOT = Path(__file__).resolve().parents[2]
SUBSET = SEEDS[:2]


def load_inputs(original, sufficient, original_labels):
    doc = json.loads((ROOT / "research/goal03_language/SUFFICIENT_CONTEXT_PROTOCOL.json").read_text(encoding="utf-8"))
    if sha(original.read_bytes()) != doc["original_s2_sha256"]:
        raise ValueError("Original S2 source changed")
    raw = sufficient.read_bytes()
    short_rows, full_rows = read_rows(original), read_rows(sufficient)
    if full_rows[0].get("protocol_sha256") != sha((ROOT / "research/goal03_language/SUFFICIENT_CONTEXT_PROTOCOL.json").read_bytes()):
        raise ValueError("Protocol identity mismatch")
    old = json.loads(original_labels.read_text(encoding="utf-8"))
    if old["source_sha256"] != sha(original.read_bytes()):
        raise ValueError("Original semantic review mismatch")
    expected = {(s, n, f, v, a) for s in SKILLS for n in SUBSET for f in FAMILIES
                for v in (0, 1) for a in ("G", "G+")}
    def index(rows, short):
        result = {}
        for row in rows[1:]:
            key = tuple(row[k] for k in ("skill", "seed", "family", "variant", "arm"))
            if short and row["seed"] not in SUBSET:
                continue
            if key in result or key not in expected:
                raise ValueError("Unexpected or duplicate row")
            if not short and (row.get("context_condition") != "sufficient" or row.get("user_instruction") != row["reference"]):
                raise ValueError("Incorrect complete user input")
            result[key] = row
        if set(result) != expected:
            raise ValueError("Incomplete matched matrix")
        return result
    short, full = index(short_rows, True), index(full_rows, False)
    for key in expected:
        if (short[key]["image_sha256"] != full[key]["image_sha256"] or
                short[key]["reference"] != full[key]["reference"] or
                short[key]["legal_lookups"] != full[key]["legal_lookups"]):
            raise ValueError("Matched context mismatch")
    return short, full, old, sha(raw), full_rows


def new_queue(old, full_rows, full_hash):
    return {"source_sha256": full_hash, "items": {k: v for k, v in queue(full_rows).items()
                                                  if k not in old["items"]}}


def summarize(short, full, old, full_hash, extra):
    if extra["source_sha256"] != full_hash:
        raise ValueError("New semantic review mismatch")
    new_items = {label_key(r): r for r in full.values() if label_key(r) not in old["items"]}
    if set(extra["items"]) != set(new_items):
        raise ValueError("Incomplete new semantic review")
    labels = {**old["items"], **extra["items"]}
    if any(v["label"] not in ("P", "A", "F") or not v["reason"] for v in labels.values()):
        raise ValueError("Invalid semantic review")
    counts, groups, transitions = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    outcomes = {}
    for key in sorted(short):
        skill, seed, family, variant, arm = key
        for condition, row in (("short", short[key]), ("complete", full[key])):
            label = labels[label_key(row)]["label"]
            _, _, expected = context_fixture(skill, family, variant, seed)
            clean = dependency_clean(row, expected)
            outcomes[key, condition] = (label == "P", clean)
            for c in (counts[condition + "/" + arm], groups["/".join((skill, family, condition, arm))]):
                c["n"] += 1
                c["semantic:" + label] += 1
                c["dependency_clean"] += clean
                c["P_and_clean"] += label == "P" and clean
                c["tool_errors"] += sum(bool(t.get("error")) for t in row["tools"])
                c["model_seconds"] += row["model_seconds"]
        a, b = outcomes[key, "short"], outcomes[key, "complete"]
        transitions[arm]["short_P=" + str(a[0]) + ",complete_P=" + str(b[0])] += 1
    paired = {}
    for condition in ("short", "complete"):
        for arm in ("G", "G+"):
            paired[condition + "/" + arm] = sum(
                all(outcomes[(s, n, f, v, arm), condition][0] for v in (0, 1))
                for s in SKILLS for n in SUBSET for f in FAMILIES)
    return {"scope": "Exploratory matched text-level comparison. No S1 outcomes.",
            "sufficient_s2_sha256": full_hash, "counts": {k: dict(v) for k, v in counts.items()},
            "groups": {k: dict(v) for k, v in groups.items()},
            "transitions": {k: dict(v) for k, v in transitions.items()},
            "paired_P": paired, "pairs_per_condition_arm": len(SKILLS)*len(SUBSET)*len(FAMILIES),
            "U_semantic_completeness": {"short": 0, "complete": len(short)//2,
                "denominator": len(short)//2, "note": "Constructed inputs, not observed policy success."}}


def main():
    p = argparse.ArgumentParser()
    for name in ("original", "sufficient", "original-labels", "output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--queue", action="store_true")
    p.add_argument("--labels")
    a = p.parse_args()
    short, full, old, full_hash, rows = load_inputs(Path(a.original), Path(a.sufficient), Path(a.original_labels))
    if a.queue:
        result = new_queue(old, rows, full_hash)
    else:
        if not a.labels:
            p.error("New reviewed labels are required")
        extra = json.loads(Path(a.labels).read_text(encoding="utf-8"))
        result = summarize(short, full, old, full_hash, extra)
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
