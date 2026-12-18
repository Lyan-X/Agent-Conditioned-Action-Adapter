"""Post-hoc failure breakdown for the fixed paired context development run."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.paired_context_report import clean_trace, label_key, read_rows

# Manual text-level tags, keyed by the unique reviewed hash prefix.
TAGS = {
    "1955f01f": ("wrong_destination",),
    "336cb6ec": (),
    "571bf67d": ("unverified_detail",),
    "58fcb19b": (),
    "5ad87f6e": ("wrong_target", "missing_destination"),
    "5d3b3938": ("wrong_destination",),
    "6133971b": ("wrong_target", "missing_destination"),
    "86086387": (),
    "87879c2e": (),
    "881652f7": ("wrong_target", "missing_destination"),
    "b5e41be6": ("wrong_target", "missing_destination"),
    "be98ccf4": ("wrong_destination",),
    "bedc556e": ("wrong_target", "missing_destination"),
    "ce4c6c01": (),
    "d21b7200": ("wrong_target", "missing_destination"),
    "eed48965": (),
    "f9b249f8": ("unverified_detail",),
    "fb3504ee": (),
    "fe92e4c2": (),
}


def dependency_clean(row, expected):
    """Allow independent product and destination lookups in either order."""
    if clean_trace(row, expected):
        return True
    if len(expected) != 3:
        return False
    return clean_trace(row, [expected[0], expected[2], expected[1]])


def audit(s2, label_path):
    raw = s2.read_bytes()
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    if labels["source_sha256"] != sha(raw):
        raise ValueError("Review source mismatch")
    keys = labels["items"]
    if {k[:8] for k in keys} != set(TAGS) or len(keys) != len(TAGS):
        raise ValueError("Unexpected text review set")
    counts, groups, transitions = defaultdict(Counter), defaultdict(Counter), Counter()
    outcomes = {}
    for row in read_rows(s2)[1:]:
        skill, seed, family, variant, arm = (row[k] for k in ("skill", "seed", "family", "variant", "arm"))
        key = skill, seed, family, variant, arm
        if key in outcomes:
            raise ValueError("Duplicate generation")
        _, _, expected = context_fixture(skill, family, variant, seed)
        label_id = label_key(row)
        label = keys[label_id]["label"]
        tags = TAGS[label_id[:8]]
        strict = clean_trace(row, expected)
        dependency = dependency_clean(row, expected)
        outcomes[key] = (label == "P", strict, dependency)
        for group in (counts[arm], groups[skill, family, arm]):
            group["n"] += 1
            group["status:" + row["status"]] += 1
            group["semantic:" + label] += 1
            group["strict_clean"] += strict
            group["dependency_clean"] += dependency
            group["P_and_dependency_clean"] += label == "P" and dependency
            for tag in tags:
                group["tag:" + tag] += 1
            for tool in row["tools"]:
                if tool.get("error"):
                    group["tool_error:" + str(tool["error"])] += 1
    expected_keys = {(s, n, f, v, a) for s in SKILLS for n in SEEDS for f in FAMILIES
                     for v in (0, 1) for a in ("G", "G+")}
    if set(outcomes) != expected_keys:
        raise ValueError("Incomplete generation matrix")
    paired = {}
    for arm in ("G", "G+"):
        paired[arm] = {"pairs": len(SKILLS)*len(SEEDS)*len(FAMILIES)}
        for name, predicate in (("semantic_P", lambda x: x[0]),
                                ("P_and_strict", lambda x: x[0] and x[1]),
                                ("P_and_dependency", lambda x: x[0] and x[2])):
            paired[arm][name] = sum(all(predicate(outcomes[s, n, f, v, arm]) for v in (0, 1))
                                    for s in SKILLS for n in SEEDS for f in FAMILIES)
    for s in SKILLS:
        for n in SEEDS:
            for f in FAMILIES:
                for v in (0, 1):
                    a, b = (outcomes[s, n, f, v, arm] for arm in ("G", "G+"))
                    transitions["G_P=" + str(a[0]) + ",G+_P=" + str(b[0])] += 1
    return {"scope": "Post-hoc diagnostic. Text tags may overlap. No S1 execution.",
            "s2_sha256": sha(raw), "labels_sha256": sha(label_path.read_bytes()),
            "counts": {k: dict(v) for k, v in counts.items()},
            "groups": {"/".join(k): dict(v) for k, v in groups.items()},
            "paired": paired, "transitions": dict(transitions),
            "dependency_rule": "Order lookup first, then product and destination in either order. No errors or extra calls, with accepted submission.",
            "T_semantic_reference": {"cases": len(SKILLS)*len(SEEDS)*len(FAMILIES)*2,
                                      "note": "Fixture-derived fields checked against reference by construction."}}


def main():
    p = argparse.ArgumentParser()
    for name in ("s2", "labels", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = audit(Path(a.s2), Path(a.labels))
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, sort_keys=True, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
