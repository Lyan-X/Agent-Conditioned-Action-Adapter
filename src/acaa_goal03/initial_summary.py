"""Summarize native initial checks while separating target and other predicates."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def summarize(rows, registry):
    episodes = [r for r in rows if r.get("type") == "initial_audit"]
    groups = defaultdict(list)
    others = Counter()
    for row in episodes:
        if row["status"] != "completed":
            raise ValueError("Incomplete audit")
        targets = {v["object"] for v in registry["tasks"][str(row["task"])]["variants"]}
        checks = row["after"]
        target_checks = [r for r in checks if isinstance(r["predicate"], list)
                         and len(r["predicate"]) >= 2 and r["predicate"][1] in targets]
        valid = len(target_checks) == len(targets) and all(r["value"] and "error" not in r for r in target_checks)
        groups[row["task"], row["seed"]].append(valid)
        for result in checks:
            if not result["value"] and result not in target_checks:
                others[result["predicate"][1]] += 1
    return {"scope": "Repeated procedural states, no official initial-state files.",
            "variants": len(episodes), "reference_hash_matches": sum(r["matches_reference"] for r in episodes),
            "physical_states": len(groups),
            "states_with_valid_target_relations": sum(all(v) and len(v) == 2 for v in groups.values()),
            "before_false": sum(not q["value"] for r in episodes for q in r["before"]),
            "after_false": sum(not q["value"] for r in episodes for q in r["after"]),
            "after_other_false_by_subject": dict(others),
            "invalid_target_states": [{"task": t, "seed": s} for (t, s), v in sorted(groups.items())
                                      if len(v) != 2 or not all(v)]}


def main():
    p = argparse.ArgumentParser()
    for name in ("input", "registry", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    data = Path(a.input).read_bytes()
    rows = [json.loads(l) for l in data.decode("utf-8-sig").splitlines() if l.strip()]
    registry = json.loads(Path(a.registry).read_text(encoding="utf-8-sig"))
    result = summarize(rows, registry)
    result["input_sha256"] = hashlib.sha256(data).hexdigest()
    with Path(a.output).open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
