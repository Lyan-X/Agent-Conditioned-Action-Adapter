"""Recompute the complete fixed S2 ID-remapping pilot without model access."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .fast_rua import MODEL_REVISION, MODEL_SHA256
from .skill_contexts import SPECS, make_skill_case, reference
from .skill_s2_id_grid import SEEDS, linked_trace


def review(raw, protocol):
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty run")
    session = rows[0]
    if (session.get("record_type") != "session" or session.get("model_revision") != MODEL_REVISION
            or session.get("model_sha256") != MODEL_SHA256 or session.get("seeds") != list(SEEDS)
            or session.get("image_sha256") != protocol["image_sha256"]):
        raise ValueError("Unexpected session")
    expected = {(seed, skill, variant, arm) for seed in SEEDS for skill in SPECS
                for variant in (0, 1) for arm in ("G", "G+")}
    seen, records = set(), []
    counts = defaultdict(Counter)
    for row in rows[1:]:
        key = (row["context_seed"], row["skill"], row["variant"], row["arm"])
        if key not in expected or key in seen or row.get("record_type") != "generation":
            raise ValueError("Unexpected or duplicate cell")
        seed, skill, variant, arm = key
        if row.get("image_sha256") != protocol["image_sha256"][skill]:
            raise ValueError("Image mismatch")
        case = make_skill_case(skill, "C3", variant, seed=seed)
        if row["case"] != case.key or row["reference"] != reference(skill, variant):
            raise ValueError("Case mismatch")
        linked = linked_trace(row, case)
        if row.get("linked_trace") != linked:
            raise ValueError("Stored trace result differs")
        seen.add(key)
        errors = sum(bool(t.get("error")) for t in row["tools"])
        for group in ("all/" + arm, skill + "/" + arm, str(seed) + "/" + arm):
            c = counts[group]
            c["attempts"] += 1
            c["completed"] += row["status"] == "completed"
            c["linked"] += linked
            c["tool_errors"] += errors
        records.append({"key": list(key), "status": row["status"], "linked": linked,
                        "tool_errors": errors, "text": row.get("final_text"),
                        "reference": row["reference"], "model_seconds": row["model_seconds"],
                        "tool_seconds": row["tool_seconds"]})
    return {"scope": "Fixed-frame C3 ID remapping; repeated physical scenes. No S1 outcomes.",
            "source_sha256": hashlib.sha256(raw).hexdigest(), "expected": len(expected),
            "observed": len(seen), "complete": seen == expected,
            "missing": [list(x) for x in sorted(expected - seen)],
            "counts": {k: dict(v) for k, v in sorted(counts.items())}, "records": records}


def main():
    p = argparse.ArgumentParser()
    for name in ("input", "protocol", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = review(Path(a.input).read_bytes(), json.loads(Path(a.protocol).read_text(encoding="utf-8")))
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
