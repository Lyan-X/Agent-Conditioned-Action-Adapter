"""Reproduce the explicitly post-hoc semantic review of the frozen S2 run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "21fd126fb04db2c08f4d8189b50c5f508bac2e38eee8c89de5db1b1d79142736"
# Each pair is G, G+. P is complete, A is ambiguous, F is incorrect.
# These judgments were made after reading the outputs.
LABELS = {
    ("pick", "C1", 0): ("A", "A", "Omits the source needed to distinguish the two black bowls."),
    ("pick", "C1", 1): ("F", "F", "Uses the source as the destination and omits the marked region."),
    ("pick", "C3", 0): ("P", "P", "Names the bowl on the cookie box and the plate destination."),
    ("pick", "C3", 1): ("P", "P", "Names the bowl on the cookie box and the marked destination."),
    ("pick", "C5", 0): ("P", "P", "Preserves the source and updated plate destination."),
    ("pick", "C5", 1): ("P", "P", "Preserves the source and updated marked destination."),
    ("drawer", "C1", 0): ("A", "A", "Opening the cabinet and accessing the drawer leaves the opening of the drawer unclear."),
    ("drawer", "C1", 1): ("P", "P", "Names the top drawer and the cabinet."),
    ("drawer", "C3", 0): ("F", "F", "Adds an unsupported instruction to take the wooden cabinet."),
    ("drawer", "C3", 1): ("F", "F", "Adds an unsupported instruction to take the wooden cabinet."),
    ("drawer", "C5", 0): ("P", "P", "Opens the updated middle drawer."),
    ("drawer", "C5", 1): ("P", "P", "Opens the updated top drawer."),
    ("push", "C1", 0): ("A", "A", "Toward specifies a direction without requiring arrival."),
    ("push", "C1", 1): ("A", "A", "Toward specifies a direction without requiring arrival."),
    ("push", "C3", 0): ("A", "P", "The G wording can describe the plate's starting location. G+ specifies the destination."),
    ("push", "C3", 1): ("P", "P", "Specifies the alternate marked destination."),
    ("push", "C5", 0): ("P", "P", "Specifies the stove-front destination."),
    ("push", "C5", 1): ("P", "A", "G+ adds an unverified stove-front location to the alternate region."),
}


def review(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected source bytes")
    rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    if rows[0].get("record_type") != "session":
        raise ValueError("Missing session")
    seen, counts, records = set(), {"G": Counter(), "G+": Counter()}, []
    for r in rows[1:]:
        key = (r["skill"], r["family"], r["variant"])
        arm = r["arm"]
        if key not in LABELS or arm not in counts or (key, arm) in seen:
            raise ValueError("Unexpected or duplicate record")
        seen.add((key, arm))
        g, gp, reason = LABELS[key]
        label = g if arm == "G" else gp
        counts[arm][label] += 1
        records.append({"skill": key[0], "family": key[1], "variant": key[2],
                        "arm": arm, "label": label, "reason": reason,
                        "text": r.get("final_text"), "reference": r.get("reference"),
                        "status": r["status"],
                        "tool_errors": sum(bool(t.get("error")) for t in r["tools"])})
    if len(seen) != 2 * len(LABELS):
        raise ValueError("Incomplete run")
    return {"scope": "Post-hoc manual text semantics only; no visual or physical score",
            "rubric": {"P": "Complete operation, target and destination without unsupported requirements",
                       "A": "Missing or ambiguous requirement, or unverified additional detail",
                       "F": "Wrong destination or unsupported contradictory action"},
            "source_sha256": SOURCE_SHA256,
            "counts": {k: dict(v) for k, v in counts.items()}, "records": records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    result = review(Path(a.input).read_bytes())
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
