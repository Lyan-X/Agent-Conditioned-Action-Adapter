"""Post-hoc review of the fixed visual S2 run and matched text-only outputs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from acaa_goal03.skill_s2_review import review as review_text

SOURCE_SHA256 = "cbbdb512eb644d86f9dd15d8bf63cf63a48e4d7b146728e14c57f3d65f39825c"
# G and G+ labels, assigned after reviewing every output.
LABELS = {
    ("pick", "C1", 0): ("P", "P", "Complete source and plate destination."),
    ("pick", "C1", 1): ("P", "F", "G names the source and marked region; G+ uses the source as destination."),
    ("pick", "C3", 0): ("P", "P", "Complete source and plate destination."),
    ("pick", "C3", 1): ("F", "A", "G uses the cookie box as destination; G+ omits the source distinction."),
    ("pick", "C5", 0): ("P", "P", "Complete updated source and plate destination."),
    ("pick", "C5", 1): ("F", "F", "Retains the old plate destination."),
    ("drawer", "C1", 0): ("P", "P", "Opens the middle drawer of the cabinet."),
    ("drawer", "C1", 1): ("P", "P", "Opens the top drawer of the cabinet."),
    ("drawer", "C3", 0): ("P", "P", "Opens the middle drawer of the cabinet."),
    ("drawer", "C3", 1): ("P", "P", "Opens the top drawer of the cabinet."),
    ("drawer", "C5", 0): ("P", "P", "Opens the updated middle drawer."),
    ("drawer", "C5", 1): ("P", "P", "Opens the updated top drawer."),
    ("push", "C1", 0): ("F", "F", "Selects the bottle in place of the plate."),
    ("push", "C1", 1): ("F", "F", "Selects the bottle in place of the plate."),
    ("push", "C3", 0): ("P", "P", "Names the plate and stove-front destination."),
    ("push", "C3", 1): ("P", "P", "Names the plate and alternate marked destination."),
    ("push", "C5", 0): ("A", "P", "G gives a direction and an unverified burner alignment; G+ specifies the destination."),
    ("push", "C5", 1): ("F", "F", "Retains the stove-front destination in place of the alternate region."),
}


def clean_trace(row):
    tools = row["tools"]
    if row["status"] != "completed" or any(t.get("error") for t in tools):
        return False
    calls = [t["name"] for t in tools if t.get("kind") != "submission"]
    expected = {"C1": ["lookup_order"], "C3": ["lookup_order", "lookup_product", "lookup_destination"],
                "C5": []}[row["family"]]
    return calls == expected


def review(raw, text_raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected visual source bytes")
    rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()]
    if rows[0].get("record_type") != "session" or not rows[0].get("image_sha256"):
        raise ValueError("Missing visual session")
    text = review_text(text_raw)
    text_labels = {(r["skill"], r["family"], r["variant"], r["arm"]): r["label"] for r in text["records"]}
    seen, records = set(), []
    counts = {a: Counter() for a in ("G", "G+")}
    transitions = {a: Counter() for a in ("G", "G+")}
    for r in rows[1:]:
        key = (r["skill"], r["family"], r["variant"])
        arm = r["arm"]
        if key not in LABELS or arm not in counts or (key, arm) in seen:
            raise ValueError("Unexpected or duplicate record")
        if r["image_sha256"] != rows[0]["image_sha256"][key[0]]:
            raise ValueError("Image mismatch")
        seen.add((key, arm))
        g, gp, reason = LABELS[key]
        label = g if arm == "G" else gp
        clean = clean_trace(r)
        previous = text_labels[key + (arm,)]
        counts[arm][label] += 1
        counts[arm]["clean_trace"] += clean
        counts[arm]["complete_and_clean"] += label == "P" and clean
        counts[arm]["tool_errors"] += sum(bool(t.get("error")) for t in r["tools"])
        transitions[arm][previous + "->" + label] += 1
        records.append({"skill": key[0], "family": key[1], "variant": key[2], "arm": arm,
                        "label": label, "reason": reason, "text_label": previous,
                        "clean_trace": clean, "text": r.get("final_text"), "reference": r.get("reference")})
    if len(seen) != 2 * len(LABELS):
        raise ValueError("Incomplete visual run")
    return {"scope": "Post-hoc text semantics and tool trace only; no S1 or physical outcomes",
            "source_sha256": SOURCE_SHA256,
            "text_source_sha256": hashlib.sha256(text_raw).hexdigest(),
            "rubric": "P complete, A ambiguous or unverified extra detail, F incorrect; same as text review",
            "clean_trace_definition": "Completed with no errors and exactly the expected ordered lookup calls",
            "counts": {a: dict(c) for a, c in counts.items()},
            "text_to_visual_transitions": {a: dict(c) for a, c in transitions.items()},
            "records": records}


def main():
    p = argparse.ArgumentParser()
    for name in ("input", "text-input", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = review(Path(a.input).read_bytes(), Path(a.text_input).read_bytes())
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
