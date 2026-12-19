"""Recompute integrity and descriptive language diagnostics from a retained run."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03.benchmark import baseline_text, semantic_check, structured_trace
from acaa_goal03.libero_cases import make_case
from acaa_goal03.procedural_language_s2 import tool_screen


def sha(data):
    return hashlib.sha256(data).hexdigest()


def has_plate_destination(text):
    # A conservative screen for the final placement phrase, not a semantic judgment.
    if re.search(r"\b(?:next|close|closer|near|nearer|farther|further)\s+to\s+(?:the\s+)?plate\b", text.lower()):
        return bool(re.search(r"\b(?:onto|into)\s+(?:the\s+)?plate[.!]?\s*$", text.lower()))
    return bool(re.search(r"\b(?:onto|to|into|on|in)\s+(?:the\s+)?plate[.!]?\s*$", text.lower()))


def analyze(path, protocol_path):
    raw, protocol_raw = path.read_bytes(), protocol_path.read_bytes()
    plan = json.loads(protocol_raw)
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if not rows or rows[0].get("record_type") != "session":
        raise ValueError("Missing session")
    session = rows[0]
    if session["protocol_sha256"] != sha(protocol_raw) or session["model_sha256"] != plan["model_sha256"]:
        raise ValueError("Session identity mismatch")
    manifest = session["input_manifest"]
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if sha(canonical) != session["input_manifest_sha256"]:
        raise ValueError("Input manifest mismatch")
    if (manifest["capture_sha256"], manifest["diagnosis_sha256"]) != (plan["capture_sha256"], plan["diagnosis_sha256"]):
        raise ValueError("Evidence mismatch")
    records = {r["layout"]: r for r in manifest["records"]}
    if [r["task"] for r in manifest["records"]] != plan["tasks"]:
        raise ValueError("Layout list mismatch")
    controls, generations = {}, {}
    for row in rows[1:]:
        layout = records[row["layout"]]
        if row["image_sha256"] != layout["image_sha256"] or row["physical_pair_valid"] != layout["physical_pair_valid"]:
            raise ValueError("Row provenance mismatch")
        case = replace(make_case(layout["task"], layout["seed"], row["family"], row["variant"]), layout=row["layout"])
        if row["case"] != case.key:
            raise ValueError("Case mismatch")
        target, destination, trace = structured_trace(case)
        if row["record_type"] == "control":
            if case.key in controls or row["legal_lookups"] != trace:
                raise ValueError("Duplicate or inconsistent control")
            if row["texts"] != {arm: baseline_text(case, arm) for arm in ("U", "F", "T", "C")}:
                raise ValueError("Control text mismatch")
            controls[case.key] = row
        elif row["record_type"] == "generation":
            key = (case.key, row["arm"])
            if key in generations or (row["reference_target"], row["reference_destination"]) != (target, destination):
                raise ValueError("Duplicate or inconsistent generation")
            if row["clean_canonical_tool_trace"] != tool_screen(row, case):
                raise ValueError("Tool screen mismatch")
            expected_screen = semantic_check(row["final_text"], case) if row["final_text"] else {"status": "review"}
            if row["semantic_screen"] != expected_screen:
                raise ValueError("Lexical screen mismatch")
            generations[key] = row
        else:
            raise ValueError("Unknown record type")
    expected = {replace(make_case(r["task"], r["seed"], family, variant), layout=r["layout"]).key
                for r in manifest["records"] for family in plan["families"] for variant in (0, 1)}
    if set(controls) != expected or set(generations) != {(k, a) for k in expected for a in plan["arms"]}:
        raise ValueError("Incomplete or unexpected run")
    groups = []
    for family in ["all"] + plan["families"]:
        for arm in plan["arms"]:
            subset = [r for r in generations.values() if r["arm"] == arm and (family == "all" or r["family"] == family)]
            groups.append({"family": family, "arm": arm, "n": len(subset),
                "status_counts": dict(Counter(r["status"] for r in subset)),
                "canonical_tool_trace": sum(r["clean_canonical_tool_trace"] for r in subset),
                "literal_target": sum(r["reference_target"].lower() in r["final_text"].lower() for r in subset),
                "explicit_plate_destination": sum(has_plate_destination(r["final_text"]) for r in subset),
                "model_seconds_total": sum(r["model_seconds"] for r in subset),
                "model_seconds_median": statistics.median(r["model_seconds"] for r in subset),
                "tool_seconds_total": sum(r["tool_seconds"] for r in subset)})
    paired = []
    for family in plan["families"]:
        pairs = [(generations[k, "G"], generations[k, "G+"]) for k in sorted(expected)
                 if controls[k]["family"] == family]
        counts = Counter((int(a["clean_canonical_tool_trace"]), int(b["clean_canonical_tool_trace"])) for a, b in pairs)
        paired.append({"family": family, "n": len(pairs),
                       "canonical_G_Gplus": {str(k): v for k, v in sorted(counts.items())}})
    return {"run_sha256": sha(raw), "protocol_sha256": sha(protocol_raw), "scope": session["scope"],
            "physical_pair_valid": [r["physical_pair_valid"] for r in manifest["records"]],
            "independent_layouts": len(records), "generation_count": len(generations),
            "control_count": len(controls), "model_load_seconds": session["load_seconds"],
            "groups": groups, "paired_tool_trace": paired,
            "limits": "Descriptive language-only diagnostics. Literal screens require semantic review. No S1 rollouts or physical success estimates."}


def main():
    p = argparse.ArgumentParser()
    for name in ("run", "protocol", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    result = analyze(a.run, a.protocol)
    with a.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print("Verified", result["generation_count"], "generations", result["control_count"], "controls")


if __name__ == "__main__":
    main()
