"""Recompute the registered numeric-constraint language screen from a raw run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03.context_constraint_s2 import ARMS, FAMILIES, lexical_screen, messages_for
from acaa_goal03.context_runtime import canonical_json_hash
from acaa_goal03.context_suite import DEV_SEEDS, build, make_pair
from acaa_goal03 import fast_rua

PROTOCOL = ROOT / "research/goal03_language/CONSTRAINT_S2_PROTOCOL_V3.json"
METRICS = ("completed", "target_mention", "destination_mention", "all_numbers_present",
           "meter_unit_present", "canonical_tools", "joint_lexical")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def analyze(rows, protocol_raw):
    protocol = json.loads(protocol_raw)
    if not rows or rows[0].get("record_type") != "session":
        raise ValueError("Missing session")
    session = rows[0]
    required = {"protocol_sha256": sha(protocol_raw), "model_revision": fast_rua.MODEL_REVISION,
                "model_sha256": fast_rua.MODEL_SHA256, "fixture_sha256": canonical_json_hash(build()),
                "dtype": "bfloat16", "decoding": "greedy", "python_write_guard": True}
    if any(session.get(k) != v for k, v in required.items()):
        raise ValueError("Session identity mismatch")
    if (protocol["families"] != list(FAMILIES) or protocol["seeds"] != list(DEV_SEEDS) or
            protocol["arms"] != list(ARMS) or protocol["variants"] != [0, 1]):
        raise ValueError("Protocol scope mismatch")
    indexed = {}
    for row in rows[1:]:
        if row.get("record_type") != "generation":
            raise ValueError("Unexpected record")
        key = (row.get("seed"), row.get("family"), row.get("variant"), row.get("arm"))
        if key in indexed:
            raise ValueError("Duplicate generation")
        indexed[key] = row
    cases = {(seed, family, c["variant"]): c for seed in DEV_SEEDS for family in FAMILIES
             for c in make_pair(family, seed)}
    expected = {key + (arm,) for key in cases for arm in ARMS}
    if set(indexed) != expected:
        raise ValueError("Missing or unexpected generation")
    screens = {}
    for key, row in indexed.items():
        case = cases[key[:3]]
        if (row.get("case_sha256") != canonical_json_hash(case) or
                row.get("prompt_sha256") != canonical_json_hash(messages_for(case, key[3]))):
            raise ValueError("Case or prompt identity mismatch")
        check = lexical_screen(case, row)
        if row.get("lexical_screen") != check:
            raise ValueError("Stored lexical screen differs")
        screens[key] = check
    groups = {}
    for family in FAMILIES:
        keys = [(seed, family, v) for seed in DEV_SEEDS for v in (0, 1)]
        arms = {arm: {m: sum(screens[k + (arm,)][m] for k in keys) for m in METRICS} for arm in ARMS}
        paired = {}
        for metric in METRICS:
            counts = {"both": 0, "G+_only": 0, "G++_only": 0, "neither": 0}
            for key in keys:
                a, b = (screens[key + (arm,)][metric] for arm in ARMS)
                counts["both" if a and b else "G+_only" if a else "G++_only" if b else "neither"] += 1
            paired[metric] = counts
        groups[family] = {"pairs": len(keys), "arms": arms, "paired": paired}
    return {"scope": "exploratory_symbolic_text_only", "protocol_sha256": sha(protocol_raw),
            "generations": len(indexed), "groups": groups,
            "load_seconds": session.get("load_seconds"),
            "model_seconds": sum(r.get("model_seconds", 0) for r in indexed.values()),
            "cases": [{"seed": k[0], "family": k[1], "variant": k[2], "arm": k[3], "checks": screens[k]}
                      for k in sorted(screens)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--output", required=True)
    a = p.parse_args()
    raw = Path(a.run).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    result = analyze(rows, PROTOCOL.read_bytes())
    result["raw_sha256"] = sha(raw)
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(result["groups"], sort_keys=True))


if __name__ == "__main__":
    main()
