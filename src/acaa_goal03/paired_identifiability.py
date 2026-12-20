"""Audit whether paired context tasks are identifiable from recorded VLA inputs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from acaa_goal03.paired_context_common import (
    FAMILIES, SEEDS, SKILLS, context_fixture, load_protocol, sha,
)

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("research/goal03_language")
INPUT = BASE / "runs/g03_20261219_dual_input_002.jsonl"
AUDIT = BASE / "PAIRED_DUAL_INPUT_AUDIT_002.json"
PROTOCOL = BASE / "PAIRED_DUAL_INPUT_PROTOCOL_002.json"
VISUAL_STATE = ("pixel_bfloat16_sha256", "normalized_proprio_sha256",
                "primary_raw_sha256", "wrist_raw_sha256", "proprio_raw_sha256")
MODEL_INPUT = ("text_sha256", "input_ids_sha256") + VISUAL_STATE


def same_fields(a, b, fields):
    """Compare recorded input hashes, rejecting missing fields."""
    values = tuple((a[k], b[k]) for k in fields)
    return all(x == y for x, y in values)


def summarize(root=ROOT):
    load_protocol(root)
    raw = (root / INPUT).read_bytes()
    audit = json.loads((root / AUDIT).read_text(encoding="utf-8"))
    if (sha(raw) != audit["run_sha256"]
            or sha((root / PROTOCOL).read_bytes()) != audit["protocol_sha256"]):
        raise ValueError("Input audit fingerprint mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    key = lambda r: tuple(r[k] for k in ("skill", "seed", "family", "variant", "arm"))
    index = {key(r): r for r in rows}
    expected = {(s, n, f, v, a) for s in SKILLS for n in SEEDS
                for f in FAMILIES for v in (0, 1) for a in ("U", "F", "T", "C", "G", "G+")}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Incomplete or duplicate input matrix")
    counts = defaultdict(Counter)
    for skill in SKILLS:
        for seed in SEEDS:
            for family in FAMILIES:
                u, v = (index[skill, seed, family, i, "U"] for i in (0, 1))
                c0, ref0, _ = context_fixture(skill, family, 0, seed)
                c1, ref1, _ = context_fixture(skill, family, 1, seed)
                c = counts[family]
                c["pairs"] += 1
                c["verified_U_same_input"] += (u["exact_pair"] and v["exact_pair"]
                                              and same_fields(u, v, MODEL_INPUT))
                c["U_matches_current_instruction"] += (
                    u["text_sha256"] == sha(c0.instruction.encode())
                    and v["text_sha256"] == sha(c1.instruction.encode()))
                c["different_reference"] += ref0 != ref1
                for arm in ("F", "T"):
                    a, b = (index[skill, seed, family, i, arm] for i in (0, 1))
                    c[arm + "_different_tokens"] += a["input_ids_sha256"] != b["input_ids_sha256"]
                    c[arm + "_same_visual_state"] += (
                        same_fields(a, u, VISUAL_STATE) and same_fields(b, u, VISUAL_STATE))
                    c[arm + "_matches_reference"] += (
                        a["text_sha256"] == sha(ref0.encode())
                        and b["text_sha256"] == sha(ref1.encode()))
    return {"scope": "Recorded input identity and symbolic reference audit; no model rollout",
            "input_sha256": sha(raw), "by_family": {k: dict(v) for k, v in counts.items()}}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output")
    mode.add_argument("--verify")
    args = parser.parse_args()
    result = summarize()
    if args.verify:
        if result != json.loads(Path(args.verify).read_text(encoding="utf-8")):
            raise ValueError("Derived audit differs")
        print("Verified paired input identifiability")
    elif args.output:
        with Path(args.output).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
