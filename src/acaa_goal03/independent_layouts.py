"""Preregistered CPU-only physical feasibility on new procedural layouts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "research/goal03_language/INDEPENDENT_LAYOUT_PROTOCOL.json"
SKILLS = ("pick", "drawer", "push")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalized_hash(path):
    return digest(path.read_text(encoding="utf-8-sig").encode("utf-8"))


def load_protocol():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    seeds = protocol["seeds"]
    if (protocol["schema"] != 1 or protocol["skills"] != list(SKILLS)
            or len(seeds) != 8 or len(set(seeds)) != 8
            or set(seeds) & set(protocol["excluded_prior_seeds"])):
        raise ValueError("Invalid or overlapping seed lock")
    for name, expected in protocol["source_sha256_lf"].items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or normalized_hash(path) != expected:
            raise ValueError("Locked source changed: " + name)
    return protocol


def summarize_rows(rows, seeds, prior):
    expected = {(skill, seed, v) for skill in SKILLS for seed in seeds for v in (0, 1)}
    episodes = {}
    for row in rows:
        if row.get("type") != "episode":
            raise ValueError("Unexpected record")
        key = (row["skill"], row["seed"], row["variant"])
        if key in episodes or key not in expected:
            raise ValueError("Duplicate or unexpected episode")
        episodes[key] = row
    if set(episodes) != expected:
        raise ValueError("Incomplete episode set")
    result = {}
    for skill in SKILLS:
        states, valid, paired, single, failures = set(), 0, 0, 0, {}
        for seed in seeds:
            pair = [episodes[skill, seed, v] for v in (0, 1)]
            hashes = [r.get("initial_state_sha256") for r in pair]
            states.update(h for h in hashes if h)
            consistent = (bool(hashes[0]) and hashes[0] == hashes[1] and
                          all(r.get("restored_state_sha256") == hashes[0] for r in pair))
            valid += int(consistent)
            successes = [r.get("status") == "completed" and r.get("success") is True for r in pair]
            single += sum(successes)
            paired += int(consistent and all(successes))
            for r, ok in zip(pair, successes):
                if not ok:
                    why = r.get("termination") or r.get("error_type") or r.get("status", "unknown")
                    failures[why] = failures.get(why, 0) + 1
        result[skill] = {"pairs": len(seeds), "valid_restored_pairs": valid,
                         "unique_initial_states": len(states),
                         "prior_state_overlap": len(states & set(prior.get(skill, []))),
                         "single_success": single, "single_total": 2 * len(seeds),
                         "paired_success": paired, "failures": failures}
    return result


def write_new(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def run(args, protocol):
    if not args.execute:
        raise ValueError("Execution requires --execute")
    out = Path(args.output).resolve()
    config = Path(args.config_dir).resolve()
    receipt = out.with_suffix(".receipt.json")
    if os.name == "nt" and any(p.drive.upper() != "D:" for p in (out, config)):
        raise ValueError("Windows outputs must stay on D:")
    if out.exists() or receipt.exists() or config.exists():
        raise FileExistsError("New output, receipt and configuration required")
    from acaa_goal03 import physics_cross_skill_v4
    argv = sys.argv
    sys.argv = ["physics_cross_skill_v4", "--libero-source", args.libero_source,
                "--candidate-dir", args.candidate_dir, "--config-dir", str(config),
                "--registry", str(ROOT / "research/goal03_language/candidate_registry.json"),
                "--output", str(out), "--seeds", *map(str, protocol["seeds"])]
    start = time.perf_counter()
    state = "interrupted"
    try:
        physics_cross_skill_v4.main()
        state = "completed"
    finally:
        sys.argv = argv
        write_new(receipt, {"status": state, "protocol_sha256": digest(PROTOCOL.read_bytes()),
                            "raw_sha256": digest(out.read_bytes()) if out.exists() else None,
                            "wall_seconds": time.perf_counter() - start})


def summarize(args, protocol):
    raw = Path(args.input).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if not rows or rows[0].get("type") != "session" or rows[0].get("seeds") != protocol["seeds"]:
        raise ValueError("Session differs from locked protocol")
    capture = ROOT / "research/goal03_language/figures/paired_context_capture_001/capture.jsonl"
    old = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()][1:]
    prior = {skill: [r["state_sha256"] for r in old if r["skill"] == skill] for skill in SKILLS}
    result = summarize_rows(rows[1:], protocol["seeds"], prior)
    write_new(args.output, {"raw_sha256": digest(raw), "protocol_sha256": digest(PROTOCOL.read_bytes()),
                           "scope": "privileged procedural feasibility only",
                           "skills": result, "formal_holdout_verified": False})


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    for name in ("libero-source", "candidate-dir", "config-dir", "output"):
        run_parser.add_argument("--" + name, required=True)
    run_parser.add_argument("--execute", action="store_true")
    summary_parser = sub.add_parser("summarize")
    summary_parser.add_argument("--input", required=True)
    summary_parser.add_argument("--output", required=True)
    args = parser.parse_args()
    protocol = load_protocol()
    (run if args.command == "run" else summarize)(args, protocol)


if __name__ == "__main__":
    main()
