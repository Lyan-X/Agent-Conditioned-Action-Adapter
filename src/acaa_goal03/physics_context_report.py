"""Recompute the privileged process probe from all recorded control steps."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .physics_context_probe import SEEDS, score_process


def summarize(raw):
    rows = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
    sessions = [r for r in rows if r.get("type") == "session"]
    if len(sessions) != 1 or sessions[0].get("seeds") != list(SEEDS):
        raise ValueError("Unexpected session")
    expected = {(s, f, v) for s in SEEDS for f in ("C7", "C8") for v in (0, 1)}
    seen, states, groups = {}, {}, {}
    for r in rows:
        if r.get("type") != "episode":
            continue
        key = (r["seed"], r["family"], r["variant"])
        if key not in expected or key in seen:
            raise ValueError("Unexpected episode")
        seed, family, variant = key
        if seed in states and states[seed] != r["initial_state_sha256"]:
            raise ValueError("Paired initial states differ")
        states[seed] = r["initial_state_sha256"]
        if r["status"] == "completed":
            samples = r["samples"]
            if len(samples) != r["steps"] or [s["step"] for s in samples] != list(range(1, len(samples) + 1)):
                raise ValueError("Incomplete step samples")
            process = score_process(samples, r["height_band"], r["avoid_xy"])
            if process != r["process"]:
                raise ValueError("Process score mismatch")
            last = samples[-1]
            success = (r["termination"] == "completed_phases" and last["correct_goal"] and
                       not last["other_goal"] and not last["grasp"] and
                       (family != "C7" or r["height_band"] is not None) and
                       (family != "C8" or r["avoid_xy"] is not None) and
                       process["height"] and process["route"])
            if bool(success) != r["success"]:
                raise ValueError("Success mismatch")
        elif r["status"] != "error" or r["success"]:
            raise ValueError("Invalid episode status")
        seen[key] = r
        g = groups.setdefault(family, Counter())
        g["attempts"] += 1
        g["success"] += bool(r["success"])
        g["native_success"] += bool(r.get("native_success"))
        g["errors"] += r["status"] == "error"
        g["seconds"] += r["seconds"]
    if seen.keys() != expected or len(set(states.values())) != len(SEEDS):
        raise ValueError("Missing or duplicate initial states")
    for family in ("C7", "C8"):
        groups[family]["paired_success"] = sum(
            all(seen[s, family, v]["success"] for v in (0, 1)) for s in SEEDS)
        groups[family]["pairs"] = len(SEEDS)
    return {"source_sha256": hashlib.sha256(raw).hexdigest(),
            "scope": "Privileged procedural CPU feasibility. No learned policy or formal holdout.",
            "groups": {k: dict(v) for k, v in groups.items()},
            "initial_state_hashes": {str(k): v for k, v in states.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    result = summarize(Path(a.raw).read_bytes())
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
