"""Summarize all frozen cross-skill attempts without dropping failures."""
import argparse
from collections import Counter
import hashlib
import json
from math import sqrt
from pathlib import Path


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p = successes / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0.0, center-half), min(1.0, center+half)]


def summarize(rows, freeze):
    if not rows or rows[0].get("type") != "session":
        raise ValueError("Missing session header")
    session = rows[0]
    if session.get("seeds") != freeze["validation_seeds"]:
        raise ValueError("Unexpected validation seeds")
    if session.get("libero_commit") != freeze["libero_commit"]:
        raise ValueError("Unexpected LIBERO revision")
    if session.get("official_initial_states_opened") is not False or session.get("camera_rendering") is not False:
        raise ValueError("Unexpected evaluation scope")
    expected = {(skill, seed, v) for skill in freeze["skills"]
                for seed in freeze["validation_seeds"] for v in (0, 1)}
    episodes = {}
    integrity = []
    for row in rows[1:]:
        if row.get("type") != "episode":
            raise ValueError("Unexpected record type")
        key = (row["skill"], row["seed"], row["variant"])
        if key in episodes or key not in expected:
            raise ValueError("Duplicate or unexpected episode")
        episodes[key] = row
        if row.get("initial_state_sha256") != row.get("restored_state_sha256"):
            integrity.append({"key": list(key), "issue": "state_restore_mismatch"})
        if row.get("status") != "completed":
            integrity.append({"key": list(key), "issue": "execution_error"})
    if set(episodes) != expected:
        raise ValueError("Incomplete validation output")
    result = {}
    for skill in freeze["skills"]:
        pairs, reasons, by_variant = [], Counter(), {}
        for seed in freeze["validation_seeds"]:
            a, b = (episodes[(skill, seed, v)] for v in (0, 1))
            if a.get("initial_state_sha256") != b.get("initial_state_sha256"):
                integrity.append({"key": [skill, seed], "issue": "pair_state_mismatch"})
            pairs.append([r.get("status") == "completed" and r.get("success") is True for r in (a, b)])
        for variant in (0, 1):
            subset = [episodes[(skill, seed, variant)] for seed in freeze["validation_seeds"]]
            successes = sum(r.get("status") == "completed" and r.get("success") is True for r in subset)
            by_variant[str(variant)] = {"successes": successes, "attempts": len(subset),
                                        "wilson_95": wilson(successes, len(subset))}
            for r in subset:
                if r.get("status") != "completed" or r.get("success") is not True:
                    reasons[r.get("error") or r.get("termination") or "unknown"] += 1
        result[skill] = {"variants": by_variant, "both_correct": sum(all(p) for p in pairs),
                         "pairs": len(pairs), "failures": dict(reasons)}
    return {"scope": freeze["scope"], "skills": result, "integrity_issues": integrity,
            "attempts": len(episodes),
            "seconds_sum": sum(r.get("seconds", 0) for r in episodes.values()),
            "cpu_seconds_sum": sum(r.get("cpu_seconds", 0) for r in episodes.values()),
            "limitations": ["Three procedural seeds per skill",
                            "Privileged scripted control; no learned policy or Agent",
                            "First-hit native predicates are followed by release or retreat and hold",
                            "Wilson intervals are descriptive and do not account for task dependence"]}


def main():
    p = argparse.ArgumentParser()
    for name in ("input", "freeze", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    raw = Path(a.input).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    freeze = json.loads(Path(a.freeze).read_text(encoding="utf-8-sig"))
    result = summarize(rows, freeze)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
