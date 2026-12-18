"""Compare the original process probe, instrumented repeat and tolerance change."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .physics_context_probe import score_process
from .physics_context_report import summarize as check_baseline
from .physics_context_probe_v3 import SEEDS


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def indexed(raw):
    rows = [json.loads(s) for s in raw.decode("utf8").splitlines() if s.strip()]
    out = {}
    for r in rows:
        if r.get("type") == "episode":
            key = (r["seed"], r["family"], r["variant"])
            if key in out:
                raise ValueError("Duplicate episode")
            out[key] = r
    return out


def check_episode(r):
    if r["status"] != "completed":
        if r["status"] != "error" or r["success"]:
            raise ValueError("Invalid status")
        return
    samples = r["samples"]
    if not samples or len(samples) != r["steps"] or [s["step"] for s in samples] != list(range(1, r["steps"]+1)):
        raise ValueError("Incomplete trajectory")
    process = score_process(samples, r["height_band"], r["avoid_xy"])
    if process != r["process"]:
        raise ValueError("Process mismatch")
    last = samples[-1]
    success = (r["termination"] == "completed_phases" and last["correct_goal"] and not last["other_goal"]
               and not last["grasp"] and r["avoid_xy"] is not None and process["height"] and process["route"])
    if bool(success) != r["success"]:
        raise ValueError("Success mismatch")


def compare(baseline, diagnostic, intervention):
    check_baseline(baseline)
    old, diag, new = map(indexed, (baseline, diagnostic, intervention))
    failed = {(s, "C8", 0) for s in SEEDS[:2]}
    expected = {(s, "C8", v) for s in SEEDS for v in (0, 1)}
    if set(diag) != failed or set(new) != expected:
        raise ValueError("Unexpected diagnostic or intervention matrix")
    repeated = []
    for key in sorted(failed):
        a, b = old[key], diag[key]
        if a["initial_state_sha256"] != b["initial_state_sha256"] or len(a["samples"]) != len(b["samples"]):
            raise ValueError("Diagnostic repeat does not match the baseline")
        maximum = max(math.dist(x["eef"], y["eef"]) for x, y in zip(a["samples"], b["samples"]))
        if maximum > 1e-9:
            raise ValueError("Diagnostic trajectory diverged")
        last = b["samples"][-1]
        repeated.append({"seed": key[0], "max_eef_difference": maximum, "steps": b["steps"],
                         "last_distance_before_step": last["distance_before_step"],
                         "last_phase": last["phase"], "last_grasp": last["grasp"],
                         "last_10_distance_change": b["samples"][-11]["distance_before_step"] - last["distance_before_step"]})
    cohorts = {}
    for cohort, seeds in (("observed", SEEDS[:2]), ("new_development", SEEDS[2:])):
        items = [new[s, "C8", v] for s in seeds for v in (0, 1)]
        for r in items:
            check_episode(r)
            if r["seed"] in SEEDS[:2] and r["initial_state_sha256"] != old[r["seed"], "C8", r["variant"]]["initial_state_sha256"]:
                raise ValueError("Changed initial state")
        if any(new[s, "C8", 0]["initial_state_sha256"] != new[s, "C8", 1]["initial_state_sha256"] for s in seeds):
            raise ValueError("Unpaired intervention")
        cohorts[cohort] = {"attempts": len(items), "success": sum(r["success"] for r in items),
            "paired_success": sum(all(new[s, "C8", v]["success"] for v in (0, 1)) for s in seeds),
            "pairs": len(seeds),
            "route_evaluable": sum(r.get("avoid_xy") is not None for r in items),
            "route_pass": sum(r.get("avoid_xy") is not None and r.get("process", {}).get("route", False)
                              for r in items),
            "termination": {t: sum(r.get("termination") == t for r in items)
                            for t in sorted({r.get("termination", r["status"]) for r in items})},
            "seconds": sum(r["seconds"] for r in items)}
    return {"baseline_sha256": digest(baseline), "diagnostic_sha256": digest(diagnostic),
            "intervention_sha256": digest(intervention), "diagnostic": repeated, "cohorts": cohorts,
            "scope": "Privileged development control. No learned policy or formal holdout."}


def main():
    p = argparse.ArgumentParser()
    for name in ("baseline", "diagnostic", "intervention", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = compare(*(Path(getattr(a, n)).read_bytes() for n in ("baseline", "diagnostic", "intervention")))
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
