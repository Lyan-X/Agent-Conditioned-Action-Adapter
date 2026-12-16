"""Reduce rollout reports to public per-episode evidence without raw logs."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reports", nargs="+", required=True, help="label=report.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    output = {}
    for spec in args.reports:
        label, filename = spec.split("=", 1)
        report = json.loads(Path(filename).read_text())
        episodes = []
        for ep in report["episodes"]:
            times = ep["policy_latency_seconds"]
            episodes.append({k: ep[k] for k in ("key", "initial", "family", "steps", "outcome",
                            "wrong_target", "wall_seconds", "first_action", "video", "lift_diagnostics") if k in ep}
                            | {"policy_latency": {"n": len(times), "p50": float(np.percentile(times, 50)),
                                                   "p95": float(np.percentile(times, 95))}})
        output[label] = {k: report.get(k) for k in ("arm", "split", "swap_context", "checkpoint_sha256",
                          "max_steps", "replan_steps", "release_guard", "stable_checks", "diagnostic_version")}
        output[label]["episodes"] = episodes
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
