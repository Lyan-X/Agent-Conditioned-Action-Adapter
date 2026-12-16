"""Summarize a real rollout trace against its scripted reference for diagnosis."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = {}
    for path in sorted(args.traces.glob("*.json")):
        key = path.stem
        scene, choice, _ = key.split("_", 2)
        trace = json.loads(path.read_text())
        with np.load(args.demos / "demos" / f"{scene}_{choice}.npz") as demo:
            steps = [r for r in trace if r["step"] < len(demo["actions"])]
            idx = [r["step"] for r in steps]
            actions = np.asarray([r["action"][0] for r in steps])
            states = np.asarray([r["state"] for r in steps])
            expert = demo["actions"][idx]
            state_error = np.linalg.norm(states[:, :3] - demo["states"][idx, :3], axis=1)
            report[key] = {"matched_steps": len(steps), "first_action_mae": float(np.abs(actions[0] - expert[0]).mean()),
                "same_time_action_mae": float(np.abs(actions - expert).mean()),
                "same_time_eef_error_median_m": float(np.median(state_error)),
                "same_time_eef_error_p95_m": float(np.percentile(state_error, 95)),
                "first_grip_close_step": next((int(r["step"]) for r in steps if r["action"][0][6] > 0), None),
                "expert_first_grip_close_step": next((int(t) for t in idx if demo["actions"][t, 6] > 0), None)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
