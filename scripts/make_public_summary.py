"""Produce a public aggregate of paired demonstration and context provenance."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(values):
    return {"n": len(values), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "maximum": float(np.max(values))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demos", type=Path, required=True)
    p.add_argument("--contexts", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    dm = json.loads((args.demos / "manifest.json").read_text())
    cm = json.loads((args.contexts / "manifest.json").read_text())
    demos, contexts = dm["records"], cm["records"]
    by_scene = {}
    for row in demos:
        by_scene.setdefault(row["initial"], []).append(row)
    audits = []
    for initial, pair in sorted(by_scene.items()):
        if len(pair) != 2:
            raise ValueError("Incomplete demonstration pair")
        with np.load(args.demos / "demos" / pair[0]["demo"]) as a, np.load(args.demos / "demos" / pair[1]["demo"]) as b:
            same_image = np.array_equal(a["images"][0], b["images"][0])
            state_error = float(np.abs(a["states"][0] - b["states"][0]).max())
            first_action_difference = float(np.abs(a["actions"][:8] - b["actions"][:8]).mean())
        if not same_image or state_error > 1e-6 or pair[0]["image_sha256"] != pair[1]["image_sha256"]:
            raise ValueError("Paired initial observations differ")
        audits.append({"initial": initial, "split": pair[0]["split"],
                       "image_sha256": pair[0]["image_sha256"], "state_max_abs_difference": state_error,
                       "first_chunk_mean_abs_action_difference": first_action_difference})
    counts = Counter((r["split"], r["family"]) for r in contexts)
    groups = {}
    for r in contexts:
        groups.setdefault((r["split"], r["family"], r["initial"]), set()).add(r["structured_descriptor"])
    complete = Counter((split, family) for (split, family, _), targets in groups.items() if len(targets) == 2)
    report = {
        "demo_run": args.demos.name, "context_run": args.contexts.name,
        "suite": dm["suite"], "task": dm["task"], "expert": dm["expert"],
        "policy_observations": dm["policy_observations"],
        "demo_manifest_sha256": sha(args.demos / "manifest.json"),
        "context_manifest_sha256": sha(args.contexts / "manifest.json"),
        "model_revision": cm["model_revision"], "layers": cm["layers"],
        "demonstrations": len(demos), "expert_successes": sum(r["outcome"]["success"] for r in demos),
        "scenes": len(audits), "context_calls": len(contexts), "context_failures": len(cm["failures"]),
        "context_counts": {f"{s}/{f}": n for (s, f), n in sorted(counts.items())},
        "complete_pairs": {f"{s}/{f}": n for (s, f), n in sorted(complete.items())},
        "context_failure_reasons": dict(Counter(r["reason"] for r in cm["failures"])),
        "expert_xy_error_metres": stats([r["outcome"]["xy_error"] for r in demos]),
        "agent_seconds": stats([r["agent_seconds"] for r in contexts]),
        "replay_seconds": stats([r["replay_seconds"] for r in contexts]),
        "pair_audits": audits,
        "limitations": [
            "One LIBERO-Spatial task and one scene family. Splits hold out initial states.",
            "Expert actions use privileged simulator object poses. Policies receive RGB and proprioception.",
            "The lookup and inspection tools use a controlled scene catalog and assignment registry.",
            "No third-party images, weights or raw simulator assets are included."
        ]}
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
