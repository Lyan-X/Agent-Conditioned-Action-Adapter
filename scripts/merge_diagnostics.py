"""Attach evaluator-only lift proxies to a verified deterministic replay."""
import argparse
import json
from pathlib import Path
import numpy as np


def merge(original, replay):
    fields = ("arm", "split", "swap_context", "checkpoint_sha256", "max_steps",
              "replan_steps", "release_guard", "stable_checks")
    if any(original.get(k) != replay.get(k) for k in fields):
        raise ValueError("Replay protocol or checkpoint differs")
    if replay.get("diagnostic_version") != "lift-proxy-v1":
        raise ValueError("Replay lacks the specified diagnostics")
    prior = {e["key"]: e for e in original["episodes"]}
    later = {e["key"]: e for e in replay["episodes"]}
    if len(prior) != len(original["episodes"]) or set(prior) != set(later):
        raise ValueError("Episode keys differ")
    for key, first in prior.items():
        second = later[key]
        for field in ("steps", "wrong_target", "initial", "family"):
            if first[field] != second[field]:
                raise ValueError("Replay differs at " + key + " " + field)
        if first["outcome"]["success"] != second["outcome"]["success"]:
            raise ValueError("Replay success differs at " + key)
        for field in ("xy_error", "height_difference"):
            if not np.isclose(first["outcome"][field], second["outcome"][field], rtol=0, atol=1e-6):
                raise ValueError("Replay outcome differs at " + key + " " + field)
        if not np.allclose(first["first_action"], second["first_action"], rtol=0, atol=1e-6):
            raise ValueError("Replay first action differs at " + key)
    for key, first in prior.items():
        first["lift_diagnostics"] = later[key]["lift_diagnostics"]
    original["diagnostic_version"] = "lift-proxy-v1, verified repeat"
    original["diagnostic_source_sha256_normalized_utf8"] = replay.get("source_sha256_normalized_utf8")
    return original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = merge(json.loads(args.original.read_text(encoding="utf-8")),
                  json.loads(args.replay.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
