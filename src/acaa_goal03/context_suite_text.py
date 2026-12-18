"""Deterministic tool/history-to-text baseline for symbolic context tasks."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re

from .context_runtime import canonical_json_hash
from .context_suite import DEV_SEEDS, FAMILIES, Goal, build, make_pair, resolve


def render(goal):
    words = lambda value: value.replace("_", " ")
    parts = ["Move %s to %s." % (words(goal.target), words(goal.destination))]
    if goal.height:
        parts.append("While carrying, keep end-effector height between %.2f and %.2f meters." % goal.height)
    if goal.avoid_xy:
        parts.append("While carrying, avoid the table-frame rectangle x=%.2f to %.2f and y=%.2f to %.2f meters."
                     % goal.avoid_xy)
    return " ".join(parts)


def parse(text, scene):
    parts = text.split(". ")
    match = re.fullmatch(r"Move (.+) to (.+)[.]", parts[0] + ("" if parts[0].endswith(".") else "."))
    if not match:
        raise ValueError("Invalid move instruction")
    objects = {v.replace("_", " "): v for v in scene["objects"]}
    destinations = {v.replace("_", " "): v for v in scene["destinations"]}
    if match[1] not in objects or match[2] not in destinations:
        raise ValueError("Unknown object or destination")
    height, avoid = (), ()
    for part in parts[1:]:
        part = part if part.endswith(".") else part + "."
        h = re.fullmatch(r"While carrying, keep end-effector height between ([-.0-9]+) and ([-.0-9]+) meters[.]", part)
        a = re.fullmatch(r"While carrying, avoid the table-frame rectangle x=([-.0-9]+) to ([-.0-9]+) and y=([-.0-9]+) to ([-.0-9]+) meters[.]", part)
        if h and not height:
            height = tuple(map(float, h.groups()))
        elif a and not avoid:
            avoid = tuple(map(float, a.groups()))
        else:
            raise ValueError("Invalid or duplicate process constraint")
    return Goal(objects[match[1]], destinations[match[2]], height, avoid)


def build_baseline():
    records = []
    for family in FAMILIES:
        for seed in DEV_SEEDS:
            for case in make_pair(family, seed):
                goal, trace = resolve(case)
                text = render(goal)
                decoded = parse(text, case["scene"])
                if decoded != goal or asdict(goal) != case["goal"]:
                    raise ValueError("Deterministic text round trip failed")
                records.append({"family": family, "seed": seed, "variant": case["variant"],
                                "text": text, "tool_trace": trace, "roundtrip": True})
    return {"scope": "Symbolic deterministic baseline. Constructed from the same task schema. No policy rollout.",
            "fixture_sha256": canonical_json_hash(build()), "records": records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with Path(a.output).open("x", encoding="utf8", newline=chr(10)) as f:
        json.dump(build_baseline(), f, indent=2, sort_keys=True)
        f.write(chr(10))


if __name__ == "__main__":
    main()
