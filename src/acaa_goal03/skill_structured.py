"""Deterministic tool-field language control for cross-skill fixtures."""
import argparse
import json
from pathlib import Path
import re

from acaa_goal03.skill_contexts import SPECS, make_skill_case, structured


def render(case):
    match = re.fullmatch(r"Carry out the (?:assigned|current) (place|open|push) (?:operation|order)\.", case.instruction)
    if not match:
        raise ValueError("Unexpected instruction")
    action = match.group(1)
    target, dest, trace = structured(case)
    if action == "place":
        text = f"Pick up {target} and place it on {dest}."
    elif action == "open":
        text = f"Open {dest} of {target}."
    else:
        text = f"Push {target} to {dest}."
    return {"action": action, "target": target, "destination": dest, "text": text, "tools": trace}


def evaluate():
    rows = []
    for skill in SPECS:
        for family in ("C1", "C3"):
            for variant in (0, 1):
                case = make_skill_case(skill, family, variant)
                result = render(case)
                result.update(skill=skill, family=family, variant=variant,
                              fields_match=(result["target"] == case.expected_target and
                                            result["destination"] == case.expected_destination))
                rows.append(result)
    return {"scope": "Deterministic symbolic field rendering; no policy or physical success",
            "attempts": len(rows), "fields_match": sum(r["fields_match"] for r in rows), "records": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(evaluate(), f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
