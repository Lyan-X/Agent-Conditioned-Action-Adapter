"""Deterministic language controls for the cross-skill development fixtures."""
import argparse
import json
from pathlib import Path
import re

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha
from acaa_goal03.skill_contexts import SPECS, reference, structured

ROOT = Path(__file__).resolve().parents[2]


def render_tool_or_history(skill, case):
    """Use only the visible fixture tools or history, without its expected answer."""
    spec = SPECS[skill]
    if case.family in ("C1", "C3"):
        target, destination, trace = structured(case)
    elif case.family == "C5":
        matches = [v for v in (0, 1) if case.history[0] == ("user", spec.instruction(v))]
        update = re.fullmatch(r"Change the destination to (.+)\. Keep the other requirements\.",
                              case.history[2][1])
        if len(matches) != 1 or update is None or case.history[2][0] != "user":
            raise ValueError("Unrecognized history")
        target = spec.target
        destination = update.group(1)
        trace = []
    else:
        raise ValueError("Unknown context family")
    if target != spec.target or destination not in spec.destinations:
        raise ValueError("Unknown target or destination")
    return spec.instruction(spec.destinations.index(destination)), trace


def full_context(case, trace):
    messages = [role + ": " + text for role, text in case.history]
    messages.append("user: " + case.instruction)
    messages.extend(json.dumps(t, sort_keys=True) for t in trace)
    return "\n".join(messages)


def controls(skill, family, variant, seed):
    case, _, _ = context_fixture(skill, family, variant, seed)
    t, trace = render_tool_or_history(skill, case)
    return {"skill": skill, "family": family, "variant": variant, "seed": seed,
            "U": case.instruction, "F": reference(skill, variant), "T": t,
            "C": full_context(case, trace), "tool_trace": trace,
            "history": list(case.history), "T_source": "history" if family == "C5" else "tool_fields"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    a = p.parse_args()
    protocol = json.loads((ROOT / "research/goal03_language/PAIRED_LANGUAGE_PROTOCOL.json").read_text(encoding="utf-8"))
    for name, digest in protocol["sha256_lf"].items():
        if sha((ROOT / name).read_text(encoding="utf-8-sig").encode()) != digest:
            raise ValueError("Frozen source changed: " + name)
    records = [controls(s, f, v, n) for s in SKILLS for n in SEEDS for f in FAMILIES for v in (0, 1)]
    result = {"scope": "Deterministic fixture controls only. No S1 execution.",
              "protocol_sha256": sha((ROOT / "research/goal03_language/PAIRED_LANGUAGE_PROTOCOL.json").read_bytes()),
              "cases": len(records), "T_matches_F": sum(r["T"] == r["F"] for r in records), "records": records}
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, ensure_ascii=False, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
