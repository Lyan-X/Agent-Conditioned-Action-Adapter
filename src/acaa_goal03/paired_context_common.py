"""Development-only paired physical contexts. No official initialization states."""
import hashlib
import json
from pathlib import Path

SEEDS = (3300461, 3300462, 3300463, 3300464)
SKILLS = ("pick", "drawer", "push")
FAMILIES = ("C1", "C3", "C5")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_protocol(root, protocol):
    if (protocol["schema"] != 1 or protocol["seeds"] != list(SEEDS)
            or protocol["skills"] != list(SKILLS) or protocol["families"] != list(FAMILIES)):
        raise ValueError("Unexpected development protocol")
    for name, expected in protocol["sha256_lf"].items():
        path = (root / name).resolve()
        if root.resolve() not in path.parents:
            raise ValueError("Invalid source path")
        actual = sha(path.read_text(encoding="utf-8-sig").encode("utf-8"))
        if actual != expected:
            raise ValueError("Frozen source changed: " + name)


def load_protocol(root):
    p = json.loads((root / "research/goal03_language/PAIRED_CONTEXT_PROTOCOL.json").read_text(encoding="utf-8"))
    verify_protocol(root, p)
    return p


def context_fixture(skill, family, variant, seed):
    from acaa_goal03.skill_contexts import make_skill_case, reference, structured
    case = make_skill_case(skill, family, variant, seed)
    if family in ("C1", "C3"):
        target, destination, trace = structured(case)
        if (target, destination) != (case.expected_target, case.expected_destination):
            raise ValueError("Tool reference mismatch")
    else:
        trace = []
        expected_update = "Change the destination to " + case.expected_destination + ". Keep the other requirements."
        if case.history[0][1] != reference(skill, 1 - variant) or case.history[2][1] != expected_update:
            raise ValueError("History reference mismatch")
    return case, reference(skill, variant), trace
