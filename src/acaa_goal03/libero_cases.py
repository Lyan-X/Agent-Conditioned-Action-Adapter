"""Build candidate paired BDDL variants without opening initial-state assets."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from acaa_goal03.benchmark import Case
from acaa_goal03.inventory import inventory
from acaa_goal03.openvla_bridge import LIBERO_COMMIT, git_head

# Candidate descriptions come from each task's explicit BDDL initial relations.
CANDIDATES = {
    3: ("the black bowl on the cookie box", "the black bowl on the wooden cabinet"),
    5: ("the black bowl on the ramekin", "the black bowl on the cookie box"),
    6: ("the black bowl next to the cookie box", "the black bowl on the stove"),
    7: ("the black bowl on the stove", "the black bowl on the wooden cabinet"),
    9: ("the black bowl on the wooden cabinet", "the black bowl on the stove"),
}
VALIDATION = ((3, 0), (5, 0), (6, 0), (7, 0))
EVALUATION = ((3, 4), (3, 5), (5, 4), (5, 5), (6, 4), (6, 5), (7, 4), (9, 4))


def section_span(text, name):
    match = re.search(r"\(:" + re.escape(name) + r"(?=\s|\))", text, re.I)
    if not match:
        raise ValueError("Missing BDDL section: " + name)
    depth = 0
    for i in range(match.start(), len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return match.start(), i + 1
    raise ValueError("Unbalanced BDDL section: " + name)


def section(text, name):
    start, end = section_span(text, name)
    return text[start:end]


def replace_section(text, name, value):
    start, end = section_span(text, name)
    return text[:start] + value + text[end:]


def physical_hash(text):
    for name in ("language", "goal"):
        text = replace_section(text, name, "(:" + name + " <excluded>)")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_goal(text):
    goal = section(text, "goal")
    pattern = (r"\(:goal\s*\(\s*and\s*\(\s*on\s+([^()\s]+)\s+([^()\s]+)"
               r"\s*\)\s*\)\s*\)")
    match = re.fullmatch(pattern, goal, re.I | re.S)
    if not match:
        raise ValueError("Only a single On goal is supported")
    return match.group(1), match.group(2)


def build_variants(text, descriptions):
    primary, destination = parse_goal(text)
    if not primary.endswith("_1"):
        raise ValueError("Unexpected primary object")
    alternate = primary[:-1] + "2"
    initial = section(text, "init")
    objects = section(text, "objects")
    for obj in (primary, alternate, destination):
        if not re.search(r"(?<![\w-])" + re.escape(obj) + r"(?![\w-])", objects):
            raise ValueError("Object not declared: " + obj)
    for obj in (primary, alternate):
        if not re.search(r"\(on\s+" + re.escape(obj) + r"\s+[^()\s]+\s*\)", initial, re.I):
            raise ValueError("Object has no initial On relation: " + obj)
    if len(descriptions) != 2 or descriptions[0] == descriptions[1]:
        raise ValueError("Two distinct descriptions required")
    variants = []
    for obj, desc in zip((primary, alternate), descriptions):
        goal = section(text, "goal")
        goal = re.sub(r"(?<![\w-])" + re.escape(primary) + r"(?![\w-])", obj, goal, count=1)
        out = replace_section(text, "goal", goal)
        out = replace_section(out, "language", "(:language Pick up " + desc + " and place it on the plate)")
        variants.append({"object": obj, "description": desc, "destination": destination,
                         "predicate": ["on", obj, destination], "bddl": out})
    if physical_hash(variants[0]["bddl"]) != physical_hash(variants[1]["bddl"]):
        raise ValueError("Physical sections differ")
    return variants


def make_case(task_id, state_id, family, variant):
    if task_id not in CANDIDATES or family not in ("C1", "C3", "C5") or variant not in (0, 1):
        raise ValueError("Invalid candidate")
    targets = CANDIDATES[task_id]
    layout = f"libero_spatial_t{task_id}_s{state_id}"
    rng = random.Random(100003 + 100 * task_id + state_id)
    ids = [str(n) for n in rng.sample(range(100, 999), 2)]
    orders, products, destinations, history = {}, {}, {}, ()
    if family == "C1":
        instruction = "Move the assigned black bowl onto the plate."
        orders = {"current": {"target": targets[variant], "destination": "the plate"}}
    elif family == "C3":
        instruction = "Carry out the current order."
        orders = {"current": {"product_id": ids[variant], "destination_id": "7"}}
        products = {n: {"target": t} for n, t in zip(ids, targets)}
        destinations = {"7": {"destination": "the plate"}}
    else:
        instruction = "Execute now."
        history = (("user", f"Move {targets[1-variant]} onto the plate."),
                   ("assistant", "Acknowledged."),
                   ("user", f"Change the target to {targets[variant]}. Keep the destination unchanged."),
                   ("assistant", "Acknowledged."))
    return Case(family, layout, variant, instruction, history, orders, products, destinations, targets[variant])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="Pinned full LIBERO checkout")
    p.add_argument("--output", required=True, help="New local directory for derived BDDL files")
    p.add_argument("--registry", required=True, help="New candidate registry JSON")
    a = p.parse_args()
    root = Path(a.source)
    if git_head(root) != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    rows = {r["task_id"]: r for r in inventory(root) if r["suite"] == "libero_spatial"}
    out = Path(a.output)
    if Path(a.registry).exists():
        raise FileExistsError(a.registry)
    out.mkdir(parents=True, exist_ok=False)
    registry = {"status": "candidate_unvalidated", "libero_commit": LIBERO_COMMIT,
                "validation_candidates": VALIDATION, "evaluation_candidates": EVALUATION,
                "tasks": {}}
    for task_id, descriptions in CANDIDATES.items():
        name = rows[task_id]["name"]
        path = root / "libero" / "libero" / "bddl_files" / "libero_spatial" / (name + ".bddl")
        text = path.read_text(encoding="utf-8")
        variants = build_variants(text, descriptions)
        metadata = []
        for index, v in enumerate(variants):
            filename = f"task_{task_id}_v{index}.bddl"
            (out / filename).write_text(v["bddl"], encoding="utf-8")
            metadata.append({k: v[k] for k in ("object", "description", "destination", "predicate")})
            metadata[-1]["file"] = filename
            metadata[-1]["sha256_lf"] = hashlib.sha256(v["bddl"].encode("utf-8")).hexdigest()
        registry["tasks"][str(task_id)] = {"source_name": name,
            "source_sha256_lf": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "physical_sha256_lf": physical_hash(text), "variants": metadata}
    with Path(a.registry).open("x", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
