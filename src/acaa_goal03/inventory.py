"""Inventory official LIBERO tasks without importing the simulator."""
import argparse
import ast
import json
from pathlib import Path
import re

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def skills(name):
    t = name.lower()
    tags = []
    for tag, pattern in (
        ("grasp_place", r"\b(pick|put|place|lift)\b"),
        ("open_articulation", r"\bopen\b"),
        ("close_articulation", r"\bclose\b"),
        ("push", r"\bpush\b"),
        ("switch", r"\b(turn on|turn off|switch on|switch off)\b"),
    ):
        if re.search(pattern, t):
            tags.append(tag)
    return tags or ["unclassified"]


def language_from_name(name):
    # Match LIBERO's grab_language_from_filename for these four suites.
    if name[0].isupper() and "SCENE" in name:
        match = re.search(r"SCENE\d+_", name)
        if match:
            name = name[match.end():]
    return name.replace("_", " ")


def inventory(root):
    base = Path(root) / "libero" / "libero"
    tree = ast.parse((base / "benchmark" / "libero_suite_task_map.py").read_text(encoding="utf-8"))
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "libero_task_map" for t in n.targets))
    task_map = ast.literal_eval(assignment.value)
    rows = []
    for suite in SUITES:
        for task_id, name in enumerate(task_map[suite]):
            path = base / "bddl_files" / suite / (name + ".bddl")
            text = path.read_text(encoding="utf-8")
            if "(:goal" not in text:
                raise ValueError(f"Missing goal in {suite}/{name}")
            lang = language_from_name(name)
            rows.append({"suite": suite, "task_id": task_id, "name": name,
                         "official_prompt": lang, "candidate_skills": skills(lang)})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", help="Pinned LIBERO checkout")
    p.add_argument("--output", required=True, help="New JSON file")
    a = p.parse_args()
    rows = inventory(a.root)
    with open(a.output, "x", encoding="utf-8", newline="\n") as out:
        json.dump(rows, out, indent=2, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
