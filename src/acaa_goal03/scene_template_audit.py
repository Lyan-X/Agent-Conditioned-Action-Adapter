"""Compare public BDDL templates without opening official initial-state assets."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

from .inventory import inventory
from .libero_cases import CANDIDATES, physical_hash, section
from .openvla_bridge import LIBERO_COMMIT, git_head

STAGE2_TASKS = (0, 1, 2, 8)
SECTIONS = ("domain", "regions", "fixtures", "objects", "init")


def tokens(text):
    return tuple(re.findall(r"\(|\)|[^\s()]+", text.lower()))


def digest_tokens(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode("utf8")).hexdigest()


def compare_sections(left, right):
    return [name for name in SECTIONS if tokens(section(left, name)) == tokens(section(right, name))]


def audit(root, registry):
    root = Path(root)
    if git_head(root) != LIBERO_COMMIT or registry["libero_commit"] != LIBERO_COMMIT:
        raise ValueError("Unpinned LIBERO source")
    # Confirm the default task ordering in the pinned public implementation.
    benchmark = ast.parse((root / "libero/libero/benchmark/__init__.py").read_text(encoding="utf8"))
    assignment = next(n for n in benchmark.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "task_orders" for t in n.targets))
    if ast.literal_eval(assignment.value)[0] != list(range(10)):
        raise ValueError("Unexpected default task order")
    rows = {r["task_id"]: r for r in inventory(root) if r["suite"] == "libero_spatial"}
    texts, records = {}, {}
    for task in sorted(set(STAGE2_TASKS) | set(CANDIDATES)):
        row = rows[task]
        text = (root / "libero/libero/bddl_files/libero_spatial" / (row["name"] + ".bddl")).read_text(encoding="utf8")
        if task in CANDIDATES:
            entry = registry["tasks"][str(task)]
            if entry["source_name"] != row["name"] or entry["physical_sha256_lf"] != physical_hash(text):
                raise ValueError("Candidate registry differs from public template")
        texts[task] = text
        records[str(task)] = {"name": row["name"], "physical_sha256": physical_hash(text),
                              "section_sha256": {s: digest_tokens(tokens(section(text, s))) for s in SECTIONS}}
    pairs = [{"stage2_task": a, "goal03_task": b, "equal_sections": compare_sections(texts[a], texts[b])}
             for a in STAGE2_TASKS for b in CANDIDATES]
    return {"scope": "Public BDDL templates only; no official initial states or private inventories opened.",
            "libero_commit": LIBERO_COMMIT, "stage2_tasks": list(STAGE2_TASKS),
            "goal03_tasks": list(CANDIDATES), "records": records, "comparisons": pairs,
            "limitations": [
                "Stage 2 public handoff lists these task indices. Its installed LIBERO revision is not independently verified here.",
                "Shared templates or different init relations do not establish equality or independence of realized poses and images.",
                "Goal 03 procedural diagnostics did not load official initial states. Full Stage 1, Stage 2, Residual and sealed exclusions remain unverified.",
            ]}


def main():
    p = argparse.ArgumentParser()
    for name in ("libero-source", "registry", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = audit(a.libero_source, json.loads(Path(a.registry).read_text(encoding="utf8")))
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
