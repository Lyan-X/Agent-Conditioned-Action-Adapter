"""Audit all paired development outputs and manually reviewed text labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture, sha


def read_rows(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]


def label_key(row):
    key = [row["skill"], row["variant"], row["final_text"]]
    return sha(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def queue(rows):
    result = {}
    for row in rows[1:]:
        key = label_key(row)
        item = {k: row[k] for k in ("skill", "variant", "final_text", "reference")}
        if key in result and result[key] != item:
            raise ValueError("Label key collision")
        result[key] = item
    return result


def clean_trace(row, expected):
    tools = row["tools"]
    if row["status"] != "completed" or any(t.get("error") for t in tools):
        return False
    submissions = [t for t in tools if t.get("kind") == "submission"]
    lookups = [t for t in tools if t.get("kind") != "submission"]
    actual = [{k: t.get(k) for k in ("name", "arguments", "result")} for t in lookups]
    return (actual == expected and len(submissions) == 1
            and submissions[0]["name"] == "submit_instruction"
            and submissions[0]["result"] == {"accepted": True})


def summarize(capture, physical, s2, labels):
    cap_rows = read_rows(capture / "capture.jsonl")
    pairs = {(r["skill"], r["seed"]): r for r in cap_rows[1:]}
    expected_pairs = {(s, n) for s in SKILLS for n in SEEDS}
    if len(pairs) != len(cap_rows) - 1 or set(pairs) != expected_pairs:
        raise ValueError("Invalid capture membership")
    for pair in pairs.values():
        for variant in pair["variants"]:
            if variant["status"] == "captured":
                name = variant["image_file"]
                if Path(name).name != name or sha((capture / name).read_bytes()) != variant["image_sha256"]:
                    raise ValueError("Capture image hash mismatch")
    physical_rows = read_rows(physical)
    if physical_rows[0]["capture_sha256"] != sha((capture / "capture.jsonl").read_bytes()):
        raise ValueError("Physical capture mismatch")
    physical_keys = {(r["skill"], r["seed"], r["variant"]) for r in physical_rows[1:]}
    if (len(physical_keys) != len(physical_rows) - 1 or
            physical_keys != {(s, n, v) for s, n in expected_pairs for v in (0, 1)}):
        raise ValueError("Incomplete physical attempts")
    phys_counts = defaultdict(Counter)
    phys_success = {}
    for row in physical_rows[1:]:
        key = row["skill"], row["seed"], row["variant"]
        phys_success[key] = bool(row["success"] and row["status"] == "completed")
        c = phys_counts[row["skill"]]
        c["attempts"] += 1
        c["success"] += phys_success[key]
        c["termination:" + row.get("termination", row["status"])] += 1
        c["seconds"] += row["seconds"]
        c["cpu_seconds"] += row["cpu_seconds"]
    for skill, seed in expected_pairs:
        phys_counts[skill]["paired_success"] += all(phys_success[skill, seed, v] for v in (0, 1))
        phys_counts[skill]["pairs"] += 1
    raw = s2.read_bytes()
    rows = read_rows(s2)
    labels_path = labels
    labels = json.loads(labels.read_text(encoding="utf-8"))
    if labels["source_sha256"] != sha(raw):
        raise ValueError("Semantic source mismatch")
    items = queue(rows)
    if set(labels["items"]) != set(items):
        raise ValueError("Incomplete semantic review")
    for key, item in labels["items"].items():
        if item["label"] not in ("P", "A", "F") or not item["reason"]:
            raise ValueError("Invalid semantic judgment")
    counts = defaultdict(Counter)
    groups = defaultdict(Counter)
    outcomes = {}
    for row in rows[1:]:
        skill, seed, family, variant, arm = (row[k] for k in ("skill", "seed", "family", "variant", "arm"))
        key = skill, seed, family, variant, arm
        if key in outcomes or (skill, seed) not in pairs or family not in FAMILIES or variant not in (0, 1) or arm not in ("G", "G+"):
            raise ValueError("Unexpected generation")
        image = pairs[skill, seed]["variants"][0]
        if row["image_sha256"] != image["image_sha256"]:
            raise ValueError("Generation image mismatch")
        case, reference, expected = context_fixture(skill, family, variant, seed)
        if row["reference"] != reference or row["legal_lookups"] != expected:
            raise ValueError("Context mismatch")
        label = labels["items"][label_key(row)]["label"]
        clean = clean_trace(row, expected)
        outcomes[key] = label == "P"
        for c in (counts[arm], groups[skill, family, arm]):
            c["generations"] += 1
            c["semantic:" + label] += 1
            c["clean_trace"] += clean
            c["complete_and_clean"] += label == "P" and clean
            c["tool_errors"] += sum(bool(t.get("error")) for t in row["tools"])
            c["model_seconds"] += row["model_seconds"]
            c["tool_seconds"] += row["tool_seconds"]
            c["input_tokens"] += sum(t["input_tokens"] for t in row["generated"])
            c["output_tokens"] += sum(t["output_tokens"] for t in row["generated"])
    expected = {(s, n, f, v, a) for s in SKILLS for n in SEEDS for f in FAMILIES
                for v in (0, 1) for a in ("G", "G+")}
    if set(outcomes) != expected:
        raise ValueError("Incomplete S2 matrix")
    transitions = Counter()
    for s in SKILLS:
        for n in SEEDS:
            for f in FAMILIES:
                for v in (0, 1):
                    g, gp = (outcomes[s, n, f, v, a] for a in ("G", "G+"))
                    transitions["G=" + str(g) + ",G+=" + str(gp)] += 1
    paired = {}
    for arm in ("G", "G+"):
        paired[arm] = sum(all(outcomes[s, n, f, v, arm] for v in (0, 1))
                          for s in SKILLS for n in SEEDS for f in FAMILIES)
    return {"scope": "Development-only privileged physics and reviewed S2 text. No learned S1 rollouts.",
            "capture_sha256": sha((capture / "capture.jsonl").read_bytes()),
            "physical_sha256": sha(physical.read_bytes()), "s2_sha256": sha(raw),
            "review_sha256": sha(labels_path.read_bytes()), "valid_capture_pairs": sum(r["pair_valid"] for r in pairs.values()),
            "unique_images_per_skill": {s: len({pairs[s, n]["variants"][0]["rgb_sha256"] for n in SEEDS
                if pairs[s, n]["pair_valid"]}) for s in SKILLS},
            "physical": {k: dict(v) for k, v in phys_counts.items()},
            "s2": {k: dict(v) for k, v in counts.items()},
            "groups": {"/".join(k): dict(v) for k, v in groups.items()},
            "paired_semantic_success": dict(paired), "pairs_per_arm": len(SKILLS)*len(SEEDS)*len(FAMILIES),
            "G_to_Gplus_transitions": dict(transitions), "s2_session": rows[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--s2", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--queue", action="store_true")
    p.add_argument("--capture")
    p.add_argument("--physical")
    p.add_argument("--labels")
    a = p.parse_args()
    s2 = Path(a.s2)
    if a.queue:
        rows = read_rows(s2)
        result = {"source_sha256": sha(s2.read_bytes()), "items": queue(rows)}
    else:
        if not all((a.capture, a.physical, a.labels)):
            p.error("Capture, physical and labels are required")
        result = summarize(Path(a.capture), Path(a.physical), s2, Path(a.labels))
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True, ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
