"""Verify and summarize the matched, development-only S2 orientation experiment."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from acaa_goal03.paired_context_common import FAMILIES, SEEDS, SKILLS, context_fixture
from acaa_goal03.paired_context_report import clean_trace, label_key

BASE = "research/goal03_language"
OLD = BASE + "/runs/g03_20261219_paired_context_s2_001.jsonl"
NEW = BASE + "/runs/g03_20261219_paired_aligned_readonly_004.jsonl"
PROTOCOL = BASE + "/PAIRED_ALIGNED_S2_PROTOCOL_001.json"
OLD_REVIEW = BASE + "/PAIRED_CONTEXT_SEMANTICS.json"
NEW_REVIEW = BASE + "/PAIRED_ALIGNED_S2_SEMANTICS_001.json"
RESULT = BASE + "/PAIRED_ALIGNED_S2_RESULTS_001.json"

# These four texts were reviewed against the recorded plate/region references.
NEW_JUDGMENTS = {
    ("push", 0, "Push the black bottle forward on the table."):
        "Names a bottle instead of the plate and omits the region in front of the stove.",
    ("push", 1, "Push the black bottle forward on the table."):
        "Names a bottle instead of the plate and omits the alternate marked region.",
    ("push", 0, "Push the small blue box forward on the table."):
        "Names a box instead of the plate and omits the region in front of the stove.",
    ("push", 1, "Push the small blue box forward on the table."):
        "Names a box instead of the plate and omits the alternate marked region.",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jsonl(raw):
    return [json.loads(line) for line in raw.splitlines()]


def row_key(row):
    return tuple(row[k] for k in ("skill", "seed", "family", "variant", "arm"))


def matrix(rows):
    result = {row_key(row): row for row in rows[1:]}
    expected = {(s, n, f, v, a) for s in SKILLS for n in SEEDS for f in FAMILIES
                for v in (0, 1) for a in ("G", "G+")}
    if len(result) != len(rows)-1 or set(result) != expected:
        raise ValueError("Incomplete or duplicate generation matrix")
    return result


def review_items(rows, previous):
    items = {}
    used_new = set()
    for row in rows:
        key = label_key(row)
        entry = {k: row[k] for k in ("skill", "variant", "final_text", "reference")}
        if key in previous:
            old = previous[key]
            if any(old[k] != v for k, v in entry.items()) or old["label"] not in ("P", "A", "F"):
                raise ValueError("Prior review does not match the current reference")
            entry.update(label=old["label"], reason=old["reason"], source="prior review")
        else:
            signature = (row["skill"], row["variant"], row["final_text"])
            if signature not in NEW_JUDGMENTS or row["skill"] != "push":
                raise ValueError("Unreviewed text")
            used_new.add(signature)
            entry.update(label="F", reason=NEW_JUDGMENTS[signature], source="new text review")
        if key in items and items[key] != entry:
            raise ValueError("Review key collision")
        items[key] = entry
    if used_new != set(NEW_JUDGMENTS):
        raise ValueError("New review set changed")
    return items


def summarize(root):
    old_raw, new_raw = (root.joinpath(p).read_bytes() for p in (OLD, NEW))
    old_rows, new_rows = jsonl(old_raw), jsonl(new_raw)
    old, new = matrix(old_rows), matrix(new_rows)
    protocol = load_json(root / PROTOCOL)
    receipt = load_json((root / NEW).with_suffix(".receipt.json"))
    manifest = load_json((root / NEW).with_suffix(".manifest.json"))
    old_review = load_json(root / OLD_REVIEW)
    if (receipt["exit_code"] != 0 or receipt["output_sha256"] != sha(new_raw)
            or receipt["output_bytes"] != len(new_raw)
            or old_review["source_sha256"] != sha(old_raw)
            or manifest["protocol_sha256"] != sha((root / PROTOCOL).read_bytes())
            or new_rows[0]["protocol_sha256"] != manifest["protocol_sha256"]):
        raise ValueError("Source, receipt, or protocol hash mismatch")
    frames = {(f["skill"], f["seed"]): f for f in protocol["frames"]}
    for key, row in new.items():
        skill, seed, family, variant, _arm = key
        _case, reference, lookups = context_fixture(skill, family, variant, seed)
        frame = frames[skill, seed]
        if (row["reference"] != reference or row["legal_lookups"] != lookups
                or old[key]["reference"] != reference or old[key]["legal_lookups"] != lookups
                or row["image_sha256"] != frame["aligned_png_sha256"]
                or old[key]["image_sha256"] != frame["source_png_sha256"]):
            raise ValueError("Context or frame mismatch")
    items = review_items(new.values(), old_review["items"])
    labels = {k: v["label"] for k, v in old_review["items"].items()}
    labels.update({k: v["label"] for k, v in items.items()})
    review = {"source_sha256": sha(new_raw), "prior_review_sha256": sha((root / OLD_REVIEW).read_bytes()),
              "scope": "Text review of exact generated instructions; P, A and F follow the prior review",
              "items": items}

    def outcome(row):
        return labels[label_key(row)] == "P"

    def clean(row):
        return clean_trace(row, row["legal_lookups"])

    def counts(rows):
        c = Counter()
        for row in rows:
            c["generations"] += 1
            c["semantic:" + labels[label_key(row)]] += 1
            c["clean_trace"] += clean(row)
            c["semantic_and_clean"] += outcome(row) and clean(row)
            c["tool_errors"] += sum(bool(t.get("error")) for t in row["tools"])
            c["status:" + row["status"]] += 1
            c["input_tokens"] += sum(t["input_tokens"] for t in row["generated"])
            c["output_tokens"] += sum(t["output_tokens"] for t in row["generated"])
            c["model_seconds"] += row["model_seconds"]
            c["tool_seconds"] += row["tool_seconds"]
        return {k: round(v, 3) if isinstance(v, float) else v for k, v in c.items()}

    result = {"scope": "Exploratory matched development images; no S1 rollouts or independent test",
              "old_sha256": sha(old_raw), "aligned_sha256": sha(new_raw),
              "protocol_sha256": manifest["protocol_sha256"],
              "review_sha256": sha((json.dumps(review, indent=2, sort_keys=True) + "\n").encode()),
              "session": new_rows[0], "groups": {}, "transitions": {},
              "unique_images_by_skill": {s: len({frames[s, n]["aligned_rgb_sha256"] for n in SEEDS})
                                         for s in SKILLS},
              "prompt_contrasts": {}}
    for name, data in (("original", old), ("aligned", new)):
        groups = result["groups"][name] = {}
        for arm in ("G", "G+"):
            selected = {k: r for k, r in data.items() if k[-1] == arm}
            summary = counts(selected.values())
            pairs = [(s, n, f) for s in SKILLS for n in SEEDS for f in FAMILIES]
            summary["pairs"] = len(pairs)
            summary["paired_semantic_pass"] = sum(all(outcome(selected[s, n, f, v, arm])
                for v in (0, 1)) for s, n, f in pairs)
            summary["paired_semantic_and_clean"] = sum(all(outcome(selected[s, n, f, v, arm])
                and clean(selected[s, n, f, v, arm]) for v in (0, 1)) for s, n, f in pairs)
            summary["by_family"] = {f: counts(r for k, r in selected.items() if k[2] == f)
                                    for f in FAMILIES}
            summary["by_skill"] = {s: counts(r for k, r in selected.items() if k[0] == s)
                                   for s in SKILLS}
            groups[arm] = summary
        result["prompt_contrasts"][name] = dict(Counter(
            str(outcome(data[s, n, f, v, "G"])) + "->" + str(outcome(data[s, n, f, v, "G+"]))
            for s in SKILLS for n in SEEDS for f in FAMILIES for v in (0, 1)))
    for arm in ("G", "G+"):
        pairs = [(old[k], row) for k, row in new.items() if k[-1] == arm]
        result["transitions"][arm] = {
            "semantic": dict(Counter(str(outcome(a)) + "->" + str(outcome(b)) for a, b in pairs)),
            "clean_trace": dict(Counter(str(clean(a)) + "->" + str(clean(b)) for a, b in pairs)),
            "identical_final_text": sum(a["final_text"] == b["final_text"] for a, b in pairs),
            "generations": len(pairs)}
    return review, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    review, result = summarize(args.root)
    encode = lambda obj: json.dumps(obj, indent=2, sort_keys=True) + "\n"
    paths = [args.root / NEW_REVIEW, args.root / RESULT]
    content = [encode(review), encode(result)]
    if args.write:
        if any(p.exists() for p in paths):
            raise FileExistsError("Outputs already exist")
        for p, text in zip(paths, content):
            with p.open("x", encoding="utf-8", newline="\n") as out:
                out.write(text)
    if args.verify and any(p.read_bytes() != text.encode() for p, text in zip(paths, content)):
        raise ValueError("Saved analysis differs")
    print(json.dumps(result["groups"], sort_keys=True))
    print(json.dumps(result["transitions"], sort_keys=True))


if __name__ == "__main__":
    main()
