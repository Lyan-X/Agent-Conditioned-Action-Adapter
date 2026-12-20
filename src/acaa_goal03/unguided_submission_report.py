"""Reproduce the locked, exploratory guided versus unguided S2 comparison."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path

from acaa_goal03.benchmark import complete_text, make_case, structured_trace
from acaa_goal03.paired_context_common import sha
from acaa_goal03.paired_context_failure_audit import dependency_clean

ROOT = Path(__file__).resolve().parents[2]
BASE = Path("research/goal03_language")
PLAN = BASE / "S2_UNGUIDED_SUBMISSION_PROTOCOL_001.json"
NEW = BASE / "runs/g03_20261220_unguided_submit_002.jsonl"
LABELS = BASE / "LANGUAGE_DIAGNOSTICS.json"


def text_label(text, reference, labels):
    if not text:
        return "no_output"
    if (text, reference) in labels:
        return labels[text, reference]
    if text == "Move the black bowl onto the plate.":
        return "ambiguous"
    raise ValueError("Unreviewed text")


def percentile(values, p):
    i = (len(values) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return values[lo] + (values[hi] - values[lo]) * (i - lo)


def summarize(root=ROOT):
    plan_raw = (root / PLAN).read_bytes()
    plan = json.loads(plan_raw)
    for name, digest in plan["source_sha256_lf"].items():
        if sha((root / name).read_text(encoding="utf-8-sig").encode()) != digest:
            raise ValueError("Source fingerprint changed")
    old = (root / plan["comparison"]["run"]).read_bytes()
    new = (root / NEW).read_bytes()
    if sha(old) != plan["comparison"]["sha256"]:
        raise ValueError("Comparison fingerprint changed")
    old_rows, new_rows = ([json.loads(line) for line in raw.splitlines()] for raw in (old, new))
    for rows, scaffold in ((old_rows, "prompt_guided"), (new_rows, "plain")):
        session = rows[0]
        if (len(rows) != 49 or session["tool_scaffold"] != scaffold
                or not session["submission_tool"]
                or session["model_revision"] != plan["model_revision"]
                or session["model_sha256"] != plan["model_sha256"]
                or session["image_sha256_list"] != plan["image_sha256_list"]):
            raise ValueError("Unexpected run configuration")
    labels_raw = (root / LABELS).read_bytes()
    labels = {}
    for item in json.loads(labels_raw)["rows"]:
        key = item["original"], item["reference"]
        value = item["annotation"]["category"]
        if key in labels and labels[key] != value:
            raise ValueError("Conflicting reviewed labels")
        labels[key] = value
    index = lambda rows: {(r["case"], r["arm"]): r for r in rows[1:]}
    guided, plain = index(old_rows), index(new_rows)
    if len(guided) != 48 or set(guided) != set(plain):
        raise ValueError("Incomplete paired run")
    groups = defaultdict(Counter)
    errors = defaultdict(Counter)
    transitions = defaultdict(Counter)
    blocks = defaultdict(lambda: defaultdict(list))
    for key in sorted(guided):
        rows = (guided[key], plain[key])
        if rows[0]["image_sha256"] != rows[1]["image_sha256"]:
            raise ValueError("Image pairing mismatch")
        outcomes = []
        for mode, row in zip(("guided", "unguided"), rows):
            layout = int(row["layout"].split("_")[-1])
            if row["image_sha256"] != plan["image_sha256_list"][layout]:
                raise ValueError("Image fingerprint mismatch")
            case = make_case(row["family"], layout, row["variant"])
            if case.key != row["case"]:
                raise ValueError("Case identity mismatch")
            target, dest, expected = structured_trace(case)
            category = text_label(row["final_text"], complete_text(target, dest), labels)
            clean = dependency_clean(row, expected)
            metric = {"completed": row["status"] == "completed",
                      "clean_trace": bool(clean), "strict_text": category == "strict_complete",
                      "strict_and_clean": category == "strict_complete" and bool(clean),
                      "any_tool_error": any(t.get("error") for t in row["tools"]),
                      "valid_lookup": any(t.get("name", "").startswith("lookup_")
                          and not t.get("error") for t in row["tools"])}
            outcomes.append(metric)
            for group in (mode + "/all", mode + "/" + row["family"], mode + "/" + row["arm"]):
                g = groups[group]
                g["n"] += 1
                g["text:" + category] += 1
                g["status:" + row["status"]] += 1
                g["calls"] += len(row["tools"])
                for name, value in metric.items():
                    g[name] += value
                for tool in row["tools"]:
                    if tool.get("error"):
                        errors[group][tool["error"]] += 1
        for metric in outcomes[0]:
            a, b = outcomes[0][metric], outcomes[1][metric]
            transitions[metric][str(int(a)) + str(int(b))] += 1
            blocks[metric][layout].append(int(b) - int(a))
    uncertainty = {}
    for metric, per_layout in blocks.items():
        if set(per_layout) != set(range(4)) or any(len(v) != 12 for v in per_layout.values()):
            raise ValueError("Unexpected layout blocks")
        means = [sum(per_layout[i]) / len(per_layout[i]) for i in range(4)]
        boot = sorted(100 * sum(means[i] for i in draw) / 4
                      for draw in itertools.product(range(4), repeat=4))
        uncertainty[metric] = {"difference_pp": 100 * sum(means) / 4,
            "block_difference_pp": [100 * x for x in means],
            "descriptive_bootstrap_95_pp": [percentile(boot, .025), percentile(boot, .975)]}
    return {"scope": "Exploratory matched symbolic S2 cases on four exposed images; no S1 rollout",
            "protocol_sha256": sha(plan_raw), "guided_sha256": sha(old), "unguided_sha256": sha(new),
            "label_source_sha256": sha(labels_raw.replace(bytes([13, 10]), bytes([10]))), "groups": dict(groups), "errors": dict(errors),
            "transitions_guided_to_unguided": dict(transitions), "uncertainty": uncertainty,
            "unguided_load_seconds": new_rows[0]["load_seconds"],
            "unguided_model_seconds": sum(r["model_seconds"] for r in new_rows[1:]),
            "limits": ["Four exposed image blocks share symbolic templates",
                       "Text labels reuse exact reviewed text/reference pairs; missing target is ambiguous",
                       "Bootstrap is descriptive and excludes training-seed and S1 uncertainty"]}


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--output")
    modes.add_argument("--verify")
    args = parser.parse_args()
    result = summarize()
    if args.verify:
        recorded = json.loads(Path(args.verify).read_text(encoding="utf8"))
        legacy = dict(result)
        canonical = (ROOT / LABELS).read_bytes().replace(bytes([13, 10]), bytes([10]))
        legacy["label_source_sha256"] = sha(canonical.replace(bytes([10]), bytes([13, 10])))
        if result != recorded and legacy != recorded:
            raise ValueError("Derived comparison differs")
        print("Verified unguided submission comparison")
    elif args.output:
        with Path(args.output).open("x", encoding="utf8", newline="\n") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")
    else:
        print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
