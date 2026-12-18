"""Audit real tool traces and post-hoc semantic labels from four frozen runs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from .fast_rua import parse_reply
from .skill_contexts import FIXTURE_SEED, make_skill_case, reference, structured
from .skill_s2_image_review import clean_trace

RUNS = {
    "text": ("g03_20261218_211900_s2_cross_skill_002.jsonl", "S2_CROSS_SKILL_REVIEW.json",
             "21fd126fb04db2c08f4d8189b50c5f508bac2e38eee8c89de5db1b1d79142736"),
    "camera": ("g03_20261218_213550_s2_visual_cross_skill_001.jsonl", "S2_VISUAL_CROSS_SKILL_REVIEW.json",
               "cbbdb512eb644d86f9dd15d8bf63cf63a48e4d7b146728e14c57f3d65f39825c"),
    "id": ("g03_20261218_230200_s2_id_grid_001.jsonl", "S2_ID_GRID_SEMANTICS.json",
           "94ea8f36f9f2bcd8e39ab024ca080cfe7f2d4f90f365b61eb70719119cfe5281"),
    "format": ("g03_20261218_232408_s2_format_grid_repeat.jsonl", "S2_FORMAT_GRID_SEMANTICS.json",
               "0518b49a94eb0230bdd1ca72ba79fccb111c14f7adfb9730f0279fd555585866"),
}


def linked_reason(row, case):
    if row.get("status") != "completed":
        return "incomplete"
    if any(t.get("error") for t in row.get("tools", [])):
        return "tool_error"
    expected = structured(case)[2] if case.family in ("C1", "C3") else []
    actual = [t for t in row["tools"] if t.get("kind") != "submission"]
    if [t.get("name") for t in actual] != [t["name"] for t in expected]:
        return "order_or_names"
    for a, e in zip(actual, expected):
        if a.get("arguments") != e["arguments"]:
            return "arguments"
        if a.get("result") != e["result"]:
            return "result"
    submissions = [t for t in row["tools"] if t.get("kind") == "submission"]
    if len(submissions) > 1:
        return "submission"
    if submissions:
        t = submissions[0]
        if (t.get("name") != "submit_instruction" or t.get("arguments", {}).get("text") != row.get("final_text")
                or t.get("result") != {"accepted": True}):
            return "submission"
    return "linked"


def raw_check(row):
    calls, errors, xml, extra = [], 0, 0, 0
    for generated in row.get("generated", []):
        text = generated["text"]
        for body in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
            match = re.fullmatch(r"<function=([^>]+)>\s*(.*?)\s*</function>", body, re.S)
            if match:
                xml += 1
                remainder = re.sub(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", "",
                                   match.group(2), flags=re.S)
                extra += bool(remainder.strip())
        try:
            calls.extend(parse_reply(text))
        except ValueError:
            errors += 1
    recorded = [(t["name"], t.get("arguments")) for t in row["tools"] if "name" in t]
    return {"xml_calls": xml, "xml_extra": extra, "parse_errors": errors,
            "raw_trace_equal": calls == recorded if not errors else None}


def audit(data_dir):
    root = Path(data_dir)
    result, records = {}, []
    for group, (filename, review_file, expected_sha) in RUNS.items():
        raw = (root / "runs" / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise ValueError("Unexpected raw source " + group)
        review = json.loads((root / review_file).read_text(encoding="utf8"))
        if review["source_sha256"] != expected_sha:
            raise ValueError("Review source mismatch")
        labels = {}
        for r in review["records"]:
            if group in ("text", "camera"):
                key = (r["skill"], r["family"], r["variant"], r["arm"])
            else:
                key = tuple(r["key"])
            if key in labels:
                raise ValueError("Duplicate semantic label")
            labels[key] = r["label"]
        rows = [json.loads(s) for s in raw.decode("utf-8-sig").splitlines() if s.strip()][1:]
        seen, counts = set(), defaultdict(Counter)
        for row in rows:
            seed = row.get("context_seed", FIXTURE_SEED)
            skill, family, variant, arm = (row[k] for k in ("skill", "family", "variant", "arm"))
            key = ((skill, family, variant, arm) if group in ("text", "camera")
                   else (seed, skill, variant, arm))
            if key in seen or key not in labels:
                raise ValueError("Duplicate or unreviewed row")
            seen.add(key)
            case = make_skill_case(skill, family, variant, seed=seed)
            if row["case"] != case.key or row["reference"] != reference(skill, variant):
                raise ValueError("Case mismatch")
            reason = linked_reason(row, case)
            raw_info = raw_check(row)
            label = labels[key]
            for bucket in (arm, arm + "/" + family, arm + "/" + skill):
                c = counts[bucket]
                c["attempts"] += 1
                c[label] += 1
                c["linked"] += reason == "linked"
                c["complete_and_linked"] += label == "P" and reason == "linked"
                c["legacy_clean"] += clean_trace(row)
                c["reason/" + reason] += 1
                c["xml_calls"] += raw_info["xml_calls"]
                c["xml_extra"] += raw_info["xml_extra"]
                c["parse_errors"] += raw_info["parse_errors"]
                c["raw_trace_mismatches"] += raw_info["raw_trace_equal"] is False
            records.append({"group": group, "key": list(key), "label": label, "link_reason": reason, **raw_info})
        if seen != set(labels):
            raise ValueError("Incomplete semantic review")
        result[group] = {"source_sha256": expected_sha,
                         "counts": {k: dict(v) for k, v in sorted(counts.items())}}
    return {"scope": "Post-hoc audit of fixed S2 outputs. Prompt-guided tools, no S1 outcomes.",
            "runs": result, "records": records}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    result = audit(a.data_dir)
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
