"""Validate and summarize the fixed symbolic S2 runs and manual reviews."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from . import fast_rua
from .context_runtime import canonical_json_hash
from .context_suite import DEV_SEEDS, FAMILIES, build, make_pair, resolve
from .context_suite_s2 import messages_for
from .skill_tool_audit import raw_check

LABELS = ("complete", "partial", "incorrect", "uncertain", "no_text")


def linked_trace(row, expected):
    if row.get("status") != "completed" or not row.get("final_text", "").strip():
        return False
    actual, submissions = [], []
    for entry in row.get("tools", []):
        if entry.get("error"):
            return False
        if entry.get("kind") == "submission":
            submissions.append(entry)
        else:
            actual.append({k: entry.get(k) for k in ("name", "arguments", "result")})
    if len(submissions) > 1:
        return False
    if submissions:
        sub = submissions[0]
        if (sub.get("name") != "submit_instruction" or sub.get("arguments") != {"text": row["final_text"]}
                or sub.get("result") != {"accepted": True}):
            return False
    return actual == expected


def dependency_linked(row, expected):
    """Allow independent product and destination lookups to commute."""
    entries = row.get("tools", [])
    calls = [e for e in entries if e.get("kind") != "submission"]
    names = [e.get("name") for e in calls]
    wanted = [e["name"] for e in expected]
    if len(names) != len(set(names)) or set(names) != set(wanted):
        return False
    if any(e.get("kind") == "submission" for e in entries[:-1]):
        return False
    deps = {"lookup_rule": "lookup_order",
            "lookup_product": "lookup_rule" if "lookup_rule" in wanted else "lookup_order",
            "lookup_destination": "lookup_rule" if "lookup_rule" in wanted else "lookup_order"}
    for child, parent in deps.items():
        if child in wanted and (parent not in names or names.index(parent) > names.index(child)):
            return False
    by_name = {e["name"]: e for e in calls}
    ordered = [by_name[name] for name in wanted] + [e for e in entries if e.get("kind") == "submission"]
    return linked_trace(dict(row, tools=ordered), expected)


def summarize(raw, review):
    if hashlib.sha256(raw).hexdigest() != review["source_sha256"]:
        raise ValueError("Review source mismatch")
    fixture_hash = canonical_json_hash(build())
    if review["fixture_sha256"] != fixture_hash:
        raise ValueError("Review fixture mismatch")
    rows = [json.loads(s) for s in raw.decode("utf8").splitlines() if s.strip()]
    sessions = [r for r in rows if r.get("record_type") == "session"]
    if (len(sessions) != 1 or sessions[0].get("model_revision") != fast_rua.MODEL_REVISION or
            sessions[0].get("model_sha256") != fast_rua.MODEL_SHA256 or
            sessions[0].get("fixture_sha256") != fixture_hash or sessions[0].get("seed") != DEV_SEEDS[0]):
        raise ValueError("Unexpected session")
    cases = {(f, c["variant"]): c for f in FAMILIES for c in make_pair(f, DEV_SEEDS[0])}
    labels = {}
    for r in review["records"]:
        key = (r["family"], r["variant"], r["arm"])
        if key in labels or key[:2] not in cases or key[2] not in ("G", "G+") or r["label"] not in LABELS:
            raise ValueError("Invalid review")
        labels[key] = r["label"]
    expected = {(f, v, arm) for f, v in cases for arm in ("G", "G+")}
    if labels.keys() != expected:
        raise ValueError("Incomplete review")
    seen, results, totals = set(), [], {arm: Counter() for arm in ("G", "G+")}
    for r in rows:
        if r.get("record_type") != "generation":
            continue
        key = (r["family"], r["variant"], r["arm"])
        if key not in expected or key in seen or r.get("seed") != DEV_SEEDS[0]:
            raise ValueError("Unexpected generation")
        seen.add(key)
        case = cases[key[:2]]
        if (r.get("case_sha256") != canonical_json_hash(case) or
                r.get("prompt_sha256") != canonical_json_hash(messages_for(case, key[2] == "G+"))):
            raise ValueError("Generation provenance mismatch")
        _, trace = resolve(case)
        linked = linked_trace(r, trace)
        check = raw_check(r)
        label = labels[key]
        dependency = dependency_linked(r, trace)
        joint = dependency and label == "complete"
        t = totals[key[2]]
        t["attempts"] += 1
        t["linked"] += linked
        t["dependency_linked"] += dependency
        t["complete"] += label == "complete"
        t["joint"] += joint
        t["raw_matches"] += check["raw_trace_equal"] is True
        t["parse_errors"] += check["parse_errors"]
        t["xml_extra"] += check["xml_extra"]
        results.append({"family": key[0], "variant": key[1], "arm": key[2], "label": label,
                        "linked": linked, "dependency_linked": dependency, "joint": joint, "raw_check": check, "status": r["status"]})
    if seen != expected:
        raise ValueError("Incomplete generation")
    indexed = {(r["family"], r["variant"], r["arm"]): r for r in results}
    pairs = {}
    for metric in ("complete", "linked", "dependency_linked", "joint"):
        count = Counter()
        for f, v in cases:
            a, b = indexed[f, v, "G"], indexed[f, v, "G+"]
            x = a["label"] == "complete" if metric == "complete" else a[metric]
            y = b["label"] == "complete" if metric == "complete" else b[metric]
            count["both"] += x and y
            count["gain"] += not x and y
            count["loss"] += x and not y
            count["neither"] += not x and not y
        pairs[metric] = dict(count)
    return {"source_sha256": review["source_sha256"], "fixture_sha256": fixture_hash,
            "scope": "One shared symbolic development scene. Post-hoc text labels. No image or S1 rollout.",
            "totals": {k: dict(v) for k, v in totals.items()}, "paired": pairs, "records": results,
            "model_seconds": sum(r["model_seconds"] for r in rows if r.get("record_type") == "generation"),
            "load_seconds": sessions[0]["load_seconds"]}


def main():
    p = argparse.ArgumentParser()
    for name in ("raw", "review", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    result = summarize(Path(a.raw).read_bytes(), json.loads(Path(a.review).read_text(encoding="utf8")))
    with Path(a.output).open("x", encoding="utf8", newline=chr(10)) as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write(chr(10))


if __name__ == "__main__":
    main()
