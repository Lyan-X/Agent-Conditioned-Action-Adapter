"""Compare fixed standard S2 outputs on the same captured states."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .context_runtime import canonical_json_hash
from .fast_rua import MODEL_REVISION, MODEL_SHA256
from .skill_tool_audit import raw_check
from .standard_language import index_generations, validate_capture
from .standard_s2_review import summarize

LABELS = ("faithful", "added_detail", "incorrect", "uncertain")


def compare(g_raw, plus_raw, capture, g_review, plus_review):
    baseline = summarize(g_raw, capture, g_review)
    if hashlib.sha256(plus_raw).hexdigest() != plus_review["source_sha256"]:
        raise ValueError("G+ review does not match raw generation")
    capture_hash = canonical_json_hash(capture)
    if plus_review["capture_sha256"] != capture_hash:
        raise ValueError("G+ review does not match capture")
    records = [json.loads(s) for s in plus_raw.decode("utf8").splitlines() if s.strip()]
    sessions = [r for r in records if r.get("record_type") == "session"]
    if (len(sessions) != 1 or sessions[0].get("model_revision") != MODEL_REVISION or
            sessions[0].get("model_sha256") != MODEL_SHA256 or
            sessions[0].get("capture_sha256") != capture_hash or
            sessions[0].get("strong_prompt") is not True):
        raise ValueError("Unexpected G+ session")
    if any(r.get("arm") != "G+" for r in records if r.get("record_type") == "generation"):
        raise ValueError("Unexpected generation arm")
    normalized = [dict(r, arm="G") if r.get("record_type") == "generation" else r for r in records]
    generations = index_generations(normalized, capture)
    frames = validate_capture(capture)
    labels = {}
    for r in plus_review["records"]:
        key = (r["task_id"], r["state_id"])
        if key not in frames or key in labels or r["image_sha256"] != frames[key]["image_sha256"] or r["label"] not in LABELS:
            raise ValueError("Invalid G+ review")
        labels[key] = r["label"]
    if labels.keys() != frames.keys():
        raise ValueError("Incomplete G+ review")
    g_labels = {(r["task_id"], r["state_id"]): r["label"] for r in g_review["records"]}
    matrix = Counter((g_labels[k], labels[k]) for k in frames)
    checks = [raw_check(r) for r in generations.values()]
    return {
        "scope": "Exploratory paired text review on standard states. No S1 rollout or context benefit measured.",
        "capture_sha256": capture_hash, "g_sha256": baseline["source_sha256"],
        "gplus_sha256": plus_review["source_sha256"], "pairs": len(frames),
        "g_labels": baseline["review_labels"], "gplus_labels": dict(Counter(labels.values())),
        "paired_label_counts": [{"g": a, "gplus": b, "count": n} for (a, b), n in sorted(matrix.items())],
        "gplus_status": dict(Counter(r["status"] for r in generations.values())),
        "gplus_raw_trace_matches": sum(c["raw_trace_equal"] is True for c in checks),
        "gplus_parse_errors": sum(c["parse_errors"] for c in checks),
        "gplus_xml_extra": sum(c["xml_extra"] for c in checks),
        "gplus_model_seconds": sum(r["model_seconds"] for r in generations.values()),
        "gplus_load_seconds": sessions[0]["load_seconds"],
    }


def main():
    p = argparse.ArgumentParser()
    for name in ("g", "gplus", "capture", "g-review", "gplus-review", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    read = lambda path: json.loads(Path(path).read_text(encoding="utf8"))
    result = compare(Path(a.g).read_bytes(), Path(a.gplus).read_bytes(), read(a.capture),
                     read(a.g_review), read(a.gplus_review))
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
