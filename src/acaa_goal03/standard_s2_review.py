"""Verify and summarize a post-hoc review of the fixed standard S2 run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from .context_runtime import canonical_json_hash
from .fast_rua import MODEL_REVISION, MODEL_SHA256
from .skill_tool_audit import raw_check
from .standard_language import index_generations, validate_capture


def summarize(raw, capture, review):
    if hashlib.sha256(raw).hexdigest() != review["source_sha256"]:
        raise ValueError("Review does not match raw generation")
    if canonical_json_hash(capture) != review["capture_sha256"]:
        raise ValueError("Review does not match capture")
    records = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
    sessions = [r for r in records if r.get("record_type") == "session"]
    if (len(sessions) != 1 or sessions[0].get("model_revision") != MODEL_REVISION or
            sessions[0].get("model_sha256") != MODEL_SHA256 or
            sessions[0].get("capture_sha256") != canonical_json_hash(capture)):
        raise ValueError("Unexpected model session")
    generations = index_generations(records, capture)
    frames = validate_capture(capture)
    labels = {}
    for row in review["records"]:
        key = (row["task_id"], row["state_id"])
        if key not in frames or key in labels or row["image_sha256"] != frames[key]["image_sha256"]:
            raise ValueError("Invalid review key or image")
        if row["label"] not in ("faithful", "added_detail", "incorrect", "uncertain"):
            raise ValueError("Unknown review label")
        labels[key] = row["label"]
    if labels.keys() != frames.keys():
        raise ValueError("Incomplete review")
    checks = [raw_check(row) for row in generations.values()]
    return {"source_sha256": review["source_sha256"], "capture_sha256": review["capture_sha256"],
        "attempts": len(generations), "status": dict(Counter(r["status"] for r in generations.values())),
        "review_labels": dict(Counter(labels.values())),
        "raw_trace_matches": sum(c["raw_trace_equal"] is True for c in checks),
        "parse_errors": sum(c["parse_errors"] for c in checks),
        "xml_extra": sum(c["xml_extra"] for c in checks),
        "model_seconds": sum(r["model_seconds"] for r in generations.values()),
        "scope": "Post-hoc text review of standard frames. No S1 rollout or context benefit measured."}


def main():
    p = argparse.ArgumentParser()
    for name in ("raw", "capture", "review", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    read = lambda path: json.loads(Path(path).read_text(encoding="utf8"))
    result = summarize(Path(a.raw).read_bytes(), read(a.capture), read(a.review))
    with Path(a.output).open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
