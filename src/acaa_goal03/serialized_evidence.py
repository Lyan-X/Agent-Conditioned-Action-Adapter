"""Verify the single-episode serialized timing evidence."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .context_analysis import evidence
from .context_runtime import canonical_json_hash
from .language_normalization import normalize
from .native_evidence import contains_private


def sha(data):
    return hashlib.sha256(data).hexdigest()


def analyze(directory):
    d = Path(directory)
    summary = json.loads((d / "SERIAL_TIMING_001_SUMMARY.json").read_text(encoding="utf8"))
    s2_bytes = (d / "SERIAL_TIMING_001_S2.json").read_bytes()
    s2 = json.loads(s2_bytes)
    base = d / "runs/SERIAL_TIMING_001_S1"
    packed = base.with_suffix(".jsonl.gz").read_bytes()
    raw = gzip.decompress(packed)
    meta = json.loads(base.with_suffix(".manifest.json").read_text(encoding="utf8"))
    rows = [json.loads(line) for line in raw.decode("utf8").splitlines() if line.strip()]
    if (sha(packed) != meta["gzip_sha256"] or sha(raw) != meta["public_jsonl_sha256"]
            or meta["source_sha256"] != summary["source_sha256"]["S1.jsonl"] or len(rows) != 2):
        raise ValueError("Serial evidence checksum mismatch")
    if contains_private(s2) or contains_private(rows) or contains_private(summary):
        raise ValueError("Private serial evidence")
    episode = rows[1]
    if (episode.get("arm") != "SERIAL" or episode.get("text") != s2["normalized_text"]
            or s2["normalized_text"] != normalize(s2["generation"]["final_text"])
            or episode["success"] != summary["success"]):
        raise ValueError("Serial handoff mismatch")
    prior, _ = evidence(d, "S2")
    matching = [r for r in prior[1:] if r.get("case") == "C1:libero_spatial_t3_s0:0" and r.get("arm") == "G+"]
    if len(matching) != 1:
        raise ValueError("Missing prior S2 case")
    return {"scope": "One G+ C1 development episode, sequential models on one GPU",
        "summary": summary, "public_s2_sha256": sha(s2_bytes), "s1_public_sha256": sha(raw),
        "prior_text_matches": matching[0]["final_text"] == s2["generation"]["final_text"],
        "generation_status": s2["generation"]["status"], "first_observation_sha256": episode.get("first_observation_sha256"),
        "warm_component_sum_seconds": (summary["s2_generation_seconds"] + summary["s1_start_to_first_seconds"]
                                       if summary["s1_start_to_first_seconds"] is not None else None),
        "limits": ["Cold wall time includes model loads, process handoff, the five-second wait and resource polling.",
                   "The component sum excludes model loads and the process handoff and is not a measured warm pipeline.",
                   "A single episode cannot establish a latency distribution. Captured images replace live acquisition."]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("output")
    a = p.parse_args()
    result = analyze(a.directory)
    with Path(a.output).open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps(result["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
