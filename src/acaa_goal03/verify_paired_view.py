"""Verify the recorded paired camera audit without rerunning simulation."""
import argparse
import json
from pathlib import Path

from acaa_goal03.paired_context_common import SEEDS, SKILLS, sha
from acaa_goal03.paired_view_alignment import BASE, CAPTURE, CODE, ROOT, summarize

PROTOCOL = BASE + "PAIRED_VIEW_PROTOCOL_001.json"
SUMMARY = BASE + "PAIRED_VIEW_RESULTS_001.json"
RUN = BASE + "runs/g03_20261219_paired_view_001.jsonl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root=ROOT):
    locked = json.loads((root / PROTOCOL).read_text(encoding="utf-8"))
    result = json.loads((root / SUMMARY).read_text(encoding="utf-8"))
    for name in CODE:
        require(sha((root / name).read_text(encoding="utf-8-sig").encode()) ==
                locked["code_sha256_lf"][name], "Code identity changed")
    for name, digest in locked["data_sha256"].items():
        require(sha((root / name).read_bytes()) == digest, "Source data changed")
    raw = (root / RUN).read_bytes()
    require(sha(raw) == result["run_sha256"], "Run hash mismatch")
    require(sha((root / PROTOCOL).read_bytes()) == result["protocol_sha256"], "Protocol hash mismatch")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    keys = [(r["skill"], r["seed"], r["variant"]) for r in rows]
    require(len(keys) == len(set(keys)) and set(keys) ==
            {(s, n, v) for s in SKILLS for n in SEEDS for v in (0, 1)}, "Incomplete run")
    require(summarize(rows) == result["counts"], "Summary differs")
    capture = [json.loads(line) for line in (root / CAPTURE / "capture.jsonl").read_text(
        encoding="utf-8").splitlines()]
    pairs = {(r["skill"], r["seed"]): r for r in capture[1:]}
    for r in rows:
        if r["status"] != "completed":
            continue
        pair = pairs[r["skill"], r["seed"]]
        variant = pair["variants"][r["variant"]]
        if r["capture_reproduced"]:
            require(r["restored_state_sha256"] == pair["state_sha256"] and
                    r["stabilized_state_sha256"] == variant["stabilized_state_sha256"] and
                    r["saved_primary_sha256"] == variant["rgb_sha256"], "Capture identity differs")
    return rows, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true", required=True)
    p.parse_args()
    rows, result = verify()
    print(json.dumps({"records": len(rows), "counts": result["counts"]}, sort_keys=True))


if __name__ == "__main__":
    main()
