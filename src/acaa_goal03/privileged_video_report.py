"""Verify recorded schematic videos against the original physical evidence."""
import argparse
import json
from pathlib import Path

from acaa_goal03.paired_context_common import SEEDS, SKILLS, sha
from acaa_goal03.paired_context_report import read_rows


def audit(directory, physical, cv2):
    rows = read_rows(directory / "recording.jsonl")
    original = {(r["skill"], r["seed"], r["variant"]): r for r in read_rows(physical)[1:]}
    expected = {(s, SEEDS[0], v) for s in SKILLS for v in (0, 1)}
    records = {}
    for row in rows[1:]:
        key = row["skill"], row["seed"], row["variant"]
        if key in records or key not in expected:
            raise ValueError("Unexpected replay")
        if row["status"] != "completed":
            records[key] = {"status": row["status"], "valid": False}
            continue
        name = row["video"]
        if Path(name).name != name:
            raise ValueError("Invalid video path")
        path = directory / name
        capture = cv2.VideoCapture(str(path))
        frames, shapes = 0, set()
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames += 1
                shapes.add(tuple(frame.shape))
        finally:
            capture.release()
        differences = [k for k, v in row["result"].items() if v != original[key].get(k)]
        hash_ok = sha(path.read_bytes()) == row["video_sha256"]
        valid = hash_ok and frames == row["frames"] and shapes == {(480, 720, 3)} and not differences
        records[key] = {"status": row["status"], "valid": valid, "frames": frames,
                        "hash_ok": hash_ok, "original_result_differences": differences,
                        "success": row["result"]["success"], "video_sha256": row["video_sha256"]}
    if set(records) != expected:
        raise ValueError("Incomplete replay")
    return {"scope": "State-derived schematic video, not camera footage or learned-policy execution",
            "physical_sha256": sha(physical.read_bytes()),
            "recording_sha256": sha((directory / "recording.jsonl").read_bytes()),
            "all_valid": all(r["valid"] for r in records.values()),
            "records": {"/".join(map(str, k)): v for k, v in records.items()}}


def main():
    p = argparse.ArgumentParser()
    for name in ("directory", "physical", "output"):
        p.add_argument("--" + name, required=True)
    a = p.parse_args()
    import cv2
    result = audit(Path(a.directory), Path(a.physical), cv2)
    with Path(a.output).open("x", encoding="utf-8", newline="\n") as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write("\n")
    if not result["all_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
