"""Recompute the paired CPU processor audit from its immutable records."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from acaa_goal03.paired_processor_audit import (
    BASE, ROOT, build_inputs, protocol, read_json, read_rows, sha,
)

PROTOCOL = BASE + "PAIRED_PROCESSOR_PROTOCOL_001.json"
SUMMARY = BASE + "PAIRED_PROCESSOR_RESULTS_001.json"
RUN = BASE + "runs/g03_20261219_paired_processor_001.jsonl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root=ROOT):
    locked, summary = read_json(root / PROTOCOL), read_json(root / SUMMARY)
    require(locked == protocol(root), "Protocol changed")
    require(summary["protocol_sha256"] == sha((root / PROTOCOL).read_bytes()), "Protocol hash mismatch")
    require(summary["output_sha256"] == sha((root / RUN).read_bytes()), "Run hash mismatch")
    inputs = build_inputs(root)
    rows = read_rows(root / RUN)
    expected = {tuple(r[k] for k in ("skill", "seed", "family", "variant", "arm")): r for r in inputs}
    observed, counts, lengths, pixel_by_path = {}, defaultdict(Counter), defaultdict(list), {}
    pngs, pixels = set(), set()
    for row in rows:
        key = tuple(row[k] for k in ("skill", "seed", "family", "variant", "arm"))
        require(key in expected and key not in observed, "Unexpected or duplicate input")
        observed[key] = row
        inp, arm = expected[key], row["arm"]
        require(row["image_sha256"] == inp["image_sha256"] and
                row["text_sha256"] == sha(inp["text"].encode()), "Input hash mismatch")
        counts[arm]["planned"] += 1
        if row["status"] == "no_text":
            require(not inp["text"], "Skipped nonempty text")
            counts[arm]["no_text"] += 1
            continue
        require(row["status"] == "processed" and bool(inp["text"]), "Invalid status")
        audit = row["token_audit"]
        require(row["raw_wrapper_equal"] and row["pixel_shape"] == [1, 6, 224, 224], "Processor mismatch")
        require(row["tokens"] == audit["actual_tokens"], "Token count mismatch")
        require(audit["matches_untruncated_text"] ==
                (audit["actual_tokens"] == audit["untruncated_text_tokens"]), "Token audit mismatch")
        path = str(inp["image"])
        ph = row["pixel_bfloat16_sha256"]
        require(pixel_by_path.setdefault(path, ph) == ph, "Image changed across text")
        pngs.add(row["image_sha256"])
        pixels.add(ph)
        counts[arm]["processed"] += 1
        counts[arm]["truncated"] += not audit["matches_untruncated_text"]
        counts[arm]["over_model_max"] += row["tokens"] > summary["model_max_length"]
        lengths[arm].append(row["tokens"])
    require(set(observed) == set(expected), "Incomplete run")
    require({k: dict(v) for k, v in counts.items()} == summary["counts"], "Counts differ")
    require({k: {"min": min(v), "max": max(v)} for k, v in lengths.items()} ==
            summary["token_lengths"], "Token lengths differ")
    require(len(pixel_by_path) == summary["unique_primary_images"], "Image path count differs")
    groups = {key[:4] for key in observed}
    ft = sum(observed[k + ("F",)]["token_ids_sha256"] == observed[k + ("T",)]["token_ids_sha256"]
             for k in groups if observed[k + ("F",)]["status"] == observed[k + ("T",)]["status"] == "processed")
    require(ft == summary["f_t_token_equal_pairs"], "F/T comparison differs")
    return {
        "scope": "Recomputed audit of CPU primary-view input records, not model actions",
        "run_sha256": summary["output_sha256"], "protocol_sha256": summary["protocol_sha256"],
        "inputs": len(rows), "distinct_image_paths": len(pixel_by_path),
        "distinct_png_hashes": len(pngs), "distinct_processed_pixel_hashes": len(pixels),
        "f_t_token_equal_pairs": ft,
        "groups": {a: {**dict(counts[a]), "median_tokens": median(v), "min_tokens": min(v),
                       "max_tokens": max(v), "total_tokens": sum(v)} for a, v in lengths.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output")
    mode.add_argument("--verify")
    args = parser.parse_args()
    result = verify()
    if args.verify:
        require(result == read_json(Path(args.verify)), "Derived audit differs")
        print("Verified paired processor records")
    else:
        with Path(args.output).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")


if __name__ == "__main__":
    main()
