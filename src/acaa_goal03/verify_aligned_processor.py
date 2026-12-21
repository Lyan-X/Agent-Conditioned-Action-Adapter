"""Independently recompute the aligned processor audit from its saved records."""
import argparse
import json
from pathlib import Path

from acaa_goal03 import verify_paired_processor as legacy
from acaa_goal03.paired_aligned_processor import ROOT, BASE, PROTOCOL, protocol
from acaa_goal03.portable_aligned_inputs import build_inputs

SUMMARY = BASE + "PAIRED_ALIGNED_PROCESSOR_RESULTS_001.json"
RUN = BASE + "runs/g03_20261219_aligned_processor_001.jsonl"


def verify():
    legacy.PROTOCOL, legacy.SUMMARY, legacy.RUN = PROTOCOL, SUMMARY, RUN
    legacy.protocol, legacy.build_inputs = protocol, build_inputs
    result = legacy.verify(ROOT)
    result["scope"] = "Recomputed aligned CPU primary-view input records; no model actions"
    return result


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output")
    mode.add_argument("--verify")
    args = parser.parse_args()
    result = verify()
    if args.verify:
        if result != json.loads(Path(args.verify).read_text(encoding="utf-8")):
            raise ValueError("Derived audit differs")
        print("Verified aligned processor records")
    else:
        with Path(args.output).open("x", encoding="utf-8", newline="\n") as out:
            json.dump(result, out, indent=2, sort_keys=True)
            out.write("\n")


if __name__ == "__main__":
    main()
