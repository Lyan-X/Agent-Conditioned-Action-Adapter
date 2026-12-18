"""Paired analysis of strict tool-chain and semantic pass labels."""
import argparse
import hashlib
import json
from pathlib import Path


def analyze(doc):
    groups = {"id": {}, "format": {}}
    for row in doc["records"]:
        group = row["group"]
        if group not in groups:
            continue
        key = tuple(row["key"])
        if len(key) != 4 or key[-1] not in ("G", "G+") or key in groups[group]:
            raise ValueError("Invalid or duplicate cell")
        if row["raw_trace_equal"] is not True or row["parse_errors"] or row["xml_extra"]:
            raise ValueError("Unverified raw trace")
        groups[group][key] = {"strict": row["link_reason"] == "linked", "complete": row["label"] == "P"}
    if len(groups["id"]) != 48 or groups["id"].keys() != groups["format"].keys():
        raise ValueError("Expected 48 matching cells")
    results = {name: {"n": 0, **{metric: dict.fromkeys(("before", "after", "gain", "loss"), 0)
                               for metric in ("strict", "complete", "joint")}}
               for name in ("all", "G", "G+")}
    for key, before in groups["id"].items():
        after = groups["format"][key]
        for name in ("all", key[-1]):
            result = results[name]
            result["n"] += 1
            for metric in ("strict", "complete", "joint"):
                a = all(before.values()) if metric == "joint" else before[metric]
                b = all(after.values()) if metric == "joint" else after[metric]
                count = result[metric]
                count["before"] += int(a)
                count["after"] += int(b)
                count["gain"] += int(not a and b)
                count["loss"] += int(a and not b)
    if results["G"]["n"] != 24 or results["G+"]["n"] != 24:
        raise ValueError("Expected 24 cells per arm")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    raw = Path(args.audit).read_bytes()
    result = {"input_sha256": hashlib.sha256(raw).hexdigest(),
              "scope": "Post-hoc paired S2 audit; shared images, no S1 rollouts",
              "counts": analyze(json.loads(raw.decode("utf-8-sig")))}
    with Path(args.output).open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
