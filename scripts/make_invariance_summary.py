"""Audit the task-irrelevant tool metadata replay without publishing raw traces."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--variant", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    original = json.loads((a.original / "manifest.json").read_text())
    variant = json.loads((a.variant / "manifest.json").read_text())
    source = {r["key"]: r for r in original["records"]}
    checks = []
    for r in variant["records"]:
        old = source[r["key"]]
        result = {k: v for k, v in r["result"].items() if k != "audit_marker"}
        checks.append({"key": r["key"], "family": r["family"], "initial": r["initial"],
            "marker": r["nuisance_marker"], "same_target": r["structured_descriptor"] == old["structured_descriptor"],
            "same_result": result == old["result"], "same_original_token_hash": r["original_input_sha256"] == old["input_sha256"],
            "changed_token_hash": r["input_sha256"] != old["input_sha256"]})
    report = {"original_manifest_sha256": sha(a.original / "manifest.json"),
              "variant_manifest_sha256": sha(a.variant / "manifest.json"),
              "replays": len(checks), "checks_passed": sum(all(r[k] for k in
                ("same_target", "same_result", "same_original_token_hash", "changed_token_hash")) for r in checks),
              "marker_counts": dict(Counter(r["marker"] for r in checks)),
              "scope": "Recorded agent calls were re-executed in the controlled registry with irrelevant audit metadata. "
                       "The original replay token hash was verified before the changed replay.",
              "checks": checks}
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
