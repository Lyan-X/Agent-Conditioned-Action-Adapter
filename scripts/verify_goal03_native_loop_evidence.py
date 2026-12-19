"""Recompute the archived CPU diagnostics and check their provenance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from acaa_goal03.native_pair_audit import audit_cpu_smoke, compare_episode

BASE = "research/goal03_language/"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--revision", default="HEAD")
    source.add_argument("--working", action="store_true")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--verify-report", action="store_true")
    args = parser.parse_args()
    if args.write_report and not args.working:
        parser.error("Writing requires --working")
    revision = None if args.working else subprocess.check_output(
        ["git", "rev-parse", "--verify", args.revision + "^{commit}"], text=True).strip()

    def read(name):
        if revision is None:
            return (ROOT / name).read_bytes()
        return subprocess.check_output(["git", "cat-file", "blob", revision + ":" + name],
                                       stderr=subprocess.PIPE)

    def data(name):
        return json.loads(read(BASE + name))

    def check(name, expected, normalized=False):
        raw = read(name)
        if normalized:
            raw = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").encode()
        if sha(raw) != expected:
            raise ValueError("Hash mismatch: " + name)

    protocol_names = ("OFT_NATIVE_LOOP_PARITY_PROTOCOL.json",
                      "OFT_NATIVE_RESET_DIAG_PROTOCOL.json", "OFT_NATIVE_INSTRUMENT_PROTOCOL.json")
    output_names = ("OFT_NATIVE_LOOP_PARITY_001_FAILURE.json",
                    "OFT_NATIVE_RESET_DIAG_018.json", "OFT_NATIVE_INSTRUMENT_019.json")
    for name in protocol_names:
        plan = data(name)
        for source_name, digest in plan["source_sha256_lf"].items():
            check(source_name, digest, True)
    reset_plan, instrument_plan = data(protocol_names[1]), data(protocol_names[2])
    check(reset_plan["run"], reset_plan["run_sha256"])
    check(instrument_plan["failed_run"], instrument_plan["failed_run_sha256"])
    raw_name = instrument_plan["failed_run"]
    raw_rows = [json.loads(line) for line in read(raw_name).splitlines() if line.strip()]
    smoke = audit_cpu_smoke(raw_rows)
    fail, reset, instrument = (data(name) for name in output_names)
    for protocol, output in zip(protocol_names, (fail, reset, instrument)):
        if output["protocol_sha256"] != sha(read(BASE + protocol)):
            raise ValueError("Protocol hash mismatch: " + protocol)
    if fail["raw_sha256"] != sha(read(raw_name)) or reset["run_sha256"] != sha(read(raw_name)):
        raise ValueError("Run hash mismatch")
    if smoke["parity_pairs"] != 9 or [p["task_id"] for p in smoke["pairs"] if not p["parity"]] != [2]:
        raise ValueError("Archived failure no longer matches the replay")
    if instrument["pretrained_model"] is not False or reset["model_loaded"] is not False:
        raise ValueError("Unexpected diagnostic scope")
    if len(reset["records"]) != 9 or len(instrument["records"]) != 4:
        raise ValueError("Unexpected diagnostic coverage")
    records = instrument["records"]
    orders = []
    for i, j in ((0, 1), (2, 3)):
        a, b = records[i], records[j]
        if a["order"] != b["order"] or [a["arm"], b["arm"]] != a["order"]:
            raise ValueError("Unexpected order")
        left = dict(a["result"], status="completed", trace=a["trace"])
        right = dict(b["result"], status="completed", trace=b["trace"])
        comparison = compare_episode(left, right)
        orders.append({"order": a["order"], "component_hashes_equal": a["component_hashes"] == b["component_hashes"],
                       "queries_equal": a["queries"] == b["queries"], "comparison": comparison})
    report = {
        "scope": "random_tiny_cpu_procedural_only",
        "pretrained_model": False,
        "original": {"pairs": len(smoke["pairs"]), "parity_pairs": smoke["parity_pairs"],
                     "noncomparable": [p["task_id"] for p in smoke["pairs"] if not p["comparable"]]},
        "reset": {"records": len(reset["records"]), "groups": reset["groups"],
                  "original_mismatch_reproduced": any(
                      r["observation_sha256"] == reset["original_observations"]["B1"]
                      for r in reset["records"])},
        "instrument": {"orders": orders, "initial_state_matches": all(
            r["state_sha256_after"] == instrument["initial_state_sha256"] for r in records)},
        "sha256": {name: sha(read(BASE + name)) for name in (*protocol_names, *output_names)},
        "raw_run_sha256": sha(read(raw_name)),
    }
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    report_name = BASE + "OFT_NATIVE_LOOP_AUDIT_020.json"
    if args.write_report:
        with (ROOT / report_name).open("xb") as stream:
            stream.write(raw)
    if args.verify_report and raw != read(report_name):
        raise ValueError("Derived audit report differs")
    sys.stdout.buffer.write(raw)


if __name__ == "__main__":
    main()
