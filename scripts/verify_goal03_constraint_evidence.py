"""Verify the locked constraint-language runs and reproduce the derived audit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from analyze_goal03_constraint_s2 import analyze

BASE = "research/goal03_language/"
RUN = BASE + "runs/g03_20261219_123056_constraint_s2_003.jsonl"
PRIOR = BASE + "runs/g03_20261219_context_suite_s2_001.jsonl"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--working", action="store_true")
    p.add_argument("--revision", default="HEAD")
    p.add_argument("--write-report", action="store_true")
    p.add_argument("--verify-report", action="store_true")
    a = p.parse_args()
    if a.write_report and not a.working:
        p.error("Writing requires --working")
    revision = None if a.working else subprocess.check_output(
        ["git", "rev-parse", "--verify", a.revision + "^{commit}"], text=True).strip()
    cache = {}
    def read(name):
        if name not in cache:
            cache[name] = ((ROOT / name).read_bytes() if revision is None else
                subprocess.check_output(["git", "cat-file", "blob", revision + ":" + name],
                                        stderr=subprocess.PIPE))
        return cache[name]
    def data(name):
        return json.loads(read(BASE + name))
    def require(actual, expected, label):
        if actual != expected:
            raise ValueError("Evidence mismatch: " + label)
    protocols = ["CONSTRAINT_S2_PROTOCOL.json", "CONSTRAINT_S2_PROTOCOL_V2.json",
                 "CONSTRAINT_S2_PROTOCOL_V3.json"]
    failures = ["CONSTRAINT_S2_RUN_001_FAILURE.json", "CONSTRAINT_S2_RUN_002_FAILURE.json"]
    for i, name in enumerate(protocols):
        plan = data(name)
        for path, expected in plan["source_sha256_lf"].items():
            require(sha(read(path).replace(b"\r\n", b"\n")), expected, path)
        for path, expected in plan["prior_evidence_sha256_lf"].items():
            require(sha(read(path).replace(b"\r\n", b"\n")), expected, path)
        if i:
            require(plan["parent_protocol_sha256"], sha(read(BASE + protocols[i-1])), "parent protocol")
            require(plan["failed_attempt_sha256"], sha(read(BASE + failures[i-1])), "failure record")
    for i, name in enumerate(failures):
        failure = data(name)
        require(failure["protocol_sha256"], sha(read(BASE + protocols[i])), "failed protocol")
        require(failure["raw_sha256"], sha(read(BASE + "runs/" + failure["run"])), "failed raw run")
        require(failure["generations"], 0, "failed generation count")
    raw = read(RUN)
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    result = analyze(rows, read(BASE + protocols[2]))
    result["raw_sha256"] = sha(raw)
    require(result, data("CONSTRAINT_S2_RESULTS.json"), "derived results")
    prior_rows = [json.loads(line) for line in read(PRIOR).splitlines() if line.strip()]
    prior = {(r["seed"], r["family"], r["variant"], r["arm"]): r
             for r in prior_rows if r.get("record_type") == "generation"}
    matches = []
    for row in rows[1:]:
        key = (row["seed"], row["family"], row["variant"], row["arm"])
        if key in prior:
            old = prior[key]
            matches.append(row["final_text"] == old["final_text"] and row["tools"] == old["tools"])
    report = {"scope": "symbolic_text_only", "raw_sha256": sha(raw), "prior_raw_sha256": sha(read(PRIOR)),
              "protocol_sha256": sha(read(BASE + protocols[2])), "generations": len(rows)-1,
              "prior_Gplus_matching_text_and_tools": sum(matches), "prior_Gplus_overlap": len(matches),
              "model_calls": sum(len(r["generated"]) for r in rows[1:]),
              "tool_errors": sum(bool(t.get("error")) for r in rows[1:] for t in r["tools"]),
              "unique_final_texts": len({r["final_text"] for r in rows[1:]}),
              "failed_launches_preserved": len(failures)}
    encoded = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    destination = BASE + "CONSTRAINT_S2_REPRO_AUDIT.json"
    if a.write_report:
        with (ROOT / destination).open("xb") as f:
            f.write(encoded)
    if a.verify_report:
        require(encoded, read(destination), "audit report")
    print(encoded.decode(), end="")


if __name__ == "__main__":
    main()
