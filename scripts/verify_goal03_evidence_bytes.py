"""Verify hash-bound Goal 03 evidence directly from Git objects."""
import argparse
import hashlib
import json
import subprocess

BASE = "research/goal03_language/"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(data):
    return data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def verify(revision):
    cache = {}
    def blob(path):
        if path not in cache:
            cache[path] = subprocess.check_output(
                ["git", "cat-file", "blob", revision + ":" + path], stderr=subprocess.PIPE)
        return cache[path]
    def data(name):
        return json.loads(blob(BASE + name))
    checks = 0
    def check(path, expected, normalize=False):
        nonlocal checks
        content = blob(path)
        actual = sha(normalized(content) if normalize else content)
        if actual != expected:
            raise ValueError("Git object hash mismatch: " + path)
        checks += 1
    for name in ("INDEPENDENT_LAYOUT_PROTOCOL.json", "FACTORIAL_S2_PROTOCOL.json",
                 "DRAWER_LAYOUT_PROTOCOL.json", "DRAWER_LAYOUT_REPLAY_PROTOCOL.json"):
        for path, expected in data(name)["source_sha256_lf"].items():
            check(path, expected, True)
    r = data("OPENPI_FALLBACK_INVENTORY.json")
    check(BASE + "openpi_pi05_libero_lock.json", r["lock_sha256"])
    r = data("INDEPENDENT_LAYOUT_RESULTS.json")
    check(BASE + "INDEPENDENT_LAYOUT_PROTOCOL.json", r["protocol_sha256"])
    check(BASE + "runs/g03_20261219_layout_validation_001.jsonl", r["raw_sha256"])
    r = data("INDEPENDENT_LAYOUT_GEOMETRY.json")
    check(BASE + "runs/g03_20261219_layout_validation_001.jsonl", r["new_sha256"])
    check(BASE + "runs/g03_20261219_paired_context_physics_001.jsonl", r["prior_sha256"])
    r = data("FACTORIAL_S2_RESULTS.json")
    check(BASE + "FACTORIAL_S2_PROTOCOL.json", r["protocol_sha256"])
    check(BASE + "FACTORIAL_S2_SEMANTICS.json", r["review_sha256"])
    check(BASE + "runs/g03_20261219_factorial_s2_001.jsonl", r["raw_sha256"])
    drawer = "runs/g03_20261219_drawer_layouts_001/"
    r = data("DRAWER_LAYOUT_RESULTS.json")
    check(BASE + "DRAWER_LAYOUT_PROTOCOL.json", r["protocol_sha256"])
    check(BASE + drawer + "records.jsonl", r["raw_sha256"])
    for line in blob(BASE + drawer + "records.jsonl").splitlines():
        item = json.loads(line)
        if item["type"] == "geometry" and item["status"] == "valid":
            check(BASE + drawer + "state_" + str(item["layout"]) + ".npy",
                  item["state_file_sha256"])
    r = data("DRAWER_LAYOUT_REPLAY_PROTOCOL.json")
    check(BASE + "DRAWER_REPLAY_AUDIT.json", r["audit_sha256"])
    check(BASE + drawer + "records.jsonl", r["original_raw_sha256"])
    r = data("DRAWER_LAYOUT_REPLAY_RESULTS.json")
    check(BASE + "DRAWER_LAYOUT_REPLAY_PROTOCOL.json", r["protocol_sha256"])
    check(BASE + "runs/g03_20261219_drawer_layout_replay_001.jsonl", r["raw_sha256"])
    for name in ("g03_20261219_factorial_s2_001", "g03_20261219_layout_validation_001"):
        r = json.loads(blob(BASE + "runs/" + name + ".receipt.json"))
        check(BASE + "runs/" + name + ".jsonl", r["stdout_sha256" if name.endswith("s2_001") else "raw_sha256"])
    r = data("VALIDATION_SUMMARY_004.json")
    check(BASE + "runs/g03_20261219_regression_004.txt", r["test_log_sha256"])
    r = data("OFT_CONTEXT_CPU_SMOKE_SUMMARY.json")
    check(BASE + "OFT_CONTEXT_CPU_SMOKE_PROTOCOL.json", r["protocol_sha256"])
    check(BASE + "runs/g03_20261219_oft_context_cpu_smoke_002.json", r["raw_sha256"])
    r = data("VALIDATION_SUMMARY_005.json")
    check(BASE + "runs/g03_20261219_regression_005.txt", r["test_log_sha256"])
    r = data("RESET_REPRO_AUDIT_RESULTS.json")
    check(BASE + "RESET_REPRO_AUDIT_PROTOCOL.json", r["protocol_sha256"])
    check(BASE + "runs/g03_20261219_reset_repro_002.json", r["raw_sha256"])
    r = data("VALIDATION_SUMMARY_006.json")
    check(BASE + "runs/g03_20261219_regression_006.txt", r["test_log_sha256"])
    r = data("VALIDATION_SUMMARY_007.json")
    check(BASE + "runs/g03_20261219_regression_007.txt", r["test_log_sha256"])
    check(BASE + "RESOURCE_CHECK_007.json", r["resource_snapshot_sha256"])
    return checks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--revision", default="HEAD")
    args = p.parse_args()
    print("Verified", verify(args.revision), "Git object hash references")


if __name__ == "__main__":
    main()
