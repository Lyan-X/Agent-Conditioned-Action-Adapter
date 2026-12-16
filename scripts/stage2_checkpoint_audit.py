"""Verify frozen Stage 1 inference sidecars against the public manifest."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--sidecars", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    expected = json.loads(a.manifest.read_text())["policies"]
    results = {}
    for name, row in expected.items():
        path = a.sidecars / (name + ".pt")
        actual = sha256(path)
        results[name] = {"expected_sha256": row["export_sha256"], "actual_sha256": actual,
                         "expected_bytes": row["bytes"], "actual_bytes": path.stat().st_size,
                         "matches": actual == row["export_sha256"] and path.stat().st_size == row["bytes"]}
    with a.output.open("x", encoding="utf-8") as stream:
        json.dump({"policies": results}, stream, indent=2)
        stream.write("\n")
    if not all(row["matches"] for row in results.values()):
        raise SystemExit("Frozen sidecar checksum mismatch")


if __name__ == "__main__":
    main()
